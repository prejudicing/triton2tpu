"""证明静态 NCHW/OIHW 卷积的实际 TTIR 乘加项、窗口与 bias，再恢复为 Top Conv。"""
from dataclasses import dataclass
import numpy as np
from triton._C.libtriton import ir
from adapter import Pointer, Unsupported


@dataclass
class Read:
    argument: int
    offsets: np.ndarray
    mask: np.ndarray


@dataclass
class Product:
    lhs: Read
    rhs: Read


@dataclass
class Sum:
    terms: list


@dataclass
class Carry:
    """scf.for 的迭代累加参数，不把它当成普通零常量。"""


@dataclass
class Reduction:
    products: list


@dataclass
class Affine:
    """关于唯一循环变量 ic 的精确整数表达式 base + coefficient*ic。"""
    base: object
    coefficient: object


def affine(value):
    return value if isinstance(value, Affine) else Affine(value, 0)


def integer(name, a, b):
    if not isinstance(a, Affine) and not isinstance(b, Affine):
        return {'arith.addi': np.add, 'arith.subi': np.subtract, 'arith.muli': np.multiply,
                'arith.divsi': signed_div, 'arith.remsi': lambda a,b: a-signed_div(a,b)*b,
                'arith.andi': np.bitwise_and}[name](a,b)
    a, b = affine(a), affine(b)
    a = Affine(np.asarray(a.base,dtype=np.int64), np.asarray(a.coefficient,dtype=np.int64))
    b = Affine(np.asarray(b.base,dtype=np.int64), np.asarray(b.coefficient,dtype=np.int64))
    if name == 'arith.addi':
        return Affine(np.add(a.base,b.base), np.add(a.coefficient,b.coefficient))
    if name == 'arith.subi':
        return Affine(np.subtract(a.base,b.base), np.subtract(a.coefficient,b.coefficient))
    if name == 'arith.muli' and (np.all(a.coefficient == 0) or np.all(b.coefficient == 0)):
        return Affine(np.multiply(a.base,b.base),
                      np.add(np.multiply(a.coefficient,b.base),np.multiply(a.base,b.coefficient)))
    raise Unsupported('循环索引仅支持关于 ic 的仿射加减与常量乘法')


def broadcast_offset(offset, shape):
    if isinstance(offset, Affine):
        return Affine(np.broadcast_to(offset.base,shape), np.broadcast_to(offset.coefficient,shape))
    return np.broadcast_to(offset,shape)


def offsets_equal(offset, expected, mask, coefficient=0):
    actual = affine(offset)
    return (np.array_equal(np.broadcast_to(actual.base,mask.shape)[mask], expected[mask])
            and np.all(np.broadcast_to(actual.coefficient,mask.shape)[mask] == coefficient))


def terms(value):
    if isinstance(value, (Product, Read, Carry, Reduction)):
        return [value]
    if isinstance(value, Sum):
        return value.terms
    if isinstance(value, np.float32) and value == 0:
        return []
    raise Unsupported('卷积累加只支持输入×权重及零初值')


def signed_div(a, b):
    return np.trunc(np.divide(a, b)).astype(np.int32)


def analyze_conv(path, contract):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    if not module.verify():
        raise Unsupported('TTIR verifier 失败')
    function = module.get_function(module.get_entry_func_name())
    ops = []
    module.walk(ops.append)
    if len(contract['grid']) != 1:
        raise Unsupported('卷积只支持一维 grid')
    grid, block = contract['grid'][0], contract['block']
    if grid*block < int(np.prod(contract['output_shape'])):
        raise Unsupported('卷积输出未按 NCHW 完整覆盖')
    # 完整检查所有 program/lane；只限制同时存活的数组，不抽样输出或通道。
    chunk_programs = 128
    result = None
    for start in range(0,grid,chunk_programs):
        node = analyze_chunk(module,ops,contract,start,min(chunk_programs,grid-start))
        if result is None:
            result = node
        else:
            for accumulated, current in zip(result['proof']['terms'],node['proof']['terms']):
                accumulated['valid_activation_lanes'] += current['valid_activation_lanes']
    result['proof']['analysis'] = {'program_chunk':chunk_programs,
                                 'chunks':(grid+chunk_programs-1)//chunk_programs,
                                 'coverage':'all launched programs and lanes; no sampling'}
    return result


def analyze_chunk(module, ops, contract, program_start, grid):
    function = module.get_function(module.get_entry_func_name())
    if sum(op.get_name() == 'tt.func' for op in ops) != 1 or function.get_region(0).size() != 1:
        raise Unsupported('卷积只支持一个已内联的直线函数')
    loops = [op for op in ops if op.get_name() == 'scf.for']
    if len(loops) > 1 or any(op.get_num_regions() for op in ops
                           if op.get_name() not in ('builtin.module', 'tt.func', 'scf.for')):
        raise Unsupported('卷积归约只支持静态展开或单个 CI scf.for')
    batch, channels, height, width = contract['input_shape']
    cout, cin, kh_size, kw_size = contract['weight_shape']
    sh, sw = contract['strides']
    pt, pl, pb, pr = contract['pads']
    out_height = (height + pt + pb - kh_size)//sh + 1
    out_width = (width + pl + pr - kw_size)//sw + 1
    output_shape = [batch, cout, out_height, out_width]
    bias = contract['bias']
    nargs = 4 if bias else 3
    output_arg = nargs - 1
    if len(contract['grid']) != 1:
        raise Unsupported('卷积只支持一维 grid')
    if (batch != 1 or cin != channels or contract['output_shape'] != output_shape
            or kh_size not in (1, 3, 7) or kw_size not in (1, 3, 7)
            or sh not in (1, 2) or sw not in (1, 2)
            or contract['dilations'] != [1, 1] or contract['group'] != 1
            or contract['layout'] != 'NCHW' or contract['weight_layout'] != 'OIHW'
            or contract['aliasing'] != 'disjoint'):
        raise Unsupported('卷积子集要求 batch1、NCHW/OIHW、k1/3/7、s1/2、dilation1/group1 和正确输出 shape')
    if function.get_num_args() != nargs or any(str(function.args(i).get_type()) != '!tt.ptr<f32>' for i in range(nargs)):
        raise Unsupported('卷积参数应为 FP32 X/W/[B]/Z 指针')
    block = contract['block']
    n = cout * out_height * out_width
    values = {function.args(i).id(): Pointer(i) for i in range(nargs)}
    carry, yielded = Carry(), None
    if loops:
        loop = loops[0]
        if (loop.get_num_operands() != 4 or loop.get_num_results() != 1
                or loop.get_region(0).size() != 1):
            raise Unsupported('CI 循环必须只有一个迭代累加状态和一个 body block')
        body_ops = [op for op in ops if op.get_name() not in ('builtin.module','tt.func')
                    and op.get_block().get_parent().id() == loop.get_region(0).id()]
        body = body_ops[0].get_block()
        if body.get_num_arguments() != 2 or str(body.arg(0).get_type()) != 'i32':
            raise Unsupported('CI 循环只支持 i32 induction variable 和一个累加参数')
        values[body.arg(0).id()] = Affine(np.int64(0), np.int64(1))
        values[body.arg(1).id()] = carry
    literals = iter(line.split('arith.constant ', 1)[1].split(' : ', 1)[0]
                    for line in module.str_nodebug().splitlines() if ' = arith.constant ' in line)
    stores, reads, operation_names = [], [], []
    integer_ops = {'arith.addi','arith.subi','arith.muli','arith.divsi','arith.remsi','arith.andi'}
    predicates = {0: np.equal, 1: np.not_equal, 2: np.less, 3: np.less_equal,
                  4: np.greater, 5: np.greater_equal}
    for op in ops:
        name = op.get_name()
        if name in ('tt.func', 'builtin.module', 'tt.return'):
            continue
        operands = [values[op.get_operand(i).id()] for i in range(op.get_num_operands())]
        operation_names.append(name)
        result = None
        if name == 'arith.constant':
            literal = next(literals)
            dtype = str(op.get_result(0).get_type())
            if dtype == 'f32' or dtype.endswith('xf32>'):
                result = np.float32(float(literal.removeprefix('dense<').removesuffix('>')))
            elif dtype == 'i32' or dtype.endswith('xi32>'):
                result = np.int32(op.get_constant_value())
            else:
                raise Unsupported('卷积索引使用 i32，数值使用 f32')
        elif name == 'tt.get_program_id':
            if op.get_int_attr('axis') != 0:
                raise Unsupported('卷积只支持 program_id(0)')
            result = np.arange(program_start,program_start+grid, dtype=np.int32)[:, None]
        elif name == 'tt.make_range':
            result = np.arange(op.get_int_attr('start'), op.get_int_attr('end'), dtype=np.int32)[None, :]
        elif name == 'tt.splat':
            result = operands[0]
        elif name in integer_ops:
            result = integer(name,*operands)
            if isinstance(result, Affine):
                endpoints = [result.base, result.base + result.coefficient*(channels-1)]
                if any(np.any((v < -(2**31)) | (v >= 2**31)) for v in endpoints):
                    raise Unsupported('循环仿射索引的 i32 运算会溢出')
        elif name == 'arith.cmpi':
            if any(isinstance(v, Affine) for v in operands):
                raise Unsupported('卷积窗口 mask 必须与 ic 无关')
            result = predicates[op.get_int_attr('predicate')](*operands)
        elif name == 'tt.addptr':
            pointer, offset = operands
            result = Pointer(pointer.argument, integer('arith.addi',pointer.offset,offset))
        elif name == 'tt.load':
            pointer, mask, other = operands
            if pointer.argument not in ((0, 1, 2) if bias else (0, 1)) or other != 0:
                raise Unsupported('卷积只读取 X/W/[B]，padding 的 other 必须为零')
            offsets = broadcast_offset(pointer.offset, (grid, block))
            mask = np.broadcast_to(mask, (grid, block))
            size = [channels*height*width, cout*channels*kh_size*kw_size, cout][pointer.argument]
            address = affine(offsets)
            endpoints = [address.base, address.base + address.coefficient*(channels-1)]
            if any(np.any((v[mask] < 0) | (v[mask] >= size)) for v in endpoints):
                raise Unsupported('卷积有效读取超出输入或权重 Tensor')
            result = Read(pointer.argument, offsets, mask)
            reads.append(result)
        elif name == 'arith.mulf':
            if not all(isinstance(v, Read) for v in operands):
                raise Unsupported('卷积乘法必须直接连接两个 load 的 SSA 结果')
            result = Product(*operands)
        elif name == 'arith.addf':
            result = Sum(terms(operands[0]) + terms(operands[1]))
        elif name == 'scf.yield':
            if len(operands) != 1:
                raise Unsupported('CI 循环只能 yield 一个累加结果')
            yielded = terms(operands[0])
            if (len(yielded) != 1+kh_size*kw_size or yielded[0] is not carry
                    or not all(isinstance(v, Product) for v in yielded[1:])):
                raise Unsupported('CI 循环必须保留累加 SSA 并追加 KH×KW 个乘积')
        elif name == 'scf.for':
            if (any(not np.isscalar(v) for v in operands[:3])
                    or tuple(operands[:3]) != (0,channels,1)
                    or terms(operands[3]) != []):
                raise Unsupported('CI 循环要求范围 [0,Cin)、step1、零初值')
            result = Reduction(yielded[1:])
        elif name == 'tt.store':
            pointer, expression, mask = operands
            stores.append((pointer, expression, np.broadcast_to(mask, (grid, block))))
        else:
            raise Unsupported('尚未支持的卷积 TTIR 操作：' + name)
        if op.get_num_results():
            shape = op.get_result(0).get_shape()
            if shape is not None and shape != [block]:
                raise Unsupported('卷积 lane 必须是一维 BLOCK')
            values[op.get_result(0).id()] = result
    if len(stores) != 1:
        raise Unsupported('卷积只支持一次完整 store')
    pointer, expression, mask = stores[0]
    idx = np.arange(program_start*block,(program_start+grid)*block, dtype=np.int32).reshape(grid, block)
    valid = idx < n
    offsets = broadcast_offset(pointer.offset, idx.shape)
    if (pointer.argument != output_arg or not np.array_equal(mask, valid)
            or not offsets_equal(offsets,idx,valid)):
        raise Unsupported('卷积输出未按 NCHW 完整覆盖')
    summands = terms(expression)
    if bias:
        bias_read = summands[-1]
        if not isinstance(bias_read, Read) or bias_read.argument != 2:
            raise Unsupported('卷积 bias 必须在乘加归约之后由 B load 广播相加')
        products = summands[:-1]
    else:
        products = summands
    if loops:
        if len(products) != 1 or not isinstance(products[0], Reduction):
            raise Unsupported('输出必须消费 CI 循环的归约结果')
        products = products[0].products
    expected_products = kh_size*kw_size if loops else channels*kh_size*kw_size
    if len(products) != expected_products or not all(isinstance(p, Product) for p in products):
        raise Unsupported('卷积乘加项数量与 CI×KH×KW 不符')
    oc = idx//(out_height*out_width)
    oh, ow = (idx//out_width)%out_height, idx%out_width
    if bias and (not np.array_equal(bias_read.mask, valid)
                 or not offsets_equal(bias_read.offsets,oc,valid)):
        raise Unsupported('卷积 bias 未按 Cout 广播到输出空间')
    proof = []
    for i, product in enumerate(products):
        ic, kh, kw = i//(kh_size*kw_size), (i//kw_size)%kh_size, i%kw_size
        activation, weight = (product.lhs, product.rhs) if product.lhs.argument == 0 else (product.rhs, product.lhs)
        ih, iw = oh*sh+kh-pt, ow*sw+kw-pl
        active = valid & (ih >= 0) & (ih < height) & (iw >= 0) & (iw < width)
        x_index = ic*height*width + ih*width + iw
        w_index = ((oc*channels+ic)*kh_size+kh)*kw_size+kw
        if (activation.argument != 0 or weight.argument != 1
                or not np.array_equal(activation.mask, active) or not np.array_equal(weight.mask, valid)
                or not offsets_equal(activation.offsets,x_index,active,height*width if loops else 0)
                or not offsets_equal(weight.offsets,w_index,valid,kh_size*kw_size if loops else 0)):
            raise Unsupported(f'卷积第 {i} 项不符合 NCHW/OIHW 的 (ic,kh,kw)=({ic},{kh},{kw}) 映射')
        proof.append({'ic': ic, 'kh': kh, 'kw': kw, 'valid_activation_lanes': int(active.sum())})
    return {'op': 'Conv', 'shape': output_shape, 'kernel_shape': [kh_size, kw_size],
            'strides': contract['strides'], 'pads': contract['pads'], 'dilations': [1, 1], 'group': 1,
            'proof': {'parser': 'triton._C.libtriton.ir', 'ssa': 'Value.id',
                      'output_elements': n, 'grid': contract['grid'], 'block': block,
                      'products': len(products), 'loads': len(reads), 'terms': proof,
                      'reduction': {'kind':'scf.for' if loops else 'static-unroll',
                                    'iterations':channels if loops else 1,
                                    'total_products':channels*kh_size*kw_size,
                                    'index_proof':('exact base/coefficient equality for every output lane; no CI enumeration'
                                                   if loops else 'every static product and output lane')},
                      'bias': 'post-reduction B[oc]' if bias else 'none',
                      'operations': operation_names}}
