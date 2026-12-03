"""池化的实际 load/归约证明；FC 复用 1×1 点积证明；Flatten 为主机图 view。"""
from dataclasses import dataclass
import numpy as np
from triton._C.libtriton import ir
from adapter import Pointer, Unsupported
from conv_adapter import analyze_conv, integer


@dataclass
class Read:
    offsets: np.ndarray
    mask: np.ndarray
    other: np.float32


@dataclass
class Aggregate:
    kind: str
    reads: list


@dataclass
class Scale:
    source: Aggregate
    factor: np.float32


def leaves(value, kind):
    if isinstance(value, Read):
        return [value]
    if isinstance(value, Aggregate) and value.kind == kind:
        return value.reads
    identity = -np.inf if kind == 'max' else 0
    if isinstance(value,np.float32) and value == identity:
        return []
    raise Unsupported('池化归约的 SSA 或初值不符合 '+kind)


def float_constant(literal):
    literal = literal.removeprefix('dense<').removesuffix('>')
    if literal.startswith('0x'):
        dtype = np.uint32 if len(literal) == 10 else np.uint64
        return np.float32(np.array(int(literal,16),dtype=dtype).view(
            np.float32 if dtype == np.uint32 else np.float64)[()])
    return np.float32(float(literal))


def analyze_pool(path, contract):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path),context)
    if not module.verify():
        raise Unsupported('TTIR verifier 失败')
    ops = []
    module.walk(ops.append)
    function = module.get_function(module.get_entry_func_name())
    if (sum(op.get_name() == 'tt.func' for op in ops) != 1
            or function.get_region(0).size() != 1
            or any(op.get_num_regions() for op in ops if op.get_name() not in ('tt.func','builtin.module'))):
        raise Unsupported('池化只支持已内联、展开窗口的单一直线函数')
    if function.get_num_args() != 2 or any(str(function.args(i).get_type()) != '!tt.ptr<f32>' for i in range(2)):
        raise Unsupported('池化参数必须为 FP32 X/Z 指针')
    if len(contract['grid']) != 1 or contract['layout'] != 'NCHW' or contract['aliasing'] != 'disjoint':
        raise Unsupported('池化要求一维 grid、NCHW 和独立输出')
    batch, channels, hi, wi = contract['input_shape']
    kh, kw = contract['kernel_shape']
    sh, sw = contract['strides']
    pt, pl, pb, pr = contract['pads']
    ho, wo = (hi+pt+pb-kh)//sh+1, (wi+pl+pr-kw)//sw+1
    if batch != 1 or contract['output_shape'] != [1,channels,ho,wo]:
        raise Unsupported('池化仅支持 batch1 和 floor 输出 shape')
    n, block, total_grid = channels*ho*wo, contract['block'], contract['grid'][0]
    if total_grid*block < n:
        raise Unsupported('池化输出未完整覆盖')
    operation_names = []
    for start in range(0,total_grid,128):
        grid = min(128,total_grid-start)
        shape = (grid,block)
        values = {function.args(i).id():Pointer(i) for i in range(2)}
        literals = iter(line.split('arith.constant ',1)[1].split(' : ',1)[0]
                        for line in module.str_nodebug().splitlines() if ' = arith.constant ' in line)
        stores = []
        for op in ops:
            name = op.get_name()
            if name in ('tt.func','builtin.module','tt.return'):
                continue
            args = [values[op.get_operand(i).id()] for i in range(op.get_num_operands())]
            if start == 0:
                operation_names.append(name)
            result = None
            if name == 'arith.constant':
                literal = next(literals)
                dtype = str(op.get_result(0).get_type())
                if dtype == 'f32' or dtype.endswith('xf32>'):
                    result = float_constant(literal)
                elif dtype == 'i32' or dtype.endswith('xi32>'):
                    result = np.int32(op.get_constant_value())
                else:
                    raise Unsupported('池化只支持 i32 索引和 f32 数值')
            elif name == 'tt.get_program_id':
                if op.get_int_attr('axis') != 0:
                    raise Unsupported('池化只支持 program_id(0)')
                result = np.arange(start,start+grid,dtype=np.int32)[:,None]
            elif name == 'tt.make_range':
                result = np.arange(op.get_int_attr('start'),op.get_int_attr('end'),dtype=np.int32)[None,:]
            elif name == 'tt.splat':
                result = args[0]
            elif name in ('arith.addi','arith.subi','arith.muli','arith.divsi','arith.remsi','arith.andi'):
                result = integer(name,*args)
            elif name == 'arith.cmpi':
                result = {0:np.equal,1:np.not_equal,2:np.less,3:np.less_equal,
                          4:np.greater,5:np.greater_equal}[op.get_int_attr('predicate')](*args)
            elif name == 'tt.addptr':
                result = Pointer(args[0].argument,np.add(args[0].offset,args[1]))
            elif name == 'tt.load':
                pointer, mask, other = args
                if pointer.argument != 0 or not isinstance(other,np.float32):
                    raise Unsupported('池化必须读取 X，masked other 必须为 f32 常量')
                offsets, mask = np.broadcast_to(pointer.offset,shape), np.broadcast_to(mask,shape)
                if np.any((offsets[mask]<0) | (offsets[mask]>=channels*hi*wi)):
                    raise Unsupported('池化有效读取超出输入 Tensor')
                result = Read(offsets,mask,other)
            elif name in ('arith.maximumf','arith.maxnumf','arith.addf'):
                kind = 'sum' if name == 'arith.addf' else 'max'
                result = Aggregate(kind,leaves(args[0],kind)+leaves(args[1],kind))
            elif name == 'arith.mulf':
                source, factor = args if isinstance(args[0],Aggregate) else args[::-1]
                if not isinstance(source,Aggregate) or source.kind != 'sum' or not isinstance(factor,np.float32):
                    raise Unsupported('平均池化必须为窗口求和乘常量倒数')
                result = Scale(source,factor)
            elif name == 'arith.divf':
                source, divisor = args
                if not isinstance(source,Aggregate) or source.kind != 'sum' or not isinstance(divisor,np.float32):
                    raise Unsupported('平均池化必须为窗口求和除以常量面积')
                result = Scale(source,np.float32(1)/divisor)
            elif name == 'tt.store':
                stores.append((args[0],args[1],np.broadcast_to(args[2],shape)))
            else:
                raise Unsupported('尚未支持的池化 TTIR 操作：'+name)
            if op.get_num_results():
                lane = op.get_result(0).get_shape()
                if lane is not None and lane != [block]:
                    raise Unsupported('池化 lane 必须是一维 BLOCK')
                values[op.get_result(0).id()] = result
        if len(stores) != 1:
            raise Unsupported('池化要求一次完整 store')
        pointer, expression, mask = stores[0]
        idx = np.arange(start*block,(start+grid)*block,dtype=np.int32).reshape(shape)
        valid = idx<n
        if (pointer.argument != 1 or not np.array_equal(mask,valid)
                or not np.array_equal(np.broadcast_to(pointer.offset,shape)[valid],idx[valid])):
            raise Unsupported('池化输出未按 NCHW 完整覆盖')
        if isinstance(expression,Scale):
            if (expression.factor != np.float32(1/(kh*kw)) or kh != hi or kw != wi
                    or contract['pads'] != [0]*4 or [ho,wo] != [1,1]):
                raise Unsupported('GlobalAvgPool 的除数或全局窗口不符')
            reads, op_name, other = expression.source.reads, 'AvgPool', np.float32(0)
        elif isinstance(expression,Aggregate) and expression.kind == 'max':
            reads, op_name, other = expression.reads, 'MaxPool', np.float32(-np.inf)
        else:
            raise Unsupported('输出 SSA 不是 MaxPool 或 GlobalAvgPool')
        if len(reads) != kh*kw:
            raise Unsupported('池化必须完整归约 KH×KW 个窗口元素')
        channel, oh, ow = idx//(ho*wo),(idx//wo)%ho,idx%wo
        for i,read in enumerate(reads):
            ih, iw = oh*sh+i//kw-pt, ow*sw+i%kw-pl
            active = valid & (ih>=0) & (ih<hi) & (iw>=0) & (iw<wi)
            offsets = channel*hi*wi+ih*wi+iw
            if (read.other != other or not np.array_equal(read.mask,active)
                    or not np.array_equal(read.offsets[active],offsets[active])):
                raise Unsupported(f'池化窗口第 {i} 项的地址、mask 或 padding other 不符')
    return {'op':op_name,'shape':contract['output_shape'],'kernel_shape':[kh,kw],
            'strides':[sh,sw],'pads':[pt,pl,pb,pr],
            'proof':{'parser':'triton._C.libtriton.ir','ssa':'Value.id','window_reads':kh*kw,
                     'output_elements':n,'coverage':'all launched programs and lanes; chunks of 128 programs',
                     'padding_other':'-inf' if op_name == 'MaxPool' else '0',
                     'operations':operation_names}}


def analyze_linear(path, contract):
    if (contract['input_shape'] != [1,contract['weight_shape'][1]]
            or contract['output_shape'] != [1,contract['weight_shape'][0]]
            or contract['weight_layout'] != 'OI' or contract['layout'] != 'contiguous'):
        raise Unsupported('FC 子集要求 X[1,K]、OI 权重 W[N,K] 和输出 [1,N]')
    n,k = contract['weight_shape']
    # FC 与 H=W=1 的逐通道点积访问完全相同；先复用实际 SSA/地址证明，
    # 再依据连续布局把该已证明的点积恢复为 X @ W.T + B。
    proof = analyze_conv(path,{**contract,'input_shape':[1,k,1,1],
                              'weight_shape':[n,k,1,1],'output_shape':[1,n,1,1],
                              'layout':'NCHW','weight_layout':'OIHW', 'bias':True,
                              'strides':[1,1],'pads':[0]*4,'dilations':[1,1],'group':1})['proof']
    return {'op':'MatMul','shape':[1,n],'right_transpose':True,
            'proof':{**proof,'equivalence':'H=W=1 pointwise dot -> X[1,K] @ W[N,K].T + B[N]'}}


def flatten_node(name, source, input_shape, layout):
    if layout != 'NCHW-contiguous' or len(input_shape) != 4:
        raise Unsupported('Flatten 只支持连续 NCHW 的 batch 后维度合并')
    output_shape = [input_shape[0],int(np.prod(input_shape[1:]))]
    return {'name':name,'op':'Reshape','inputs':[source],'shape':output_shape,
            'proof':{'origin':'host graph view; no Triton copy kernel',
                     'input_shape':input_shape,'layout':layout,
                     'mapping':'output[n,j] and input.reshape(N,-1)[n,j] share the same linear address'}}
