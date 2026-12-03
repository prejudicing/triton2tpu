"""真实 Triton MLIR SSA → 受限逐元素 Tensor 图；不按 Kernel 名字选择计算。"""
from dataclasses import dataclass
import numpy as np
from triton._C.libtriton import ir


class Unsupported(ValueError):
    """当前 Tensor 映射不能证明等价的 TTIR。"""


@dataclass
class Pointer:
    argument: int
    offset: object = 0


@dataclass
class Tensor:
    name: str


def analyze(path, contract):
    context = ir.context()
    ir.load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    if not module.verify():
        raise Unsupported('TTIR verifier 失败')
    function = module.get_function(module.get_entry_func_name())
    ops = []
    module.walk(ops.append)
    if sum(op.get_name() == 'tt.func' for op in ops) != 1 or function.get_region(0).size() != 1:
        raise Unsupported('只支持一个已内联的直线函数')
    if any(op.get_num_regions() for op in ops if op.get_name() not in ('builtin.module', 'tt.func')):
        raise Unsupported('不支持控制流或带 region 的归约')
    n, block = contract['n'], contract['block']
    if len(contract['grid']) != 1 or contract['aliasing'] != 'disjoint':
        raise Unsupported('只支持一维 grid 和互不别名的输入输出')
    grid = contract['grid'][0]
    arguments = contract['arguments']
    if function.get_num_args() != len(arguments) or any(str(function.args(i).get_type()) != '!tt.ptr<f32>' for i in range(len(arguments))):
        raise Unsupported('只支持 FP32 指针参数，标量参数必须专门化')
    values = {function.args(i).id(): Pointer(i) for i in range(len(arguments))}
    nodes = [{'name': a['name'], 'op': 'input', 'argument': i} for i, a in enumerate(arguments) if a['role'] == 'input']
    loads, stores, proof_ops = [], [], []
    # 当前 Triton Python binding 只提供整数常量 getter。浮点值从规范打印的
    # arith.constant 属性读取；遍历顺序对应真实 operation，SSA 仍由 Value.id 连接。
    literals = iter(line.split('arith.constant ', 1)[1].split(' : ', 1)[0]
                    for line in module.str_nodebug().splitlines() if ' = arith.constant ' in line)

    def node(op, inputs):
        name = f'v{len(nodes)}'
        nodes.append({'name': name, 'op': op, 'inputs': [v.name for v in inputs]})
        return Tensor(name)

    def memory(pointer, mask, role):
        if arguments[pointer.argument]['role'] != role:
            raise Unsupported(f'{role} 与指针参数的角色不一致')
        offsets = np.broadcast_to(pointer.offset, (grid, block))
        active = np.broadcast_to(mask, (grid, block))
        if not np.array_equal(offsets[active], np.arange(n)):
            raise Unsupported(f'{role} 访问不是对 [0,N) 的有序、完整且无冲突覆盖')
        return offsets, active

    for op in ops:
        name = op.get_name()
        if name in ('builtin.module', 'tt.func', 'tt.return'):
            continue
        operands = [values[op.get_operand(i).id()] for i in range(op.get_num_operands())]
        proof_ops.append(name)
        result = None
        if name == 'arith.constant':
            literal = next(literals)
            dtype = str(op.get_result(0).get_type())
            if dtype == 'f32' or dtype.endswith('xf32>'):
                result = np.float32(float(literal.removeprefix('dense<').removesuffix('>')))
            elif dtype == 'i32' or dtype.endswith('xi32>'):
                result = np.int32(op.get_constant_value())
            else:
                raise Unsupported('索引常量只支持 i32，计算常量只支持 f32')
        elif name == 'tt.get_program_id':
            if op.get_int_attr('axis') != 0:
                raise Unsupported('只支持 program_id(0)')
            result = np.arange(grid, dtype=np.int32)[:, None]
        elif name == 'tt.make_range':
            result = np.arange(op.get_int_attr('start'), op.get_int_attr('end'), dtype=np.int32)[None, :]
        elif name == 'tt.splat':
            result = operands[0]
        elif name in ('arith.addi', 'arith.muli'):
            result = {'arith.addi': np.add, 'arith.muli': np.multiply}[name](*operands)
        elif name == 'arith.cmpi':
            if op.get_int_attr('predicate') != 2:
                raise Unsupported('只支持 signed less-than Mask')
            result = np.less(*operands)
        elif name == 'tt.addptr':
            pointer, offset = operands
            result = Pointer(pointer.argument, np.add(pointer.offset, offset))
        elif name == 'tt.load':
            pointer, mask = operands[:2]
            offsets, active = memory(pointer, mask, 'input')
            loads.append((offsets, active))
            result = Tensor(arguments[pointer.argument]['name'])
        elif name in ('arith.addf', 'arith.subf', 'arith.mulf'):
            if not all(isinstance(v, Tensor) for v in operands):
                raise Unsupported('二元浮点计算只支持两个已加载的 Tensor 值')
            result = node({'arith.addf': 'Add', 'arith.subf': 'Sub', 'arith.mulf': 'Mul'}[name], operands)
        elif name in ('arith.maximumf', 'arith.maxnumf'):
            tensor, zero = operands if isinstance(operands[0], Tensor) else operands[::-1]
            if not isinstance(tensor, Tensor) or zero != 0:
                raise Unsupported('maximum 当前只转换为 ReLU(x,0)')
            result = node('Relu', [tensor])
        elif name == 'tt.store':
            pointer, tensor, mask = operands
            if not isinstance(tensor, Tensor):
                raise Unsupported('只支持从 Tensor 计算结果写回')
            offsets, active = memory(pointer, mask, 'output')
            stores.append((pointer.argument, tensor, offsets, active))
        else:
            raise Unsupported(f'尚未支持的 TTIR 操作：{name}')
        if op.get_num_results():
            shape = op.get_result(0).get_shape()
            if shape is not None and shape != [block]:
                raise Unsupported('只支持一维 BLOCK lane，不能丢弃其他布局轴')
            values[op.get_result(0).id()] = result
    if len(stores) != 1:
        raise Unsupported('只支持一次完整输出写入')
    output_arg, expression, offsets, active = stores[0]
    for read_offsets, read_mask in loads:
        if not np.array_equal(read_mask, active) or not np.array_equal(read_offsets[active], offsets[active]):
            raise Unsupported('load/store 的有效 lane 和索引映射不一致')
    for node in nodes:
        node['shape'] = [1, 1, 1, n]
    return {'nodes': nodes, 'result': expression.name, 'outputs': [expression.name], 'output': arguments[output_arg]['name'],
            'shape': [1, 1, 1, n], 'dtype': 'F32',
            'proof': {'parser': 'triton._C.libtriton.ir', 'ssa': 'Value.id',
                      'grid': contract['grid'], 'lane_shape': [block], 'valid_elements': n,
                      'mapping': 'active load/store offsets == arange(N), identical masks',
                      'loads': len(loads), 'stores': len(stores), 'operations': proof_ops}}
