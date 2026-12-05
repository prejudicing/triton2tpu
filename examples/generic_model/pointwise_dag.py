"""P1: multiple elementwise operations inside one real Triton kernel."""
import triton
import triton.language as tl
import triton2tpu as t2t


@t2t.kernel(outputs="Z")
@triton.jit
def expression(X, Y, Z, N: tl.constexpr, MODE: tl.constexpr,
               BLOCK: tl.constexpr = 256, BAD_ADDRESS: tl.constexpr = False,
               BAD_MASK: tl.constexpr = False, THRESHOLD: tl.constexpr = 0):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    mask = i < (N-1 if BAD_MASK else N)
    a = tl.load(X+i, mask, other=0)
    b = tl.load(Y+(i*2 if BAD_ADDRESS else i), mask, other=0)
    if MODE == 0:
        result = (a+b)*b
    elif MODE == 1:
        result = tl.maximum(a-b, THRESHOLD)
    elif MODE == 2:
        result = tl.maximum((a+b)*(a-b), THRESHOLD)
    elif MODE == 3:
        shared = a+b
        result = shared*shared+(a-b)
    elif MODE == 4:
        result = tl.maximum(a+b, THRESHOLD)+tl.maximum(a-b, THRESHOLD)
    elif MODE == 5:
        result = tl.maximum(a, THRESHOLD)*b
    elif MODE == 6:
        result = a*a
    elif MODE == 7:
        result = (b-a)*(a+b)
    else:
        result = (a+b)+1  # Scalar arithmetic is outside P1.
    tl.store(Z+i, result, mask)


def _model(x, y, mode):
    result = t2t.empty_like(x)
    expression[lambda meta: (triton.cdiv(meta['N'], meta['BLOCK']),)](
        x, y, result, N=x.numel(), MODE=mode)
    return {'result': result}


def mul_chain(x, y):
    return _model(x, y, 0)


def sub_relu(x, y):
    return _model(x, y, 1)


def fork_join(x, y):
    return _model(x, y, 2)


def shared_value(x, y):
    return _model(x, y, 3)


def parallel_relu(x, y):
    return _model(x, y, 4)


def relu_mul(x, y):
    return _model(x, y, 5)


def square(x, y):
    return _model(x, y, 6)


def ordered_sub(x, y):
    return _model(x, y, 7)
