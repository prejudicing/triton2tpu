"""P2: scalar constants, variadic tensor inputs and rank1/2/4 static shapes."""
import triton
import triton.language as tl
import triton2tpu as t2t


@t2t.kernel(outputs='destination')
@triton.jit
def scalar(destination, X, N: tl.constexpr, MODE: tl.constexpr,
           ALPHA: tl.constexpr = 2.0, BETA: tl.constexpr = 1.0, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    x = tl.load(X+i, i < N, other=0)
    if MODE == 0:
        result = x*ALPHA+BETA
    elif MODE == 1:
        result = BETA-x
    elif MODE == 2:
        result = x-BETA
    elif MODE == 3:
        result = ALPHA*x+BETA
    elif MODE == 4:
        result = (x+BETA)*(x-BETA)
    elif MODE == 5:
        result = tl.maximum(x*ALPHA+BETA, 0)
    elif MODE == 6:
        result = x+ALPHA
    else:
        result = ALPHA+x
    tl.store(destination+i, result, i < N)


@t2t.kernel(outputs='out')
@triton.jit
def three(out, A, B, C, N: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    a = tl.load(A+i, i < N, other=0)
    b = tl.load(B+i, i < N, other=0)
    c = tl.load(C+i, i < N, other=0)
    tl.store(out+i, (a-b)*c, i < N)


@t2t.kernel(outputs='out')
@triton.jit
def four(A, out, B, C, D, N: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    a = tl.load(A+i, i < N, other=0)
    b = tl.load(B+i, i < N, other=0)
    c = tl.load(C+i, i < N, other=0)
    d = tl.load(D+i, i < N, other=0)
    tl.store(out+i, (a+b)*(c-d), i < N)


def _scalar(x, mode, alpha=2.0, beta=1.0):
    out = t2t.empty_like(x)
    scalar[lambda meta: (triton.cdiv(meta['N'], meta['BLOCK']),)](
        out, x, N=x.numel(), MODE=mode, ALPHA=alpha, BETA=beta)
    return {'result': out}


def scale_bias(x):
    return _scalar(x, 0)


def reverse_sub(x):
    return _scalar(x, 1, beta=2.0)


def subtract(x):
    return _scalar(x, 2, beta=2.0)


def constant_left(x):
    return _scalar(x, 3, alpha=-2.0, beta=.5)


def scalar_dag(x):
    return _scalar(x, 4)


def scalar_relu(x):
    return _scalar(x, 5)


def precise_constant(x):
    return _scalar(x, 6, alpha=3.1415927410125732)


def left_add(x):
    return _scalar(x, 7, alpha=.5)


def identity(x):
    return _scalar(x, 0, alpha=1.0, beta=0.0)


@t2t.kernel(outputs='destination')
@triton.jit
def copy_kernel(X, destination, N: tl.constexpr, BLOCK: tl.constexpr = 256):
    i = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    value = tl.load(X+i, i < N, other=0)
    tl.store(destination+i, value, i < N)


def copy_input(x):
    out = t2t.empty_like(x)
    copy_kernel[(triton.cdiv(x.numel(), 256),)](x, out, N=x.numel())
    return {'result': out}


def three_inputs(x, y, z):
    out = t2t.empty_like(x)
    three[(triton.cdiv(x.numel(), 256),)](out, x, y, z, N=x.numel())
    return {'result': out}


def four_inputs(x, y, z, w):
    out = t2t.empty_like(x)
    four[(triton.cdiv(x.numel(), 256),)](x, out, y, z, w, N=x.numel())
    return {'result': out}
