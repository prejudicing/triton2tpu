"""Static row programs: real reductions, math, selection and normalization."""
import triton
import triton.language as tl
import triton2tpu as t2t

@t2t.kernel(outputs='Z')
@triton.jit
def rows(X, Z, C: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row*C + col, col < C, other=0)
    if MODE == 0:
        y = tl.sum(x, 0)
    elif MODE == 1:
        y = tl.max(tl.where(col < C, x, -float('inf')), 0)
    elif MODE == 2:
        y = tl.exp(x)
    elif MODE == 3:
        y = tl.log(x)
    elif MODE == 4:
        y = tl.sqrt(x)
    elif MODE == 5:
        y = tl.rsqrt(x)
    elif MODE == 6:
        y = tl.abs(x)
    elif MODE == 7:
        y = tl.where(x > 0, x, -x)
    elif MODE == 8:
        m = tl.max(tl.where(col < C, x, -float('inf')), 0)
        e = tl.exp(x - m)
        s = tl.sum(tl.where(col < C, e, 0), 0)
        y = e / s
    elif MODE == 9:
        mean = tl.sum(x, 0) / C
        d = x - mean
        variance = tl.sum(tl.where(col < C, d*d, 0), 0) / C
        y = d * tl.rsqrt(variance + 1.e-5)
    else:
        variance = tl.sum(x*x, 0) / C
        y = x * tl.rsqrt(variance + 1.e-5)
    if MODE <= 1:
        tl.store(Z + row, y)
    else:
        tl.store(Z + row*C + col, y, col < C)

def apply(x, mode):
    r, c = x.shape
    y = t2t.empty((r, 1) if mode <= 1 else x.shape)
    rows[(r,)](x, y, c, triton.next_power_of_2(c), mode)
    return y

def sum_rows(x): return apply(x, 0)
def max_rows(x): return apply(x, 1)
def exp(x): return apply(x, 2)
def log(x): return apply(x, 3)
def sqrt(x): return apply(x, 4)
def rsqrt(x): return apply(x, 5)
def abs(x): return apply(x, 6)
def select(x): return apply(x, 7)
def softmax(x): return apply(x, 8)
def layer_norm(x): return apply(x, 9)
def rms_norm(x): return apply(x, 10)
