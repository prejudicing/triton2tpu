"""Proven finite FP32 selections, with flat and row launch layouts."""
import triton
import triton.language as tl
import triton2tpu as t2t

@triton.jit
def expression(x, y, MODE: tl.constexpr):
    if MODE == 0:
        z = tl.where(x > 0, x, 0.)
    elif MODE == 1:
        z = tl.where(0. >= x, 0., x)
    elif MODE == 2:
        z = tl.where(x < 0, -x, x)
    elif MODE == 3:
        z = tl.where(x >= 0, x, x*.125)
    elif MODE == 4:
        z = tl.where(0. < x, x, .1*x)
    elif MODE == 5:
        z = tl.where(x > y, x, y)
    elif MODE == 6:
        z = tl.where(x <= y, x, y)
    elif MODE == 7:
        z = tl.where(x >= 1.5, x, 1.5)
    elif MODE == 8:
        z = tl.where(x > -1.5, -1.5, x)
    elif MODE == 9:
        lower = tl.where(x < -.5, -.5, x)
        z = tl.where(lower <= 1.5, lower, 1.5)
    elif MODE == 10:
        v = x+y
        z = tl.where(v > 0, v, v*.25)
    elif MODE == 11:
        a = x-y
        b = x+y
        z = tl.where(a < b, b, a)
    elif MODE == 12:
        z = tl.where(x < y, y, x)
    elif MODE == 13:
        z = tl.where(x >= y, y, x)
    elif MODE == 14:
        z = tl.where(x <= 0, x*.25, x)
    elif MODE == 15:
        z = tl.where(x > 0, x, x*1.)
    elif MODE == 16:
        z = tl.where(x <= 0, -x, x)
    elif MODE == 17:
        z = tl.where(x < 1.5, 1.5, x)
    elif MODE == 18:
        z = tl.where(x > y, y, x)
    elif MODE == 19:
        z = tl.where(x > 0, x, -1.*x)
    elif MODE == 20:
        z = tl.where(x > 0, x+y, x*y)
    elif MODE == 21:
        z = tl.where(y > 0, x, x*.125)
    elif MODE == 22:
        z = tl.where(x == 0, y, x)
    elif MODE == 23:
        z = tl.where(x > 0, x, (x+1.)*.125)
    elif MODE == 24:
        z = tl.where(x > 0, x, x*2.)
    else:
        z = tl.where(x > float('inf'), x, 0.)
    return z

@t2t.kernel(outputs='Z')
@triton.jit
def flat(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X+i, i<N, other=0.)
    y = tl.load(Y+i, i<N, other=0.)
    z = expression(x, y, MODE)
    tl.store(Z+i, z, i<N)

@t2t.kernel(outputs='Z')
@triton.jit
def rows(X, Y, Z, C: tl.constexpr, BLOCK: tl.constexpr, MODE: tl.constexpr, REDUCE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X+row*C+col, col<C, other=0.)
    y = tl.load(Y+row*C+col, col<C, other=0.)
    z = expression(x, y, MODE)
    if REDUCE:
        z = tl.sum(tl.where(col<C, z, 0.), 0)
        tl.store(Z+row, z)
    else:
        tl.store(Z+row*C+col, z, col<C)

# Explicit static composition. No entry name or mode is used by the C++ proof.
def apply(x, y, mode, row_layout=False, reduce=False):
    z = t2t.empty((x.shape[0], 1) if reduce else x.shape)
    if row_layout:
        r, c = x.shape
        rows[(r,)](x, y, z, c, triton.next_power_of_2(c), mode, reduce)
    else:
        n = x.numel()
        flat[(triton.cdiv(n, 64),)](x, y, z, n, 64, mode)
    return z

def relu(x): return apply(x, x, 0)
def leaky_relu(x): return apply(x, x, 3)
def maximum(x, y): return apply(x, y, 5)
def minimum(x, y): return apply(x, y, 6)
def clip(x): return apply(x, x, 9)
def row_maximum_sum(x, y): return apply(x, y, 5, True, True)
