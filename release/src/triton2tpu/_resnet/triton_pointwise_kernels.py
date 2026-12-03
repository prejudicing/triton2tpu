"""连续 FP32 张量的五种最小逐元素 Kernel，OP 在导出时专门化。"""
import triton
import triton.language as tl


@triton.jit
def pointwise(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr, OP: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + idx, mask, other=0)
    if OP == 0:
        y = tl.load(Y + idx, mask, other=0)
        value = x + y
    elif OP == 1:
        y = tl.load(Y + idx, mask, other=0)
        value = x - y
    elif OP == 2:
        y = tl.load(Y + idx, mask, other=0)
        value = x * y
    elif OP == 3:
        value = tl.maximum(x, 0)
    else:
        y = tl.load(Y + idx, mask, other=0)
        value = tl.maximum(x + y, 0)
    tl.store(Z + idx, value, mask)


@triton.jit
def strided(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + 2 * idx, mask, other=0)
    y = tl.load(Y + idx, mask, other=0)
    tl.store(Z + idx, x + y, mask)


@triton.jit
def incomplete_store(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, other=0)
    y = tl.load(Y + idx, idx < N, other=0)
    tl.store(Z + idx, x + y, idx < N - 1)


@triton.jit
def sine(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, other=0)
    tl.store(Z + idx, tl.sin(x), idx < N)


@triton.jit
def reduction(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + idx, idx < N, other=0)
    tl.store(Z + idx, tl.sum(x, 0), idx < N)
