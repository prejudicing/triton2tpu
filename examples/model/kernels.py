"""Two separate kernel calls, connected by the exported model graph."""
import triton
import triton.language as tl


@triton.jit
def add(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X+i, i<N, other=0)
    b = tl.load(Y+i, i<N, other=0)
    tl.store(Z+i, a+b, i<N)


@triton.jit
def relu(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    a = tl.load(X+i, i<N, other=0)
    tl.store(Z+i, tl.maximum(a, 0), i<N)
