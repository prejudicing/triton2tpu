"""Static composition of real Triton kernels; no graph or contract files to write."""
import triton
import triton.language as tl
import triton2tpu as t2t


@t2t.kernel(outputs="destination", block="TILE")
@triton.jit
def add(destination, left, right, N: tl.constexpr, TILE: tl.constexpr = 256):
    index = tl.program_id(0)*TILE+tl.arange(0, TILE)
    a = tl.load(left+index, index < N, other=0)
    b = tl.load(right+index, index < N, other=0)
    tl.store(destination+index, a+b, index < N)


@t2t.kernel(outputs="Z")
@triton.jit
def relu(X, Z, N: tl.constexpr, BLOCK: tl.constexpr = 256):
    index = tl.program_id(0)*BLOCK+tl.arange(0, BLOCK)
    x = tl.load(X+index, index < N, other=0)
    tl.store(Z+index, tl.maximum(x, 0), index < N)


def model(x, y):
    total = t2t.empty_like(x)
    add[lambda meta: (triton.cdiv(meta['N'], meta['TILE']),)](total, x, y, N=x.numel())
    result = t2t.empty_like(total)
    relu[lambda meta: (triton.cdiv(meta['N'], meta['BLOCK']),)](total, result, N=total.numel())
    return {'prediction': result}


def residual(x, y):
    branch = model(x, y)['prediction']
    result = t2t.empty_like(x)
    add[(triton.cdiv(x.numel(), 256),)](result, branch, x, N=x.numel())
    return {'prediction': result, 'branch': branch}
