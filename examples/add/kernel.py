"""A standalone user Triton function; output pointer comes first."""
import triton
import triton.language as tl


@triton.jit
def add_relu(destination, left, right, size: tl.constexpr, tile: tl.constexpr):
    index = tl.program_id(0) * tile + tl.arange(0, tile)
    a = tl.load(left + index, index < size, other=0)
    b = tl.load(right + index, index < size, other=0)
    tl.store(destination + index, tl.maximum(a + b, 0), index < size)
