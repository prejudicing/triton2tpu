"""Independent user kernels: output-first ABI and no operator labels in invocation."""
import triton
import triton.language as tl


@triton.jit
def residual_activation(destination, left, right, size: tl.constexpr, tile: tl.constexpr):
    index=tl.program_id(0)*tile+tl.arange(0,tile)
    a=tl.load(left+index,index<size,other=0)
    b=tl.load(right+index,index<size,other=0)
    tl.store(destination+index,tl.maximum(a+b,0),index<size)


@triton.jit
def difference(destination, left, right, size: tl.constexpr, tile: tl.constexpr):
    index=tl.program_id(0)*tile+tl.arange(0,tile)
    a=tl.load(left+index,index<size,other=0)
    b=tl.load(right+index,index<size,other=0)
    tl.store(destination+index,a-b,index<size)


@triton.jit
def activation(destination, source, size: tl.constexpr, tile: tl.constexpr):
    index=tl.program_id(0)*tile+tl.arange(0,tile)
    x=tl.load(source+index,index<size,other=0)
    tl.store(destination+index,tl.maximum(x,0),index<size)
