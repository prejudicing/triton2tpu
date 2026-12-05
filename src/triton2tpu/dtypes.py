"""Logical source dtypes and the explicit FP32 deployment transport ABI."""
SIGNATURES = {'float32': '*fp32', 'float16': '*fp16', 'bfloat16': '*bf16', 'bool': '*i1'}


def source_values(array, dtype):
    """Convert host values to source storage precision, carried as FP32 numbers."""
    import numpy as np
    x = np.asarray(array)
    if dtype == 'float16':
        return x.astype(np.float16).astype(np.float32)
    if dtype == 'bfloat16':
        x = np.asarray(x, dtype=np.float32)
        bits = x.view(np.uint32)
        rounded = (bits + np.uint32(0x7fff) + ((bits >> 16) & 1)) & np.uint32(0xffff0000)
        return rounded.view(np.float32)
    if dtype == 'bool':
        return x.astype(np.bool_).astype(np.float32)
    return x.astype(np.float32)
