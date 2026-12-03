"""Small finite FP32 inputs for compiler/examples/user_kernels.py."""
import numpy as np
x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025)
y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape)
np.savez("input.npz",left=x,right=y)
