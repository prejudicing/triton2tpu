
import torch
import triton
import triton.language as tl
import ast


@triton.jit
def add_kernel(A, B, C):
    a = tl.load(A)
    b = tl.load(B)
    c = a + b
    tl.store(C, c)


# 1. 查看源代码
print("========== Source ==========")
print(add_kernel.src)

# 2. 查看 AST
print("========== AST ==========")
tree = ast.parse(add_kernel.src)
print(ast.dump(tree, indent=4))

# 3. 准备 GPU Tensor
A = torch.tensor([3.0], device="cuda")
B = torch.tensor([5.0], device="cuda")
C = torch.empty_like(A)

# 4. 触发 JIT 编译并执行
kernel = add_kernel[(1,)](A, B, C)

# 5. 查看各层编译产物
for name in ["ttir", "ttgir", "llir", "ptx"]:
    print(f"========== {name.upper()} ==========")
    print(kernel.asm[name])

# 6. 保存 CUBIN
with open("add.cubin", "wb") as f:
    f.write(kernel.asm["cubin"])

print("Result:", C)
