# 两个 kernel 的模型串联

```bash
python examples/run.py --case model
```

从仓库根目录运行。[kernels.py](kernels.py) 分别实现 Add 和 ReLU；[export.py](export.py) 通过 Triton 编译器取得两份真实 TTIR，同时明确记录 `X/Y → sum → activation` 的连接和调用契约。

测试脚本调用已安装的 `compile-model`，完成 C++ 模型串联和目标编译；编译结束后，独立调用 `examples/verify.py` 执行 Top/Tpu/CModel，并以 NumPy 参考核对实际结果。两份 TTIR 都由本次源码编译实际生成，不读取预存 IR。
