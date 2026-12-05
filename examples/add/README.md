# 单 kernel：Add + ReLU

实际硬件测试请按 [Add + ReLU 板端手动测试](BOARD_TEST.md) 操作，包含电脑编译、输入准备、上传、板端执行和结果取回比较。

需要反复测试部署包时，可使用独立的 [BoardSession 自动测试工具](../../tools/board/README.md)，自动上传、运行和取回结果。

在仓库根目录 source 安装配置后：

```bash
python examples/run.py --case add
```

本目录 [kernel.py](kernel.py) 是完整的用户 Triton 函数，[invocation.json](invocation.json) 描述角色、shape、constexpr和启动。示例自动生成 FP32 输入，调用已安装的编译器生成 `.cvimodel`，随后由独立的 `examples/verify.py` 运行 Top/Tpu/CModel，再将实际输出与 `numpy.maximum(left+right,0)` 做精确比较。

说明与输出目录见[示例总入口](../README.md)。
