# 发布分支 clone 验收

2026-12-03，0.1.0rc2。受测运行源码提交 `d3a0d30`；后续提交只补充验收说明。

## 检查方式

1. 从 `release/0.1` 建立一次真正的、单分支新 clone，不复制工作区未跟踪文件。
2. 确认初始根目录只有 `.git`、`.gitignore`、README、协作约定、compiler、release、examples、docs，无01～04、旧环境、数据集、运行结果或预制发行包。
3. 直接执行 `python3 release/setup.py --offline`，从当前 clone 源码构建和安装；可使用已下载的 uv 缓存、系统 LLVM SDK/GPU Driver。
4. 从该 clone 生成的源码包、原生包、wheel 在另一独立工作区运行 `release/accept.py`。

本次离线只是复用下载缓存，不读取旧虚拟环境或旧实验导出包。首次在线安装不需要加 `--offline`。当前验证平台是 Ubuntu24.04 x86_64 / LLVM20.1.2 / RTX3060。

## 结果

| 项目 | 结果 |
| --- | --- |
| 新 clone 的源码树与依赖 | 无开发阶段目录，安装不依赖旧 checkout |
| setup 默认安装 | 构建、198项语义检查、两环境安装、pip check 和 CLI 版本均通过 |
| 解压源码重建与发行工具 | 各自通过同一组198项语义检查，不重复计算用例数量 |
| 单 kernel CLI | Add→ReLU 目标编译、Top/Tpu/CModel及独立NumPy数值对照通过 |
| 显式模型包 CLI | Add→ReLU 图编译与实际CModel数值对照通过 |
| ResNet18 CLI | 三张图片的GPU/CPU检查点、Top/Tpu/CModel输出通过既定规则 |
| 错误契约 | 不完整grid被拒绝，不生成部署包，无静默回退 |
| 模型源码整理 | 正式包中9个ResNet模块与已验收rc1 wheel中的内容逐字节一致；构建不再生成这些模块 |
| Git状态 | clone安装后仅产生被忽略的安装/构建文件，源码状态干净 |

原始日志位于本次本地 clone 和验收工作区。位置记录在本机 `.git/info/clone-acceptance.json`，不进入用户源码或成为运行依赖。旧开发数据已移出工作区，本地位置记录在 `.git/info/development-archive.json`；源码历史保留于 `main`，旧发布保留 `v0.1.0-rc.1`。

上述验证共享本机操作系统、SDK和Driver，不等同于新OS/容器矩阵、真实TPU板端或生产业务验收，也没有新增10,000张全量评测。

## 构建后可直接运行的示例

2026-12-03 补充 `examples/run.py`，使用已安装的rc2包执行，未修改编译器运行代码。默认不下载权重/图片，不读取旧实验或测试fixture中的TTIR。

- 单kernel：独立Add→ReLU源码、1025元素尾块、实际Top/Tpu/CModel；输出与NumPy精确一致。
- 两kernel模型：从本例源码重新生成两份真实TTIR、契约和连接图；实际CModel输出与NumPy精确一致。
- ResNet18：固定seed生成受控参数和RGB图片，完整导出、C++编译、GPU/CPU检查点及Top/Tpu/CModel对照通过。参数不是预训练权重，不报告分类准确率。

本地验收命令为 `python examples/run.py --output output/examples-verified`。总报告、逐阶段日志和实际数值结果保存在该被忽略的输出目录；三项全部通过。仍可用 `--checkpoint` 和 `--image` 对用户提供的预训练参数/图片执行相同流程。没有因此重新运行核心198项或全量数据集，原生编译器和安装API未改变。
