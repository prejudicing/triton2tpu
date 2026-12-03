# 发布分支协作约定

当前分支 `release/0.1` 只保留用户构建、安装和运行需要的源码、测试与文档。

- 开发阶段源码和计划在 `main`；旧发布保留 `v0.1.0-rc.1` 标签。不要把 01～04、work_stage、my_test 或历史产物重新带入发布树。
- 旧本地数据已归档到仓库外，位置只记录于本机 `.git/info/development-archive.json`，不成为用户运行依赖。
- Python 包唯一源码为 `release/src/triton2tpu/`，内含明确适配的 ResNet18 实现；C++ 工程为 `compiler/`。
- clone 后通过 `python3 release/setup.py` 构建安装；固定依赖位于 `release/environments/`，产物/缓存/环境不提交。
- 语义分析和 TTIR→Top 在 C++ 实现。Python 只编排，不以标签、shape 或参考输出替代计算语义证明。
- 保留受限 schema、shape/grid/布局/别名/数值域契约；未支持计算明确拒绝，不静默回退。
- 真正验证 codegen、CModel 和独立参考，区分编译成功、数值通过和板端通过。新实验使用新输出目录。
- 两个 Python 环境保持隔离。传递 venv 解释器时保留符号链接路径，不能 `.resolve()` 到基础 Python。
- 改动后运行受影响回归；发布检查包含198项原生语义检查和发布API回归。
- 不自动推送远端、上传PyPI、选择公开许可证或部署硬件；按用户明确授权执行。
- 不启动子代理，除非用户明确要求并行代理工作。
