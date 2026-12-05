# 开发主线与发布准备

`main` 保存完整开发源码、测试、设计记录和01～04历史实验；功能分支合入 main 后，再准备面向用户的发布候选。旧 `release/0.1` 保留，新分支名为 `release/0.2`，包版本 `0.2.0rc1`。

## 开发入口

```bash
uv sync --locked
cmake -S compiler -B compiler/build/generic -G Ninja \
  -DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir -DCMAKE_BUILD_TYPE=Release
cmake --build compiler/build/generic -j 3
ctest --test-dir compiler/build/generic --output-on-failure
```

后端独立配置在 `environments/backend/`。已存在的 `.venv-cmodel` 仍可用于原开发实验；不要覆盖本地 `.local` 安装来代替干净安装验收。能力和证据见 [转换清单](../work_stage/CONVERSION_MATRIX.md)。

## 发布文件选择

[tools/release/files.json](../tools/release/files.json) 定义发布允许保留的文件/目录；[overlay](../tools/release/overlay/) 提供面向用户的 README 和使用说明。发布副本保留 Python/C++ 全部编译器源码、安装配置、锁文件、用户示例及板端SDK；开发测试/夹具、实验目录、内部过程文档和发布准备工具留在 main。

以下命令在已提交的 main 上建立**单独工作目录**，不安装依赖、不构建、不执行验收、不推送远程：

```bash
python3 tools/release/prepare.py \
  --ref main --branch release/0.2 \
  --destination ../triton2tpu-release-0.2
```

准备工具根据 Git 跟踪文件筛选，并使用 overlay 替换用户说明。生成后可查看 `git -C ../triton2tpu-release-0.2 diff --stat`；提交整理结果后，发布分支即可独立 clone。分支或目标目录已存在时，不自动删除或覆盖。

发布中的 CMake 默认关闭不存在的开发测试；main 保留原生 CTest。用户示例验证脚本仍可独立运行，不属于编译命令。

## 当前验收边界

1035项原生检查及相关GPU/CModel/实板结果是此前开发阶段证据。此次发布准备仅做文件清单、语法、包元数据及链接等静态检查。**新发布候选的全新 checkout 安装、编译和执行验收由维护者手动完成**，准备工具不会代替或标记通过。

本地 `.venv*`、`.local`、`output`、build/results/assets/datasets 和板端凭据不进入发布树。开发过程中不要使用无差别 `git add .` 提交连接凭据。

## 本次准备记录

2026-12-05：main以 `80d2f5f` 合并功能分支；用户发布树提交为 `release/0.2` 的 `dbeac02`，工作目录 `../triton2tpu-release-0.2`。原工作目录停留在main，两个工作区均独立管理。

已做静态检查：49个Python源码AST、项目版本与锁定元数据、13份用户Markdown的本地链接、50个Git跟踪核心源码文件与main逐字节一致。未执行新发布候选的安装、构建、运行或实板验收，也未推送远程。发布候选README明确尚未完成全新checkout验收。

## 手动验收及许可更新

2026-12-05：维护者确认完成0.2.0rc1全新checkout安装与使用手动验收，并展示通用Add→ReLU的Top/TPU/CModel对独立NumPy参考严格相等。先前“待手动验收”是准备阶段记录，当前状态已更新；本轮助手未重新安装、执行模型或实板测试。

自有项目采用Apache-2.0；ResNet18参考实现明确BSD-3-Clause例外，包元数据使用Apache-2.0 AND BSD-3-Clause。LICENSE/NOTICE/THIRD_PARTY_NOTICES及licenses/进入发布清单、wheel/sdist与CMake安装的share/triton2tpu。外部依赖保留原许可，108条环境依赖元数据快照仅为清单；Milk-V SDK整体与供应商二进制再分发授权尚未确认，见根第三方说明，不能据此声称全部合规。
