# 0.1.0rc1 发布候选验收

日期：2026-12-03。结论：本机独立目录、全新虚拟环境、已安装发行包的验收通过；不等同于新操作系统或真实 TPU 板端验收。

## 版本和分支

- 原工程此前未初始化 Git，已建立 `main` 基线提交 `fcb6d6f`，保留源码与文档；实验产物保留本地并忽略。
- 发布候选分支：`release/0.1`。
- 受测发行物源码提交：`b8c1682`，构建时工作区干净；后续验收文档提交不改变受测运行代码。
- Python 发行版本：`0.1.0rc1`；本地标签：`v0.1.0-rc.1`。
- 发行目录：[dist/](dist/)，未上传 PyPI、未推送远端、未部署板端。

## 交付内容

| 文件 | 内容 |
| --- | --- |
| `triton2tpu-0.1.0rc1-py3-none-any.whl` | 可安装 Python CLI/API、固定本例 ResNet18 模块、后端进程编排 |
| `triton2tpu-0.1.0rc1-ubuntu24.04-x86_64-native.tar.gz` | 三个原生工具、动态依赖说明、LLVM 许可告知 |
| `triton2tpu-0.1.0rc1-source.tar.gz` | C++ 源码/测试、Python 包源码、构建/验收程序、固定依赖 profile |
| `manifest.json` | 构建提交、平台、原始构建文件哈希和源码白名单 |
| `validation-report.json` | 最终验收步骤、退出码、环境来源和受测发行文件哈希 |
| `SHA256SUMS` | 最终交付目录校验和，含追加的验收报告 |

三个代码发行物均不含旧实验结果、模型权重、数据集、虚拟环境或编译缓存。源码包保留真正的语义 fixture 和测试；这些属于编译器验收，不是阶段性运行产物。输入 checkpoint 和图片由验收程序显式复制到独立目录，不读取旧 TTIR/图/折叠权重。

## 环境与依赖

| 组件 | 已验证版本 |
| --- | --- |
| 系统 | Ubuntu 24.04.5 LTS x86_64，WSL |
| LLVM/MLIR | 20.1.2，系统 SDK/运行库 |
| CMake / GCC | 3.28.3 / GCC 13 |
| uv | 0.13.0 |
| GPU profile | Python 3.11.17、torch 2.15.0、Triton 3.9.0、NumPy 1.24.3 |
| Backend profile | Python 3.10.22、torch 2.10.0+cpu、TorchVision 0.25.0+cpu、TPU-MLIR 1.30.2、NumPy 1.24.3 |
| GPU | 本机 NVIDIA RTX 3060，实际用于新 JIT/GPU 推理 |
| 目标模型 | CV181X BF16、TPU_STATIC |

完整直接/传递依赖由两个 profile 的 `pyproject.toml` 和 `uv.lock` 固定，保留上游包要求，不混合 Python/MLIR 动态库。两个新环境均通过 `uv pip check`，并断言包/依赖安装位置属于各自新环境、未启用 system-site-packages。

验收工作区：`/tmp/triton2tpu-accept-hf69blj5/`。实际 CLI/API/后端运行来自新环境 site-packages；C++ 从解压源码重建，另测解压的原生发行工具。可复用下载缓存、系统 SDK 和 GPU Driver；没有隔离或重新安装这些系统组件，因此不称为容器/新机器矩阵通过。

## 实际结果

| 验收项 | 结果 |
| --- | --- |
| wheel 内容/哈希、源码/原生包解压 | 通过，未携带运行产物/数据资产 |
| 独立环境安装、CLI 版本、依赖一致性 | GPU/Backend 两侧均通过 |
| 解压源码重新构建 | 通过 |
| 源码 CTest | 5 个 suite、198 项语义检查通过 |
| 发行原生工具回归 | 同一组 198 项检查通过，不计为额外 198 个新用例 |
| 单 kernel 源码 CLI | Add→ReLU 完成 TTIR→Top→目标编译、Top/Tpu/CModel；CModel 与独立 NumPy 精确一致 |
| 显式模型包 CLI | 两 kernel Add→ReLU 图完成目标编译/实际执行；CModel 与独立 NumPy 精确一致 |
| 完整 ResNet18 CLI | 三张图 fresh GPU/CPU 12 检查点对照、Top/Tpu/CModel logits 对照通过既有规则 |
| 新部署包 | 23,840,792 字节；三图 logits 与既有原生 CModel 输出逐位一致 |
| CPU fallback | 最终 IR 为 TPU_STATIC，无 tpu.GenericCpu |
| 错误 kernel 契约 | 不完整 grid 被原生阶段拒绝，无 `.cvimodel`，无静默回退 |
| 虚拟环境路径回归 | `release/test_api.py` 通过，解释器符号链接被保留 |

ResNet18 输出 SHA256：`3c3badaac0dbbccd4d18bedb4ab59dc63fe636ce6e417aa7717f363e19b45375`。当前文件哈希/运行目录可因编译元数据不同而不同，验收重点还包括真实数值比较，不能只凭模型文件哈希推断正确性。

## 本次发现与修复

首轮独立验收在启动后端时失败：把虚拟环境解释器路径 `.resolve()` 为基础 Python，导致已安装包不可见。已改用保留符号链接的绝对路径，并增加最小回归测试。原失败完整记录保留在 `/tmp/triton2tpu-rc-jirbj7om/`，最终在另一个全新工作区重跑全部验收。

未做板端、生产业务样本、并发/稳定性或性能 SLA 验收；不因候选包通过就把任意 Triton/混合模型、任意 Linux 平台或透明 TPU JIT 标记为支持。已有的 ImageNetV2 全量实验属于项目历史成果，本次没有重新运行 10,000 张。

## 复现

构建：`python3 release/build.py`。它按白名单构建，原生构建/CTest/wheel 日志保存在本地 `release/build/<构建编号>/logs/`，生成 `release/dist/`。

重新验收必须使用新工作区：

```bash
python3 release/accept.py --dist release/dist \
  --checkpoint /absolute/path/resnet18-f37072fd.pth \
  --image /absolute/path/hub-dog.jpg /absolute/path/vision-dog1.jpg /absolute/path/vision-dog2.jpg
```

验收程序目前从 uv 下载缓存按原锁文件安装（`--offline`）；新机器先按 README 的在线安装步骤填充缓存，再执行。完整原始执行日志在最终工作区 `logs/`，发行目录附带机器可读验收回执。
