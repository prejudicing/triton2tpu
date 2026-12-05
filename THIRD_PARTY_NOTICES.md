# 第三方代码、依赖与分发说明

核对日期：2026-12-05。依据当前固定依赖、已安装发行包的元数据/许可证，以及官方上游许可文件。本清单记录范围和发现，**不是整个依赖树或供应商二进制已获再分发授权的证明**。

## 1. 本项目授权范围

项目自有源码、脚本、文档和图像采用 [Apache-2.0](LICENSE)。另有声明的文件、第三方材料及其许可文本保留原许可。根目录 LICENSE 不重新授权 `third_party/`、`licenses/`、模型权重、数据集或外部依赖。

`src/triton2tpu/_resnet/model.py` 与开发分支 `examples/pytorch_resnet18/model.py` 是 TorchVision-compatible ResNet18 参考/改写实现，按 BSD-3-Clause 声明并保留上游归属，全文见 [TorchVision 许可](licenses/TorchVision-0.25.0.txt)。因此 Python 包元数据使用 **Apache-2.0 AND BSD-3-Clause**，不把整个包误标成只有 Apache-2.0。

## 2. 主要构建及运行依赖

| 依赖/材料 | 许可与核对结果 | 分发时的要求 |
| --- | --- | --- |
| LLVM/MLIR 20.1.2 | Apache-2.0 WITH LLVM-exception，[固定版本全文](licenses/LLVM-20.1.2.txt) | 保留许可证、相关归属及适用的第三方声明；修改原代码需标注；LLVM exception 按原文适用，不能扩展为所有依赖的豁免 |
| Triton 3.9.0 | 主体 MIT，[许可](licenses/Triton-3.9.0.txt) | 保留版权和许可；wheel 内附 LLVM/CUDA 等组件不由 MIT 统一覆盖 |
| TPU-MLIR 1.30.2 | 主体 BSD-2-Clause，明确排除第三方组件，[许可](licenses/TPU-MLIR-1.30.2.txt) | 源码保留声明；二进制随附声明与免责声明；不能用主体许可推断所有 CModel/runtime 库的授权 |
| PyTorch 2.15.0 GPU | 发行包声明组合许可，含 Apache-2.0、LLVM-exception、BSD、BSL、ISC、MIT、Zlib | [主体文本](licenses/PyTorch-2.15.0.txt)及发行包完整 third_party notices 均应保留；CUDA 依赖另行判断 |
| PyTorch 2.10.0+cpu | 主体 BSD-3-Clause，包含其他组件 | 保留 [LICENSE](licenses/PyTorch-2.10.0.txt)、[NOTICE](licenses/PyTorch-2.10.0-NOTICE.txt)及各组件条件 |
| TorchVision 0.25.0+cpu | BSD-3-Clause，[许可](licenses/TorchVision-0.25.0.txt) | 保留版权/许可/免责声明；不得借上游或贡献者名称背书 |
| NumPy 1.24.3 | 主体 BSD-3-Clause；wheel 另含 OpenBLAS、GCC runtime 等材料 | 同时保留 [主体及wheel声明](licenses/NumPy-1.24.3.txt)和[附带组件说明](licenses/NumPy-1.24.3-bundled.txt)，不能漏掉 GPLv3 runtime exception 等条件 |
| opencv-python-headless 4.8.0.74 | 主体 Apache-2.0，wheel 另含第三方组件 | 保留 [主体许可](licenses/OpenCV-Python-4.8.0.74.txt)及[第三方许可](licenses/OpenCV-Python-4.8.0.74-third-party.txt)；它与板端 OpenCV3.2 不是同一个发行物 |
| ONNX 1.14.1 / onnxsim 0.4.17 / FlatBuffers 24.12.23 | 包元数据声明 Apache-2.0 | 重分发时保留各包实际 LICENSE/NOTICE 与修改声明，不仅附项目 LICENSE |
| ONNX Runtime 1.16.3 / setuptools 80.9.0 | 主体 MIT，发行包可能含第三方代码 | 保留发行包许可证及适用组件通知 |
| psutil 7.0.0 | BSD-3-Clause | 保留版权/许可/免责声明，不借原作者背书 |
| filelock 3.20.0 后端 / 4.3.1 GPU | 分别声明 Unlicense / MIT | 不能跨版本套用同一许可；以所安装版本许可为准 |
| NVIDIA CUDA/cuDNN/cuBLAS等 GPU 依赖 | 多数发行包明确标为 NVIDIA Proprietary；cuda-toolkit 13.2.2 元数据未声明许可 | 遵循具体产品EULA与可再分发组件清单；独立下载不等于取得随意打包分发权，不能称所有依赖均为开源 |
| certifi、tqdm等传递依赖 | 含 MPL-2.0 或 MPL/MIT 双许可；另有 PSF/HPND 等依赖 | 分发覆盖文件时保留适用许可，并按所选许可履行源码等义务；不能仅看顶层依赖 |

108条已安装环境依赖条目及其版本、原始许可字段摘要、发行包内许可文件位置见 [dependencies.json](licenses/dependencies.json)。这包含GPU30条、后端78条（均排除本项目）；相同项目可因环境或版本重复。元数据可能不完整，不能作为逐文件SBOM或自动许可兼容性结论。`cuda-toolkit` 未声明许可项仍保留，未自动归类为自由软件。

本项目默认源码安装让 uv 从锁文件分别取得这些发行包，不把它们装进本项目 Python wheel。若未来分发包含 `.local`、虚拟环境、容器、LLVM共享库或CUDA库的整包，必须重新核对其中每个实际文件及组件的分发条件；当前附录不替代发行包完整许可。原生工具还动态依赖 libLLVM、libstdc++、libgcc、glibc 等系统库，不能直接把整个系统运行环境当作 Apache-2.0 产物打包。

## 3. 已随仓库导入的 Milk-V SDK：授权待确认

`third_party/tpu-sdk-sg200x` 对应官方提交 `6fa0d80a635db13b6b9dc061d68b8da0593b79f3`。保留全部原始字节/符号链接及 [来源清单](third_party/tpu-sdk-sg200x/UPSTREAM.json)。

- 该快照没有顶层 LICENSE/COPYING；Cvitek/Bitmain 部分头文件仅写版权或 All rights reserved，runtime/runner 为预编译二进制。**尚未确认整个SDK及这些二进制的再分发授权**。公开可下载不能代替明确授权，本项目也不为它们授予 Apache-2.0。
- 随SDK的 OpenCV **3.2.0** 头文件有BSD类声明，全文另附 [对应上游许可](licenses/OpenCV-3.2.0.txt)；FlatBuffers **1.11.0** 部分头文件有Apache-2.0声明，见[对应上游文本](licenses/FlatBuffers-1.11.0.txt)。这些文本不构成对SDK全部二进制的授权。
- `include/cnpy.h` 声明 Carl Rogers 2011 / MIT，补存[上游许可](licenses/cnpy.txt)；zlib.h 自带 zlib 许可，继续原样保留。不能据此把供应商改动或其他库统一认定为 MIT/Zlib。
- 本轮没有改变或删除SDK原件，也没有确认厂商授权。**对外再分发整包前，需取得供应商对所用版本的明确授权，或从分发物排除SDK、改为用户自行向供应商获取。** 此项是未解决的分发条件，不应标记为全部合规。Git历史中的旧SDK副本也不会因添加LICENSE而获得新授权。

## 4. 权重与数据

预训练权重、ImageNetV2、测试图片及下载的上游源码快照不由项目许可证重新授权；默认发布树不包含这些资产。按各自来源的许可/使用条款取得与使用，不能把TorchVision源码许可证自动当成所有模型权重或数据集的许可证。

## 5. 通知随产物保留

- 源码分发保留 LICENSE、NOTICE、本文及 licenses/，保留原有文件头归属。
- Python wheel/sdist 通过 PEP639 `license-files` 带入这些材料；包许可证表达式为 Apache-2.0 AND BSD-3-Clause。
- CMake 安装原生工具时把同一材料放入 `share/triton2tpu/`。这不意味着第三方共享库或SDK可任意分发。
- 复制、修改或增加第三方代码时，更新本文、来源清单和相应完整许可，标记修改，不删除上游版权/NOTICE。

所存许可文本的来源与SHA256见 [sources.json](licenses/sources.json)。以下官方入口用于核对：
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0)、[LLVM20.1.2](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.2/llvm/LICENSE.TXT)、[Triton3.9.0](https://github.com/triton-lang/triton/blob/v3.9.0/LICENSE)、[TPU-MLIR1.30.2](https://github.com/sophgo/tpu-mlir/blob/v1.30.2/LICENSE)、[TorchVision0.25.0](https://github.com/pytorch/vision/blob/v0.25.0/LICENSE)、[NVIDIA CUDA EULA](https://docs.nvidia.com/cuda/eula/index.html)、[SDK官方来源](https://github.com/milkv-duo/tpu-sdk-sg200x)。具体适用条款以相应发行物所附原文和有效授权为准。
