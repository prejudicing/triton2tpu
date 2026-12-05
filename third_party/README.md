# 第三方板端 SDK

**许可核对（2026-12-05）：** 当前SDK快照没有顶层LICENSE/COPYING，部分文件只有版权声明。此次审核尚未确认整个SDK及runtime/runner二进制的再分发授权；根Apache-2.0许可证不覆盖供应商材料。对外整包分发前需取得明确授权，或排除SDK、改为用户自行获取。原件本轮未更改/删除，详细组件许可与未决项见[第三方许可说明](../THIRD_PARTY_NOTICES.md)。

## tpu-sdk-sg200x

目录：[tpu-sdk-sg200x/](tpu-sdk-sg200x/)。来源为 [Milk-V 官方仓库](https://github.com/milkv-duo/tpu-sdk-sg200x)，固定提交 `6fa0d80a635db13b6b9dc061d68b8da0593b79f3`，导入日期 2026-12-04。

这是父项目直接跟踪的普通目录，**不是 Git 子模块**。内层 `.git` 已移除，clone 本项目会获得文件，无需 `git submodule update` 或另行 clone SDK。后续改动与父项目一起查看 diff、提交和回退。

### 实际内容

| 路径 | 用途 |
| --- | --- |
| `bin/model_runner` | 通用模型执行程序，接收 `.cvimodel` 和 NPZ 输入 |
| `bin/cvimodel_tool` | 上游模型工具 |
| `samples/bin/cvi_sample_model_info` | 查看模型接口信息 |
| `samples/bin/cvi_sample_classifier_fused_preprocess` | 分类专用示例程序 |
| `include/` | runtime、kernel、math 等 C/C++ 接口头文件 |
| `lib/` | 配套 runtime、kernel、NPZ、zlib 等预编译库 |
| `opencv/`、`flatbuffers/` | 上游附带的依赖、头文件和工具 |
| `samples/` | 预编译示例、脚本及输入资源 |
| `envs_tpu_sdk.sh` | 配置 SDK 根目录下的工具和动态库路径 |
| `UPSTREAM.json` | 来源、提交、原文件清单、Git blob 与 SHA256 校验信息 |

导入上游的全部281个文件/符号链接，原始文件内容共34,712,048字节。上游主要是 SDK 发布物，没有独立 `.c/.cc/.cpp/.cxx` 实现文件；runtime 和 runner 实现不能通过这个仓库重新编译。头文件、预编译库和程序可以直接作为后续板端应用开发的依赖，新增应用源码可在父项目中独立管理。

### 平台边界

静态检查确认 `bin/model_runner` 是 RISC-V 64位、double-float ABI 的动态可执行程序，解释器为 `/lib/ld-musl-riscv64v0p7_xthead.so.1`，链接同目录 SDK 中的 libcviruntime/libcvikernel/libcnpy 等库。它不是 WSL x86_64 上的 CModel runner，不应直接在电脑上运行。

此前板端已确认 `uname -m` 为 riscv64，存在 `/dev/cvi-tpu0` 和 `/mnt/system/lib/libcviruntime.so`。仅同为 RISC-V 仍不能代替 loader、动态库、模型格式及实际执行兼容性验证；后续已传到当前板子的 `/mnt/tpu/tpu-sdk-sg200x`，281个上游文件/链接的哈希和模式核对通过，runner已能启动并打印 runtime 版本；后续 Add 及 ResNet18 100张已完成实板数值验收；这不替代新部署环境的兼容性测试。

### 后续部署方式

SDK 放在板端独立目录，不覆盖系统 `/mnt/system/lib/`。先在板上创建 `/mnt/tpu`，再从电脑仓库根目录复制：

```bash
scp -r third_party/tpu-sdk-sg200x root@192.168.42.1:/mnt/tpu/
```

板端进入 SDK 根目录后配置环境：

```bash
cd /mnt/tpu/tpu-sdk-sg200x
source ./envs_tpu_sdk.sh
```

这个版本不接受 `--help`：它会启动并打印用法，但以参数错误退出，不应将该退出码误认为动态库加载失败。模型和输入文件准备好、兼容性确认后，再通过 `model_runner --model ... --input ... --output ...` 执行。上述保留为新板子的手工部署参考；当前板子已完成传输，无需重复复制。系统原有 runtime 未覆盖。启动输出为 `Cvitek Runtime (1.4.0)t4.1.0-23-gb920beb@20230910`。

### 版权与来源

该固定提交没有单独的顶层 LICENSE/COPYING 文件。导入保留每个头文件等内容中已有的版权和许可声明，包括附带依赖的声明；本项目没有为这些上游文件重新授予许可证。来源和逐文件校验记录见 [UPSTREAM.json](tpu-sdk-sg200x/UPSTREAM.json)。

新增说明只放在本文件及 UPSTREAM.json，原上游文件未修改。后续修改上游文件时，可用清单识别与本次基线的差异。
