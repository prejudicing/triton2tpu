# 第一阶段：环境配置与最小验证

本目录集中保存最初的环境配置脚本、独立 CModel uv 配置、两端 Add 验证脚本，以及原始成功/失败结果。

| 内容 | 入口 |
| --- | --- |
| 首次 Triton 源码环境验证 | [results/README.md](results/README.md) |
| 项目 uv 环境与 GPU Add 验证 | [results/project-environment/README.md](results/project-environment/README.md) |
| TPU-MLIR / CModel 配置与兼容处理 | [results/cmodel-environment/README.md](results/cmodel-environment/README.md) |
| 手写 Top Add 的成功 CModel 基线 | [results/cmodel-add-bf16-v2/report.json](results/cmodel-add-bf16-v2/report.json) |
| CModel 独立 uv 依赖与锁文件 | [environments/cmodel/](environments/cmodel/) |

两套本地虚拟环境位于项目根目录，供两个阶段共用。GPU 环境使用根目录 `pyproject.toml` / `uv.lock`；CModel 环境使用本目录 `environments/cmodel/`。不直接移动现有虚拟环境，确保它们内部的解释器路径和命令入口有效。

## 从项目根目录运行

```bash
# GPU 环境
uv sync --locked
uv run --locked python 01-environment-validation/scripts/export_add.py \
  --n 1025 --output 01-environment-validation/results/my-add

# CModel 环境
bash 01-environment-validation/scripts/setup_cmodel.sh
bash 01-environment-validation/scripts/cmodel.sh tpuc-opt --version
bash 01-environment-validation/scripts/cmodel.sh python \
  01-environment-validation/scripts/verify_cmodel.py \
  --input 01-environment-validation/results/project-environment/add-n256/data.npz \
  --output 01-environment-validation/results/my-cmodel-add
```

输出目录必须不存在。`export_add.py` 导出真实 TTIR 并执行 GPU Add；`verify_cmodel.py` 独立构造 Top Add 并执行 CV181X BF16 编译和 CModel 验证，尚不涉及 TTIR→Top Adapter。

## 目录迁移记录

原根目录 `scripts/`、`results/` 等内容已按阶段重新归档，旧路径与新路径映射见 [path-mapping.json](path-mapping.json)。历史日志、JSON 报告、IR 调试位置、缓存代码与源码快照保留原始内容，因此其中会出现迁移前的路径；阅读入口及当前脚本路径已更新。

迁移后已重新检查环境入口与 GPU TTIR 导出，结果见 [results/layout-check-add/](results/layout-check-add/)；跨阶段脚本调用通过完整四路线回归，结果见 [第二阶段迁移验证](../02-four-routes/results/layout-check/report.json)。
