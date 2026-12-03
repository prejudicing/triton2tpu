"""在现有 Triton CUDA 环境运行 Add，并保存真实 TTIR 与复现契约。"""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(X, Y, Z, N: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    x = tl.load(X + idx, mask, other=0)
    y = tl.load(Y + idx, mask, other=0)
    tl.store(Z + idx, x + y, mask)


def git_info(source):
    def run(*args):
        result = subprocess.run(
            ["git", "-C", str(source), *args], capture_output=True, text=True
        )
        return result.stdout.strip() if result.returncode == 0 else None

    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=1025)
    parser.add_argument("--block", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    # 小整数的二进制分数可由 FP32 精确表示，便于严格排查索引问题。
    i = np.arange(args.n, dtype=np.int64)
    x_host = ((i % 97) - 48).astype(np.float32) / 8
    y_host = ((i % 53) - 26).astype(np.float32) / 16
    reference = x_host + y_host  # 独立 CPU 参考
    x = torch.from_numpy(x_host).cuda()
    y = torch.from_numpy(y_host).cuda()
    z = torch.full_like(x, float("nan"))
    grid = (triton.cdiv(args.n, args.block),)
    compiled = add_kernel[grid](x, y, z, args.n, args.block)
    torch.cuda.synchronize()
    actual = z.cpu().numpy()
    (args.output / "kernel.ttir").write_text(compiled.asm["ttir"])
    np.savez(args.output / "data.npz", x=x_host, y=y_host, reference=reference, actual=actual)
    passed = bool(np.array_equal(reference, actual))
    source = Path(__file__).resolve()
    metadata = {
        "schema_version": 1,
        "kernel": "add_kernel",
        "grid": list(grid),
        "arguments": [
            {"name": name, "type": "*fp32", "role": role, "shape": [args.n], "layout": "contiguous"}
            for name, role in (("X", "input"), ("Y", "input"), ("Z", "output"))
        ],
        "constexpr": {"N": args.n, "BLOCK": args.block},
        "aliasing": "X, Y, Z 为独立分配，互不别名",
        "comparison": {"rule": "exact equality", "data_scope": "确定性有限二进制分数，不覆盖任意 FP32 特殊值", "passed": passed},
        "execution": "NVIDIA CUDA；尚未进行 Top/CV181X 编译或 TPU 执行",
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "triton": triton.__version__,
            "triton_path": triton.__file__,
            "triton_source": git_info(Path(triton.__file__).parent),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "target": asdict(triton.runtime.driver.active.get_current_target()),
            "compile_options": {
                name: getattr(compiled.metadata, name)
                for name in ("num_warps", "num_ctas", "num_stages")
            },
            "nvidia_smi": subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout,
        },
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "command": [sys.executable, *sys.argv],
    }
    (args.output / "kernel.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(json.dumps({"n": args.n, "block": args.block, "grid": grid, "passed": passed, "output": str(args.output)}))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
