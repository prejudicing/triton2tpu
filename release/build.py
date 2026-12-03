"""Build allowlisted RC artifacts; never package a working-directory snapshot."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import tarfile
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
VERSION = "0.1.0rc1"
TOOLS = ("triton2tpu-opt", "triton2tpu-compile", "triton2tpu-kernel")
RESNET_FILES = ("model.py", "triton_model.py", "triton_topology.py", "triton_contracts.py",
                "triton_conv_kernels.py", "triton_head_kernels.py", "triton_pointwise_kernels.py", "tpu_pipeline.py")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mlir-dir", type=Path, default=Path("/usr/lib/llvm-20/lib/cmake/mlir"))
    args = parser.parse_args()
    build = ROOT/"release/build"/str(time.time_ns())
    logs = build/"logs"
    logs.mkdir(parents=True)
    dist = build/"dist"
    dist.mkdir()
    def run(name, command):
        print(name, flush=True)
        with (logs/(name+".log")).open("w") as log:
            p = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if p.returncode:
            print((logs/(name+".log")).read_text()[-6000:])
        p.check_returncode()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    info = dict(version=VERSION, source_revision=revision, platform=platform.platform(),
                source_dirty=bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
                toolchain="LLVM/MLIR 20.1.2; Ubuntu 24.04 x86_64; external libLLVM.so.20.1")
    native_build, native = build/"native-build", build/f"triton2tpu-{VERSION}-ubuntu24.04-x86_64-native"
    run("configure", ["cmake", "-S", str(ROOT/"compiler"), "-B", str(native_build), "-G", "Ninja",
                      "-DMLIR_DIR="+str(args.mlir_dir), "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=ON"])
    run("native-build", ["cmake", "--build", str(native_build), "-j", "3"])
    run("ctest", ["ctest", "--test-dir", str(native_build), "--output-on-failure", "-V"])
    run("native-install", ["cmake", "--install", str(native_build), "--prefix", str(native)])
    dependencies = subprocess.check_output(["ldd", str(native/"bin/triton2tpu-kernel")], text=True)
    (native/"DEPENDENCIES.txt").write_text(dependencies)
    notice = Path("/usr/share/doc/llvm-20/copyright")
    shutil.copy2(notice, native/"LLVM-COPYRIGHT.txt")
    (native/"manifest.json").write_text(json.dumps({**info, "tools":{n:sha(native/"bin"/n) for n in TOOLS}},indent=2)+"\n")
    with tarfile.open(dist/(native.name+".tar.gz"), "w:gz") as archive:
        archive.add(native, arcname=native.name)

    wheel_source = build/"wheel-source"
    shutil.copytree(ROOT/"release/src", wheel_source/"src")
    for filename in ("pyproject.toml", "README.md"):
        shutil.copy2(ROOT/"release"/filename, wheel_source/filename)
    package = wheel_source/"src/triton2tpu"
    resnet = package/"_resnet"
    resnet.mkdir()
    (resnet/"__init__.py").write_text('"""Audited ResNet18 example modules, frozen into this wheel."""\n')
    for filename in RESNET_FILES:
        text = (ROOT/"examples/pytorch_resnet18"/filename).read_text()
        text = text.replace('PROJECT = Path(__file__).resolve().parents[2]\nsys.path.append(str(PROJECT / "compiler/scripts"))\nfrom official_backend import OfficialBackend',
                            'from ..official_backend import OfficialBackend')
        for name in ("model", "triton_contracts", "triton_topology", "triton_conv_kernels", "triton_head_kernels", "triton_pointwise_kernels"):
            text = text.replace("from "+name+" import ", "from ."+name+" import ")
        (resnet/filename).write_text(text)
    (package/"build-info.json").write_text(json.dumps(info,indent=2)+"\n")
    run("wheel", ["uv", "build", str(wheel_source), "--wheel", "--out-dir", str(dist), "--offline"])
    (dist/".gitignore").unlink(missing_ok=True)
    wheel = next(dist.glob("*.whl"))
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()
        assert not any("results/" in n or "assets/" in n or "validation/" in n or n.endswith((".pth", ".cvimodel", ".cubin")) for n in names)
        assert all(not n.endswith(".py") or b"/home/lzb" not in archive.read(n) for n in names)

    source_name = f"triton2tpu-{VERSION}-source"
    source_files = []
    for name in tracked:
        if not name:
            continue
        if name.startswith(("compiler/include/", "compiler/lib/", "compiler/tools/", "compiler/test/", "compiler/examples/", "release/src/", "release/environments/")):
            source_files.append(name)
        elif name in ("compiler/CMakeLists.txt", "release/build.py", "release/README.md", "release/pyproject.toml", "release/accept.py", "compiler/scripts/conv_options.py", "compiler/scripts/head_options.py"):
            source_files.append(name)
        elif name.startswith("examples/pytorch_resnet18/") and Path(name).name in RESNET_FILES:
            source_files.append(name)
    with tarfile.open(dist/(source_name+".tar.gz"), "w:gz") as archive:
        for name in sorted(source_files):
            archive.add(ROOT/name, arcname=source_name+"/"+name, recursive=False)
        archive.add(ROOT/"release/README.md", arcname=source_name+"/README.md")
    files = {p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(dist.iterdir())}
    (dist/"manifest.json").write_text(json.dumps({**info,"files":files,"source_files":sorted(source_files),"build_logs":str(logs)},indent=2)+"\n")
    (dist/"SHA256SUMS").write_text("".join(f"{sha(p)}  {p.name}\n" for p in sorted(dist.iterdir())))
    destination = ROOT/"release/dist"
    destination.mkdir(exist_ok=True)
    for p in dist.iterdir():
        shutil.copy2(p, destination/p.name)
    (ROOT/"release/validation/build.json").write_text(json.dumps(dict(build=str(build),dist=str(destination),logs=str(logs)),indent=2)+"\n")
    print(destination, flush=True)


if __name__ == "__main__":
    main()
