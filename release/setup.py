"""Build and install this clone; no experimental directories or prebuilt artifacts required."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=ROOT/".local")
    parser.add_argument("--mlir-dir", type=Path, default=Path("/usr/lib/llvm-20/lib/cmake/mlir"))
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    # A new prefix avoids overwriting an existing installation or its environments.
    prefix.mkdir(parents=True, exist_ok=False)
    logs=prefix/"logs";logs.mkdir()
    report=dict(status="running",prefix=str(prefix),steps=[])
    def save():
        (prefix/"install-report.json").write_text(json.dumps(report,indent=2)+"\n")
    def run(name, command, env=None):
        print(name,flush=True)
        with (logs/(name+".log")).open("w") as log:
            p=subprocess.run(list(map(str,command)),cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        report["steps"].append(dict(name=name,argv=list(map(str,command)),exit_code=p.returncode));save()
        if p.returncode:print((logs/(name+".log")).read_text()[-6000:])
        p.check_returncode()
    try:
        offline=["--offline"] if args.offline else []
        run("build",[sys.executable,ROOT/"release/build.py","--mlir-dir",args.mlir_dir,*offline])
        dist=ROOT/"release/dist"
        with tarfile.open(next(dist.glob("*-native.tar.gz"))) as archive:
            archive.extractall(prefix,filter="data")
        native=next(prefix.glob("*-native"));native.rename(prefix/"native")
        wheel=next(dist.glob("*.whl"))
        for label,version in (("gpu","3.11.17"),("backend","3.10.22")):
            run(label+"-venv",["uv","venv","--python",version,prefix/label])
            env=os.environ.copy();env["UV_PROJECT_ENVIRONMENT"]=str(prefix/label)
            run(label+"-sync",["uv","sync","--project",ROOT/"release/environments"/label,"--locked",*offline],env)
            run(label+"-install",["uv","pip","install","--python",prefix/label/"bin/python","--no-deps",wheel,*offline])
            run(label+"-check",["uv","pip","check","--python",prefix/label/"bin/python"])
        lines=["#!/usr/bin/env bash",
               "export TRITON2TPU_NATIVE_DIR="+shlex.quote(str(prefix/"native/bin")),
               "export TRITON2TPU_BACKEND_PYTHON="+shlex.quote(str(prefix/"backend/bin/python")),
               'export PATH='+shlex.quote(str(prefix/"gpu/bin"))+':"$PATH"']
        (prefix/"env.sh").write_text("\n".join(lines)+"\n")
        run("version",[prefix/"gpu/bin/triton2tpu","--version"])
        report["status"]="passed"
    except Exception as error:
        report.update(status="failed",error=str(error));raise
    finally:save()
    print("source "+shlex.quote(str(prefix/"env.sh")),flush=True)


if __name__=="__main__":main()
