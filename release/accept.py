"""Verify installed artifacts in a fresh workspace, not via a development checkout."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import zipfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", nargs="+", type=Path, required=True)
    parser.add_argument("--offline", action="store_true", help="Use an already populated uv cache")
    args = parser.parse_args()
    dist = args.dist.resolve()
    root = args.workspace.resolve() if args.workspace else Path(tempfile.mkdtemp(prefix="triton2tpu-accept-"))
    root.mkdir(parents=True,exist_ok=True)
    logs=root/"logs";logs.mkdir(exist_ok=True)
    env=os.environ.copy()
    for name in ("PYTHONPATH","PYTHONHOME","VIRTUAL_ENV","UV_PROJECT_ENVIRONMENT","LD_LIBRARY_PATH"):
        env.pop(name,None)
    env["PYTHONNOUSERSITE"]="1"
    env["TRITON_CACHE_DIR"]=str(root/"triton-cache")
    report=dict(status="running",workspace=str(root),steps=[],scope="fresh venvs and extracted artifacts; shared OS/LLVM/GPU driver and uv cache")
    def save(): (root/"validation-report.json").write_text(json.dumps(report,indent=2)+"\n")
    def run(name,command):
        print(name,flush=True)
        with (logs/(name+".log")).open("w") as log:
            p=subprocess.run(list(map(str,command)),cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        report["steps"].append(dict(name=name,argv=list(map(str,command)),exit_code=p.returncode));save()
        if p.returncode:print((logs/(name+".log")).read_text()[-5000:])
        p.check_returncode()
    try:
        for line in (dist/"SHA256SUMS").read_text().splitlines():
            digest,name=line.split("  ",1)
            assert hashlib.sha256((dist/name).read_bytes()).hexdigest()==digest,name
        for pattern in ("*-source.tar.gz","*-native.tar.gz"):
            with tarfile.open(next(dist.glob(pattern))) as archive:
                archive.extractall(root,filter="data")
        source=next(root.glob("*-source"));native=next(root.glob("*-native"))
        wheel=next(dist.glob("*.whl"))
        with zipfile.ZipFile(wheel) as archive:
            assert not any("results/" in n or "assets/" in n or n.endswith((".pth",".cubin",".cvimodel")) for n in archive.namelist())
        for label,version in (("gpu","3.11.17"),("backend","3.10.22")):
            directory=root/label
            run(label+"-venv",["uv","venv","--python",version,directory,"--allow-existing"])
            sync_env=env.copy();sync_env["UV_PROJECT_ENVIRONMENT"]=str(directory)
            with (logs/(label+"-sync.log")).open("w") as log:
                p=subprocess.run(["uv","sync","--project",str(source/"release/environments"/label),"--locked"]+(["--offline"] if args.offline else []),cwd=root,env=sync_env,stdout=log,stderr=subprocess.STDOUT)
            report["steps"].append(dict(name=label+"-sync",exit_code=p.returncode));save();p.check_returncode()
            run(label+"-install",["uv","pip","install","--python",directory/"bin/python","--no-deps",wheel])
            run(label+"-pip-check",["uv","pip","check","--python",directory/"bin/python"])
        env["TRITON2TPU_NATIVE_DIR"]=str(native/"bin")
        env["TRITON2TPU_BACKEND_PYTHON"]=str(root/"backend/bin/python")
        gpu=root/"gpu/bin/triton2tpu";backend=root/"backend/bin/triton2tpu"
        run("installed-version",[gpu,"--version"])
        run("native-rebuild-configure",["cmake","-S",source/"compiler","-B",root/"native-build","-G","Ninja","-DMLIR_DIR=/usr/lib/llvm-20/lib/cmake/mlir","-DCMAKE_BUILD_TYPE=Release"])
        run("native-rebuild",["cmake","--build",root/"native-build","-j","3"])
        run("ctest",["ctest","--test-dir",root/"native-build","--output-on-failure","-V"])
        # Run the same 198 checks against shipped binaries as well as the source rebuild.
        for script,tool,fixtures in (("check.py","triton2tpu-opt","Inputs"),("check_conv.py","triton2tpu-opt","ConvInputs"),
                ("check_head.py","triton2tpu-opt","HeadInputs"),("check_model.py","triton2tpu-compile","ModelInputs"),
                ("check_kernel.py","triton2tpu-kernel",".")):
            run("shipped-"+script,[root/"backend/bin/python",source/"compiler/test"/script,native/"bin"/tool,source/"compiler/test"/fixtures])
        fixture=root/"kernel-input";fixture.mkdir()
        shutil.copy2(source/"compiler/examples/user_kernels.py",fixture/"kernel.py")
        shutil.copy2(source/"compiler/examples/add_relu.json",fixture/"invocation.json")
        run("generate-data",[root/"backend/bin/python","-c", "import numpy as np; x=((np.arange(1025)%17)-8).astype(np.float32).reshape(1,1,1,1025); y=((np.arange(1025)%7)-3).astype(np.float32).reshape(x.shape); np.savez('kernel-input/data.npz',left=x,right=y)"])
        run("kernel",[gpu,"compile-kernel",fixture/"kernel.py","--function","residual_activation","--invocation",fixture/"invocation.json","--data",fixture/"data.npz","--output",root/"kernel-output","--run"])
        run("kernel-values",[root/"backend/bin/python","-c","import numpy as np; d=np.load('kernel-input/data.npz'); np.testing.assert_array_equal(np.load('kernel-output/cmodel.logical.npz')['destination'],np.maximum(d['left']+d['right'],0))"])
        package=root/"model-input";shutil.copytree(source/"compiler/test/ModelInputs/pointwise",package)
        run("model-data",[root/"backend/bin/python","-c","import numpy as np; np.savez('model-input/weights.npz'); d=np.load('kernel-input/data.npz'); np.savez('model-input/inputs.npz',X=d['left'],Y=d['right'])"])
        run("model",[backend,"compile-model",package,"--data",package/"inputs.npz","--output",root/"model-output","--run"])
        run("model-values",[root/"backend/bin/python","-c","import numpy as np; d=np.load('kernel-input/data.npz'); np.testing.assert_array_equal(np.load('model-output/cmodel.logical.npz')['activation'],np.maximum(d['left']+d['right'],0))"])
        inputs=root/"external-inputs";inputs.mkdir()
        checkpoint=inputs/args.checkpoint.name;shutil.copy2(args.checkpoint,checkpoint)
        images=[]
        for image in args.image:
            target=inputs/image.name;shutil.copy2(image,target);images.append(target)
        run("resnet18",[gpu,"compile-resnet18","--checkpoint",checkpoint,"--image",*images,"--output",root/"resnet18-output","--run"])
        # Unsupported source must be rejected, with no deployment artifact or backend success.
        bad=json.loads((fixture/"invocation.json").read_text());bad["grid"]=[4]
        (fixture/"bad.json").write_text(json.dumps(bad))
        command=[str(gpu),"compile-kernel",str(fixture/"kernel.py"),"--function","residual_activation","--invocation",str(fixture/"bad.json"),"--output",str(root/"rejected-output")]
        p=subprocess.run(command,cwd=root,env=env,capture_output=True,text=True)
        (logs/"rejected.log").write_text(p.stdout+p.stderr)
        assert p.returncode!=0 and not (root/"rejected-output/model.cvimodel").exists()
        report.update(status="passed",negative_rejected=True,semantic_checks=198,
                      artifacts={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dist.iterdir() if p.is_file()})
    except Exception as error:
        report.update(status="failed",error=str(error));raise
    finally:save()
    print(root/"validation-report.json",flush=True)


if __name__=="__main__":main()
