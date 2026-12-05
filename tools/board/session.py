"""Upload and run cvimodel files through SSH and the official board runner."""

import json
from pathlib import Path
import shlex
import shutil
import subprocess
import time
import uuid

import numpy as np


def _execute(command, log):
    start = time.monotonic()
    with log.open("w") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}); see {log}")
    return time.monotonic() - start


class BoardSession:
    def __init__(self, host, *, user="root", sdk="/mnt/tpu/tpu-sdk-sg200x",
                 remote_root="/mnt/tpu/board-sessions", output="output/board-sessions"):
        self.destination = f"{user}@{host}"
        self.sdk = sdk
        self.remote_root = remote_root.rstrip("/")
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        # Authentication and host checking follow ~/.ssh/config. No password prompt.
        self.options = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=8"]

    def _ssh(self, command, log):
        return _execute(["ssh", *self.options, self.destination, command], log)

    def _upload(self, source, destination, log):
        return _execute(["scp", "-O", *self.options, str(source),
                  f"{self.destination}:{shlex.quote(destination)}"], log)

    def _download(self, source, destination, log):
        return _execute(["scp", "-O", *self.options,
                  f"{self.destination}:{shlex.quote(source)}", str(destination)], log)

    def load(self, path):
        """Upload a new deployment package; each run starts the official runner."""
        source = Path(path).resolve()
        identity = uuid.uuid4().hex
        directory = self.output / identity
        directory.mkdir()
        remote = f"{self.remote_root}/{identity}"
        self._ssh(f"mkdir -p {shlex.quote(remote)}", directory / "mkdir.log")
        self._upload(source, f"{remote}/model.cvimodel", directory / "upload-model.log")
        (directory / "model.json").write_text(json.dumps({
            "source": str(source), "host": self.destination, "sdk": self.sdk,
            "remote": remote,
        }, indent=2) + "\n")
        return BoardModel(self, remote, directory)

    def measure_ssh_latency(self, count=10):
        """Measure full SSH connection + empty command, not network-only RTT."""
        directory = self.output / ("ssh-probe-" + uuid.uuid4().hex)
        directory.mkdir()
        values = [self._ssh("true", directory / f"{i}.log") for i in range(count)]
        (directory / "seconds.json").write_text(json.dumps(values) + "\n")
        return values


class BoardModel:
    def __init__(self, board, remote, directory):
        self.board = board
        self.remote = remote
        self.directory = directory
        self.closed = False
        self.last_run = None

    def run(self, inputs, *, profile=False):
        """Accept {deployment_input_name: ndarray} or an NPZ path; return arrays."""
        if self.closed:
            raise RuntimeError("Model is closed; call board.load() to upload a model again")
        name = "run-" + uuid.uuid4().hex
        local = self.directory / name
        local.mkdir()
        self.last_run = local
        remote = f"{self.remote}/{name}"
        if isinstance(inputs, (str, Path)):
            shutil.copy2(inputs, local / "inputs.npz")
        else:
            np.savez(local / "inputs.npz", **inputs)

        start = time.monotonic()
        timings = {}
        report = {"status": "running", "remote": remote, "timings": timings}
        try:
            timings["mkdir_seconds"] = self.board._ssh(f"mkdir -p {shlex.quote(remote)}", local / "mkdir.log")
            timings["upload_seconds"] = self.board._upload(local / "inputs.npz", f"{remote}/inputs.npz",
                               local / "upload-input.log")
            runner = (
                f"./bin/model_runner --model {shlex.quote(self.remote + '/model.cvimodel')} "
                f"--input {shlex.quote(remote + '/inputs.npz')} "
                f"--output {shlex.quote(remote + '/outputs.npz')}"
            )
            if profile:
                # Execute the timer on the board, independent of SSH/network time.
                timer = (
                    "import json,subprocess,sys,time; "
                    "start=time.monotonic(); p=subprocess.run(sys.argv[2:]); "
                    "elapsed=time.monotonic()-start; "
                    "open(sys.argv[1],'w').write(json.dumps(dict(runner_wall_seconds=elapsed,"
                    "exit_code=p.returncode))); sys.exit(p.returncode)"
                )
                runner = (f"python3 -c {shlex.quote(timer)} "
                          f"{shlex.quote(remote + '/timing.json')} {runner}")
            command = f"cd {shlex.quote(self.board.sdk)} && . ./envs_tpu_sdk.sh && {runner}"
            timings["ssh_runner_seconds"] = self.board._ssh(command, local / "runner.log")
            timings["download_seconds"] = self.board._download(f"{remote}/outputs.npz", local / "outputs.npz",
                                 local / "download-output.log")
            if profile:
                timings["download_profile_seconds"] = self.board._download(
                    f"{remote}/timing.json", local / "timing.json", local / "download-profile.log")
                report["board"] = json.loads((local / "timing.json").read_text())
            with np.load(local / "outputs.npz") as arrays:
                outputs = {key: arrays[key] for key in arrays.files}
            report["status"] = "passed"
            return outputs
        except Exception as error:
            report.update(status="failed", error=str(error))
            raise
        finally:
            report["wall_seconds"] = time.monotonic() - start
            (local / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def close(self):
        """Remove this handle's remote files; retain local results and logs."""
        if not self.closed:
            self.board._ssh(f"rm -rf {shlex.quote(self.remote)}", self.directory / "close.log")
            self.closed = True

    def run_batch(self, inputs, *, warmup=3):
        """Benchmark resident single-input/output FP32 models; rows are samples."""
        if self.closed:
            raise RuntimeError("Model is closed")
        name = "resident-" + uuid.uuid4().hex
        local = self.directory / name
        local.mkdir()
        self.last_run = local
        remote = f"{self.remote}/{name}"
        np.asarray(inputs, dtype=np.float32).tofile(local / "inputs.bin")
        self.board._ssh(f"mkdir -p {shlex.quote(remote)}", local / "mkdir.log")
        self.board._upload(local / "inputs.bin", remote + "/inputs.bin", local / "upload-input.log")
        self.board._upload(Path(__file__).with_name("resident_runner.py"),
                           remote + "/runner.py", local / "upload-runner.log")
        args = ["python3", remote + "/runner.py", "--model", self.remote + "/model.cvimodel",
                "--input", remote + "/inputs.bin", "--output", remote + "/outputs.bin",
                "--timing", remote + "/timing.json", "--count", str(len(inputs)),
                "--warmup", str(warmup), "--library", self.board.sdk + "/lib/libcviruntime.so"]
        command = (f"cd {shlex.quote(self.board.sdk)} && . ./envs_tpu_sdk.sh && "
                   + shlex.join(args))
        self.board._ssh(command, local / "runner.log")
        for file in ("outputs.bin", "timing.json"):
            self.board._download(remote + "/" + file, local / file, local / (file + ".download.log"))
        timing = json.loads((local / "timing.json").read_text())
        outputs = np.fromfile(local / "outputs.bin", dtype=np.float32).reshape(len(inputs), -1)
        return outputs, timing

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # Preserve remote files for diagnosis when execution or comparison failed.
        if exc_type is None:
            self.close()
