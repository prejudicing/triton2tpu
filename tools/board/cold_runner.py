"""Board-side repeated official-runner processes; standard library only.

Compressed FP32 input is read before the measured child process. NPZ preparation,
decompression, SSH and result parsing are outside runner_wall_seconds.
"""
import argparse
import ast
import gzip
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time
import zipfile


def npy_header(shape):
    header = repr(dict(descr='<f4', fortran_order=False, shape=tuple(shape))).encode()
    header += b' ' * ((64 - (10 + len(header) + 1) % 64) % 64) + b'\n'
    return b'\x93NUMPY\x01\x00' + struct.pack('<H', len(header)) + header


def output_bytes(path):
    with zipfile.ZipFile(path) as archive:
        entries = archive.namelist()
        assert len(entries) == 1 and entries[0].endswith('.npy')
        with archive.open(entries[0]) as stream:
            assert stream.read(6) == b'\x93NUMPY'
            version = stream.read(2)
            size = struct.unpack('<H' if version == b'\x01\x00' else '<I',
                                 stream.read(2 if version == b'\x01\x00' else 4))[0]
            metadata = ast.literal_eval(stream.read(size).decode())
            assert metadata['descr'] == '<f4' and not metadata['fortran_order']
            data = stream.read()
            assert metadata['shape'] == (1, 1000, 1, 1) and len(data) == 4000
    return data, entries[0][:-4]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runner', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--timing', required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--shape', type=int, nargs=4, required=True)
    args = parser.parse_args()
    folder = Path(args.output).parent
    input_npz, output_npz = folder / 'cold-input.npz', folder / 'cold-output.npz'
    size = 4
    for dim in args.shape:
        size *= dim
    header = npy_header(args.shape)
    times, digest = [], hashlib.sha256()
    timing = dict(status='running', count=args.count, completed=0,
                  process_seconds=times, input_bytes=size,
                  timing_scope='fresh official runner process spawn through exit; no warmup; caches retained')
    with gzip.open(args.input, 'rb') as source, open(args.output, 'wb') as sink:
        for index in range(args.count):
            data = source.read(size)
            assert len(data) == size
            digest.update(data)
            with zipfile.ZipFile(input_npz, 'w', compression=zipfile.ZIP_STORED) as archive:
                # Boards without an RTC may report 1970; ZIP starts at 1980.
                entry = zipfile.ZipInfo('X.npy', date_time=(1980, 1, 1, 0, 0, 0))
                archive.writestr(entry, header + data)
            command = [args.runner, '--model', args.model, '--input', str(input_npz),
                       '--output', str(output_npz)]
            with (folder / 'cold-processes.log').open('ab') as log:
                log.write(f'\nSAMPLE {index}\n'.encode())
                log.flush()
                start = time.perf_counter()
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
                elapsed = time.perf_counter() - start
            times.append(elapsed)
            result.check_returncode()
            data, name = output_bytes(output_npz)
            sink.write(data)
            sink.flush()
            timing.update(completed=index + 1, output_name=name)
            Path(args.timing).write_text(json.dumps(timing) + '\n')
            if (index + 1) % 25 == 0 or index + 1 == args.count:
                print(f'cold {index+1}/{args.count}: {elapsed*1000:.3f}ms', flush=True)
        assert not source.read(1)
    timing.update(status='completed', input_sha256=digest.hexdigest())
    Path(args.timing).write_text(json.dumps(timing, indent=2) + '\n')


if __name__ == '__main__':
    main()
