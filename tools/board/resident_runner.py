"""Board-side FP32 single-input/output benchmark using the official C API.

Only Python's standard library is needed on the board. Tensor metadata is read
through exported helpers rather than duplicating the CVI_TENSOR struct ABI.
"""

import argparse
import ctypes as c
import gzip
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--timing', required=True)
    parser.add_argument('--count', type=int, required=True)
    parser.add_argument('--warmup', type=int, default=3)
    parser.add_argument('--library', required=True)
    args = parser.parse_args()
    lib = c.CDLL(args.library)
    lib.CVI_NN_RegisterModel.argtypes = [c.c_char_p, c.POINTER(c.c_void_p)]
    lib.CVI_NN_GetInputOutputTensors.argtypes = [c.c_void_p, c.POINTER(c.c_void_p),
        c.POINTER(c.c_int32), c.POINTER(c.c_void_p), c.POINTER(c.c_int32)]
    lib.CVI_NN_Forward.argtypes = [c.c_void_p, c.c_void_p, c.c_int32, c.c_void_p, c.c_int32]
    lib.CVI_NN_CleanupModel.argtypes = [c.c_void_p]
    for name, result in [('CVI_NN_TensorPtr', c.c_void_p), ('CVI_NN_TensorSize', c.c_size_t),
                         ('CVI_NN_TensorCount', c.c_size_t)]:
        function = getattr(lib, name)
        function.argtypes, function.restype = [c.c_void_p], result

    def check(rc):
        if rc:
            raise RuntimeError(f'CVI runtime returned {rc}')

    model, inputs, outputs = c.c_void_p(), c.c_void_p(), c.c_void_p()
    ni, no = c.c_int32(), c.c_int32()
    start = time.perf_counter()
    check(lib.CVI_NN_RegisterModel(args.model.encode(), c.byref(model)))
    try:
        check(lib.CVI_NN_GetInputOutputTensors(model, c.byref(inputs), c.byref(ni),
                                             c.byref(outputs), c.byref(no)))
        # This tool's binary protocol is explicitly one FP32 input/output.
        assert (ni.value, no.value) == (1, 1)
        input_size, output_size = lib.CVI_NN_TensorSize(inputs), lib.CVI_NN_TensorSize(outputs)
        assert input_size == 4*lib.CVI_NN_TensorCount(inputs)
        assert output_size == 4*lib.CVI_NN_TensorCount(outputs)
        source, destination = lib.CVI_NN_TensorPtr(inputs), lib.CVI_NN_TensorPtr(outputs)
        load_seconds = time.perf_counter()-start
        reader = gzip.open if args.input.endswith('.gz') else open
        with reader(args.input, 'rb') as stream:
            first = stream.read(input_size)
        assert len(first) == input_size
        c.memmove(source, first, input_size)
        for _ in range(args.warmup):
            check(lib.CVI_NN_Forward(model, inputs, ni, outputs, no))
        forwards, requests = [], []
        with reader(args.input, 'rb') as stream, open(args.output, 'wb') as sink:
            for index in range(args.count):
                data = stream.read(input_size)
                assert len(data) == input_size
                request_start = time.perf_counter()
                c.memmove(source, data, input_size)
                forward_start = time.perf_counter()
                check(lib.CVI_NN_Forward(model, inputs, ni, outputs, no))
                forwards.append(time.perf_counter()-forward_start)
                result = c.string_at(destination, output_size)
                requests.append(time.perf_counter()-request_start)
                sink.write(result)
                print(f'{index+1}/{args.count} forward={forwards[-1]*1000:.3f}ms', flush=True)
        Path(args.timing).write_text(json.dumps(dict(
            load_seconds=load_seconds, warmup=args.warmup, count=args.count,
            input_bytes=input_size, output_bytes=output_size,
            forward_seconds=forwards, request_seconds=requests), indent=2)+'\n')
    finally:
        check(lib.CVI_NN_CleanupModel(model))


if __name__ == '__main__':
    main()
