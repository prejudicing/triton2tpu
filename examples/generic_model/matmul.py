"""Static tiled FP32 matmul; tl.dot uses IEEE inputs and an FP32 accumulator."""
import triton
import triton.language as tl
import triton2tpu as t2t

@t2t.kernel(outputs='Z', block='BM')
@triton.jit
def tiled(A, B, Z, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    m = tl.program_id(0)*BM + tl.arange(0, BM)
    n = tl.program_id(1)*BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for base in range(triton.cdiv(K, BK)):
        kk = base*BK + k
        a = tl.load(A + m[:, None]*K + kk[None, :], (m[:, None]<M)&(kk[None, :]<K), other=0)
        b = tl.load(B + kk[:, None]*N + n[None, :], (kk[:, None]<K)&(n[None, :]<N), other=0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(Z + m[:, None]*N + n[None, :], acc, (m[:, None]<M)&(n[None, :]<N))

def matmul(a, b):
    m, k = a.shape
    _, n = b.shape
    z = t2t.empty((m, n))
    tiled[(triton.cdiv(m, 16), triton.cdiv(n, 16))](a, b, z, m, n, k, 16, 16, 16)
    return z

def frozen(a, weights):
    b = t2t.parameter(weights['b'], name='b')
    return matmul(a, b)

@t2t.kernel(outputs='Z', block='BM')
@triton.jit
def tiled_bias(A, B, Bias, Z, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, RELU: tl.constexpr):
    m = tl.program_id(0)*BM + tl.arange(0, BM)
    n = tl.program_id(1)*BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for base in range(triton.cdiv(K, BK)):
        kk = base*BK + k
        a = tl.load(A + m[:, None]*K + kk[None, :], (m[:, None]<M)&(kk[None, :]<K), other=0)
        b = tl.load(B + kk[:, None]*N + n[None, :], (kk[:, None]<K)&(n[None, :]<N), other=0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    bias = tl.load(Bias+n, n<N, other=0)
    acc = acc + bias[None, :]
    if RELU:
        acc = tl.maximum(acc, 0)
    tl.store(Z + m[:, None]*N + n[None, :], acc, (m[:, None]<M)&(n[None, :]<N))

def bias_relu(a, b, bias):
    m, k = a.shape
    n = b.shape[1]
    z = t2t.empty((m, n))
    tiled_bias[(triton.cdiv(m, 16), triton.cdiv(n, 16))](a, b, bias, z, m, n, k, 16, 16, 16, True)
    return z

def frozen_bias_relu(a, weights):
    b = t2t.parameter(weights['b'], name='b')
    bias = t2t.parameter(weights['bias'], name='bias', role='bias')
    return bias_relu(a, b, bias)

def matmul_tiled32(a, b):
    m, k = a.shape
    n = b.shape[1]
    z = t2t.empty((m, n))
    tiled[(triton.cdiv(m, 32), triton.cdiv(n, 16))](a, b, z, m, n, k, 32, 16, 32)
    return z
