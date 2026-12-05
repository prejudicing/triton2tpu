"""ResNet18 的池化与分类头；沿输出 lane 展开空间窗口，FC 保留 K 循环。"""
import triton
import triton.language as tl


@triton.jit
def maxpool(X, Z, C: tl.constexpr, HI: tl.constexpr, WI: tl.constexpr,
            HO: tl.constexpr, WO: tl.constexpr, BLOCK: tl.constexpr,
            BAD_PADDING: tl.constexpr = False, BAD_STRIDE: tl.constexpr = False):
    idx = tl.program_id(0)*BLOCK + tl.arange(0,BLOCK)
    valid = idx < C*HO*WO
    channel, oh, ow = idx//(HO*WO), (idx//WO)%HO, idx%WO
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    for kh in tl.static_range(3):
        for kw in tl.static_range(3):
            ih, iw = oh*2+kh-1, ow*2+kw-1
            if BAD_STRIDE:
                ih = oh+kh-1
            mask = valid & (ih>=0) & (ih<HI) & (iw>=0) & (iw<WI)
            other = float('-inf')
            if BAD_PADDING:
                other = 0.
            value = tl.load(X+channel*HI*WI+ih*WI+iw,mask,other=other)
            acc = tl.maximum(acc,value)
    tl.store(Z+idx,acc,valid)


@triton.jit
def global_avgpool(X, Z, C: tl.constexpr, HI: tl.constexpr, WI: tl.constexpr,
                   BLOCK: tl.constexpr, BAD_DIVISOR: tl.constexpr = False,
                   BAD_CHANNEL: tl.constexpr = False):
    idx = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid = idx<C
    channel = idx
    if BAD_CHANNEL:
        channel = idx%1
    acc = tl.full((BLOCK,),0,tl.float32)
    for h in tl.static_range(HI):
        for w in tl.static_range(WI):
            acc = acc+tl.load(X+channel*HI*WI+h*WI+w,valid,other=0)
    divisor = HI*WI
    if BAD_DIVISOR:
        divisor = HI*WI+1
    tl.store(Z+idx,acc/divisor,valid)


@triton.jit
def linear(X, W, B, Z, K: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr,
           BAD_TRANSPOSE: tl.constexpr = False, BAD_BIAS: tl.constexpr = False,
           STEP: tl.constexpr = 1):
    idx = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid = idx<N
    acc = tl.full((BLOCK,),0,tl.float32)
    for k in range(0,K,STEP):
        x = tl.load(X+k+tl.full((BLOCK,),0,tl.int32),valid,other=0)
        weight_index = idx*K+k
        if BAD_TRANSPOSE:
            weight_index = k*N+idx
        weight = tl.load(W+weight_index,valid,other=0)
        acc = acc+x*weight
    bias_index = idx
    if BAD_BIAS:
        bias_index = idx%1
    bias = tl.load(B+bias_index,valid,other=0)
    tl.store(Z+idx,acc+bias,valid)
