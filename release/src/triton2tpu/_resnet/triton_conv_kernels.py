"""ResNet18 卷积基础子集；小形状先用静态展开核对语义。"""
import triton
import triton.language as tl


@triton.jit
def conv2d(X, W, B, Z, CI: tl.constexpr, CO: tl.constexpr,
           HI: tl.constexpr, WI: tl.constexpr, HO: tl.constexpr, WO: tl.constexpr,
           KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
           PH: tl.constexpr, PW: tl.constexpr, BLOCK: tl.constexpr,
           BAD_BIAS: tl.constexpr = False, BAD_STRIDE: tl.constexpr = False):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < CO * HO * WO
    oc = idx // (HO * WO)
    oh, ow = (idx // WO) % HO, idx % WO
    acc = tl.full((BLOCK,), 0, tl.float32)
    for ic in tl.static_range(CI):
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                ih, iw = oh * SH + kh - PH, ow * SW + kw - PW
                if BAD_STRIDE:
                    ih = oh + kh - PH
                mask = valid & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI)
                x = tl.load(X + ic * HI * WI + ih * WI + iw, mask, other=0)
                w = tl.load(W + ((oc * CI + ic) * KH + kh) * KW + kw, valid, other=0)
                acc = acc + x * w
    bias_index = oc
    if BAD_BIAS:
        bias_index = oc % 1
    bias = tl.load(B + bias_index, valid, other=0)
    tl.store(Z + idx, acc + bias, valid)


@triton.jit
def conv2d_loop(X, W, B, Z, CI: tl.constexpr, CO: tl.constexpr,
           HI: tl.constexpr, WI: tl.constexpr, HO: tl.constexpr, WO: tl.constexpr,
           KH: tl.constexpr, KW: tl.constexpr, SH: tl.constexpr, SW: tl.constexpr,
           PH: tl.constexpr, PW: tl.constexpr, BLOCK: tl.constexpr,
           BAD_BIAS: tl.constexpr = False, BAD_STRIDE: tl.constexpr = False,
           CI_STEP: tl.constexpr = 1, RESET_ACC: tl.constexpr = False,
           BAD_CHANNEL: tl.constexpr = False):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < CO * HO * WO
    oc = idx // (HO * WO)
    oh, ow = (idx // WO) % HO, idx % WO
    acc = tl.full((BLOCK,), 0, tl.float32)
    for ic in range(0, CI, CI_STEP):
        if RESET_ACC:
            acc = tl.full((BLOCK,), 0, tl.float32)
        channel = ic
        if BAD_CHANNEL:
            channel = 0
        for kh in tl.static_range(KH):
            for kw in tl.static_range(KW):
                ih, iw = oh * SH + kh - PH, ow * SW + kw - PW
                if BAD_STRIDE:
                    ih = oh + kh - PH
                mask = valid & (ih >= 0) & (ih < HI) & (iw >= 0) & (iw < WI)
                x = tl.load(X + channel * HI * WI + ih * WI + iw, mask, other=0)
                w = tl.load(W + ((oc * CI + channel) * KH + kh) * KW + kw, valid, other=0)
                acc = acc + x * w
    bias_index = oc
    if BAD_BIAS:
        bias_index = oc % 1
    bias = tl.load(B + bias_index, valid, other=0)
    tl.store(Z + idx, acc + bias, valid)
