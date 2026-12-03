"""固定 NCHW、OIHW、stride=1、padding=1 的小型残差块卷积。"""
import triton
import triton.language as tl


@triton.jit
def conv3x3(X, W, Z, C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
            BLOCK: tl.constexpr, BAD_WEIGHT: tl.constexpr = False):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = idx < C * H * WIDTH
    oc = idx // (H * WIDTH)
    oh = (idx // WIDTH) % H
    ow = idx % WIDTH
    acc = tl.full((BLOCK,), 0, tl.float32)
    for ic in tl.static_range(C):
        for kh in tl.static_range(3):
            for kw in tl.static_range(3):
                ih = oh + kh - 1
                iw = ow + kw - 1
                mask = valid & (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WIDTH)
                value = tl.load(X + ic * H * WIDTH + ih * WIDTH + iw, mask, other=0)
                weight_idx = ((oc * C + ic) * 3 + kh) * 3 + kw
                if BAD_WEIGHT:
                    weight_idx = ((oc * C + ic) * 3 + kw) * 3 + kh
                weight = tl.load(W + weight_idx, valid, other=0)
                acc = acc + value * weight
    tl.store(Z + idx, acc, valid)
