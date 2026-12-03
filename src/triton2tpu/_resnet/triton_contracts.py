"""本示例的启动/布局契约；只记录调用信息，计算语义交由 C++ Pass 验证。"""
from math import prod


def write_json(path, value):
    import json
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def arguments(names, roles, shapes):
    return [dict(name=n, role=r, shape=s, signature="*fp32")
            for n, r, s in zip(names, roles, shapes)]


def conv_contract(ci, co, hi, wi, k, stride, pad, block=64):
    ho, wo = (hi + 2*pad - k)//stride + 1, (wi + 2*pad - k)//stride + 1
    shapes = [[1, ci, hi, wi], [co, ci, k, k], [co], [1, co, ho, wo]]
    return dict(input_shape=shapes[0], weight_shape=shapes[1], output_shape=shapes[3],
                bias=True, layout="NCHW", weight_layout="OIHW", group=1,
                strides=[stride]*2, pads=[pad]*4, dilations=[1, 1],
                grid=[(co*ho*wo + block-1)//block], block=block, aliasing="disjoint",
                arguments=arguments(["X", "W", "B", "Z"],
                                    ["input", "constant_weight", "constant_bias", "output"], shapes),
                specialization=dict(CI=ci, CO=co, HI=hi, WI=wi, HO=ho, WO=wo,
                                    KH=k, KW=k, SH=stride, SW=stride, PH=pad, PW=pad,
                                    BLOCK=block, BAD_BIAS=False, BAD_STRIDE=False))


def pool_contract(kind, shape, block=64):
    _, c, h, w = shape
    k, s, p = ([3, 3], [2, 2], [1]*4) if kind == "max" else ([h, w], [1, 1], [0]*4)
    out = [1, c, (h+p[0]+p[2]-k[0])//s[0]+1, (w+p[1]+p[3]-k[1])//s[1]+1]
    spec = dict(C=c, HI=h, WI=w, BLOCK=block)
    if kind == "max":
        spec.update(HO=out[2], WO=out[3], BAD_PADDING=False, BAD_STRIDE=False)
    else:
        spec.update(BAD_DIVISOR=False, BAD_CHANNEL=False)
    return dict(input_shape=shape, output_shape=out, kernel_shape=k, strides=s, pads=p,
                layout="NCHW", aliasing="disjoint", block=block,
                grid=[(prod(out)+block-1)//block], specialization=spec,
                arguments=arguments(["X", "Z"], ["input", "output"], [shape, out]))


def linear_contract(k, n, block=64):
    shapes = [[1, k], [n, k], [n], [1, n]]
    return dict(input_shape=shapes[0], weight_shape=shapes[1], output_shape=shapes[3],
                layout="contiguous", weight_layout="OI", aliasing="disjoint", block=block,
                grid=[(n+block-1)//block],
                arguments=arguments(["X", "W", "B", "Z"],
                                    ["input", "constant_weight", "constant_bias", "output"], shapes),
                specialization=dict(K=k, N=n, BLOCK=block, BAD_TRANSPOSE=False,
                                    BAD_BIAS=False, STEP=1))


def pointwise_contract(shape, kind, block=64):
    n = prod(shape)
    return dict(n=n, block=block, grid=[(n+block-1)//block], dtype="float32",
                aliasing="disjoint", layout="contiguous", logical_shape=shape,
                arguments=arguments(["X", "Y", "Z"], ["input", "input", "output"], [shape]*3),
                specialization=dict(N=n, BLOCK=block, OP=0 if kind == "add" else 3))
