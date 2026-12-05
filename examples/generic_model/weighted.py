"""A small weighted classifier using the same generic frontend, not a ResNet exporter."""
import triton
import triton2tpu as t2t
from triton2tpu._resnet.triton_conv_kernels import conv2d_loop
from triton2tpu._resnet.triton_head_kernels import maxpool, global_avgpool, linear

# Register existing real kernels, with destination names but no Top op labels.
conv = t2t.kernel(conv2d_loop, outputs='Z')
pool = t2t.kernel(maxpool, outputs='Z')
average = t2t.kernel(global_avgpool, outputs='Z')
fc = t2t.kernel(linear, outputs='Z')


def model(x, weights):
    _, ci, hi, wi = x.shape
    w = t2t.parameter(weights['conv_W'], name='conv_W')
    b = t2t.parameter(weights['conv_B'], name='conv_B', role='bias')
    co, _, kh, kw = w.shape
    h = t2t.empty((1, co, hi, wi))
    conv[(triton.cdiv(h.numel(), 64),)](
        x, w, b, h, CI=ci, CO=co, HI=hi, WI=wi, HO=hi, WO=wi,
        KH=kh, KW=kw, SH=1, SW=1, PH=kh//2, PW=kw//2, BLOCK=64)
    ho, wo = (hi+1)//2, (wi+1)//2
    pooled = t2t.empty((1, co, ho, wo))
    pool[(triton.cdiv(pooled.numel(), 64),)](
        h, pooled, C=co, HI=hi, WI=wi, HO=ho, WO=wo, BLOCK=64)
    averaged = t2t.empty((1, co, 1, 1))
    average[(triton.cdiv(co, 64),)](pooled, averaged, C=co, HI=ho, WI=wo, BLOCK=64)
    features = t2t.flatten(averaged)
    fw = t2t.parameter(weights['fc_W'], name='fc_W')
    fb = t2t.parameter(weights['fc_B'], name='fc_B', role='bias')
    result = t2t.empty((1, fw.shape[0]))
    fc[(triton.cdiv(fw.shape[0], 64),)](features, fw, fb, result,
                                    K=features.shape[1], N=fw.shape[0], BLOCK=64)
    return {'logits': result, 'features': features}
