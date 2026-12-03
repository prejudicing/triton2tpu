"""真实 FP32 权重的比较规则；目标 BF16 精度需要另行验收。"""
import numpy as np

FOLD_RULE = {'atol':1e-4,'rtol':1e-4}
TRITON_RULE = {'atol':5e-4,'rtol':5e-4}


def compare(actual,reference,rule):
    difference = actual.astype(np.float64)-reference.astype(np.float64)
    metrics = {'max_abs_error':float(np.max(np.abs(difference))),
               'relative_l2_error':float(np.linalg.norm(difference.ravel()) /
                                         max(np.linalg.norm(reference.astype(np.float64).ravel()),1e-30)),
               'rule':rule}
    np.testing.assert_allclose(actual,reference,**rule)
    return {**metrics,'passed':True}
