import numpy as np


class commen(object):
    points_per_poly = 128
    down_ratio = 4


class data(object):
    mean = np.array([0.40789654, 0.44719302, 0.47026115], dtype=np.float32).reshape(1, 1, 3)
    std = np.array([0.28863828, 0.27408164, 0.27809835], dtype=np.float32).reshape(1, 1, 3)
    data_rng = np.random.RandomState(123)
    eig_val = np.array([0.2141788, 0.01817699, 0.00341571], dtype=np.float32)
    eig_vec = np.array(
        [
            [-0.58752847, -0.69563484, 0.41340352],
            [-0.5832747, 0.00994535, -0.81221408],
            [-0.56089297, 0.71832671, 0.41158938],
        ],
        dtype=np.float32,
    )
    down_ratio = commen.down_ratio
    # Both dimensions must be divisible by 32 for backbone feature alignment.
    scale = np.array([480, 288])
    input_w, input_h = (480, 288)
    test_scale = None
    scale_range = [0.6, 1.4]
    points_per_poly = commen.points_per_poly


class model(object):
    head_conv = 256
    use_dcn = True
    points_per_poly = commen.points_per_poly
    down_ratio = commen.down_ratio
    init_stride = 10.0
    coarse_stride = 4.0
    evolve_stride = 1.0
    heads = {'ct_hm': 20, 'wh': commen.points_per_poly * 2}


class train(object):
    weight_dict = {'init': 0.5, 'coarse': 0.5, 'final': 1.0}


class test(object):
    test_stage = 'final'
    test_rescale = None
    ct_score = 0.1
    with_nms = True
