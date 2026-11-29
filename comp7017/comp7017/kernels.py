import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
from keras import initializers
from typing import Callable

# Predefined edge and line filters adopted from Linse et al. (2024),
# Figure 2, p. 5,
# https://arxiv.org/abs/2410.16897
EDGE_BIAS_KERNELS = (
    # 1
    ((-0.17,  0.00,  0.17),
     (-0.17,  0.00,  0.17),
     (-0.17,  0.00,  0.17)),

    # 2
    ((-0.29, -0.11,  0.00),
     (-0.11,  0.00,  0.11),
     ( 0.00,  0.11,  0.29)),

    # 3
    ((-0.17, -0.17, -0.17),
     ( 0.00,  0.00,  0.00),
     ( 0.17,  0.17,  0.17)),

    # 4
    (( 0.00, -0.11, -0.29),
     ( 0.11,  0.00, -0.11),
     ( 0.29,  0.11,  0.00)),

    # 5
    (( 0.08, -0.17,  0.08),
     ( 0.08, -0.17,  0.08),
     ( 0.08, -0.17,  0.08)),

    # 6
    (( 0.17, -0.05, -0.14),
     (-0.05,  0.17, -0.05),
     (-0.14, -0.05,  0.17)),

    # 7
    (( 0.08,  0.08,  0.08),
     (-0.17, -0.17, -0.17),
     ( 0.08,  0.08,  0.08)),

    # 8
    ((-0.14, -0.05,  0.17),
     (-0.05,  0.17, -0.05),
     ( 0.17, -0.05, -0.14)),

    # 9
    ((-0.06, -0.06, -0.06),
     (-0.06,  0.50, -0.06),
     (-0.06, -0.06, -0.06))
)

def get_prior_kernels(
        n_channels: int,
        arrays : list | tuple = EDGE_BIAS_KERNELS
    ) -> np.ndarray:
    """
    Returns
    -------
    NDArray[np.float32]
        Convolutional kernels of shape
        (height, width, input_channels, num_filters)
    """
    prior_kernels_positive = np.stack(
        arrays,
        axis=-1
    )[:,:,np.newaxis,:].astype(np.float32)

    prior_kernels = np.concatenate(
        [prior_kernels_positive, - prior_kernels_positive],
        axis=-1
    )

    return np.repeat(
        prior_kernels, n_channels, axis=2
    )

def generate_random_kernels(
        shape: tuple,
        random_initializer: Callable[..., initializers.Initializer] = initializers.GlorotUniform,
        initializer_seed: int = 42
    ) -> np.ndarray:
    """
    Returns
    -------
    NDArray[np.float32]
        Convolutional kernels of shape
        (height, width, input_channels, num_filters)
    """
    return np.asarray(
        random_initializer(seed=initializer_seed)(shape=shape),
        dtype=np.float32
    )

# def construct_initializer(
#         random_shape: tuple,
#         random_initializer: type[initializers.Initializer] = initializers.GlorotUniform,
#         initializer_seed: int = 42
#     ) -> np.ndarray:
#     """
#     Returns
#     -------
#     NDArray[np.float32]
#         Convolutional kernels of shape
#         (height, width, input_channels, num_filters)
#     """

#     prior_kernels = generate_prior_kernels(n_channels=random_shape[2])
#     random_kernels = _generate_random_kernels(shape=random_shape, random_initializer=random_initializer, initializer_seed=initializer_seed)

#     return np.concatenate(
#         [prior_kernels, random_kernels],
#         axis=-1
#     )