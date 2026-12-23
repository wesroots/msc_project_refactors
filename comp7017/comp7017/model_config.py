from dataclasses import dataclass, field
from collections.abc import Callable
from pathlib import Path
from keras import layers

import keras
import tensorflow as tf

from comp7017.kernels import get_prior_kernels

tf.get_logger().setLevel("ERROR")

# Model config. dataclass
@dataclass
class ModelConfig:
    """
    Class for storing each model configuration.
    """
    name: str
    build: Callable
    batch_size: int = 32
    verbose: bool = True
    learning_rate: float = 0.001
    epochs: int = 15
    loss: str = "sparse_categorical_crossentropy"
    optimizer: str = "adam"
    metrics: list[str] = field(default_factory=lambda: ["accuracy"])

@dataclass
class TrainingResults:
    """
    Class for storing model training data.
    """
    name: str
    history: dict[str, list[float]]
    train_time: float
    bmc_path: Path

@dataclass
class ModelResults:
    """
    Class for storing model evaluation data.
    """
    name: str
    train_time: float
    history: dict[str, list[float]]
    bmc_path: Path
    best_epoch: int
    val_accuracy: float
    val_loss: float
    val_precision: float
    val_recall: float
    val_f1: float
    train_accuracy: float
    train_loss: float


# Define normalizer
normalizer = layers.Normalization(axis=None)

# region Model architectures
# Model 0 architecture -> Baseline ANN
# One 64-neuron hidden layer followed by an output layer
def _build_m0(X_train, normalizer=normalizer):
    # Normalizer
    normalizer.adapt(X_train)
    # Architecture
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        normalizer,
        # Small dense
        layers.Dense(units=64, activation="relu"),
        # Output
        layers.Dense(units=10, activation="softmax")
    ], name="baseline_ann")

    return model

# CNN1 architecture -> First CNN
# One convolutional layer
def _build_m1(X_train, normalizer=normalizer):
    # Normalizer
    normalizer = layers.Normalization(axis=None)
    normalizer.adapt(X_train)
    # Architecture
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        normalizer,
        layers.Reshape((28,28,1)),
        # Conv2D + pooling
        layers.Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        # Output
        layers.Flatten(),
        layers.Dense(units=10, activation="softmax")
    ], name="single_conv_cnn")

    return model

# CNN2 architecture -> refinement
# Additional convolutional layer
def _build_m2(X_train, normalizer=normalizer):
    # Normalizer
    normalizer = layers.Normalization(axis=None)
    normalizer.adapt(X_train)
    # Architecture
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        normalizer,
        layers.Reshape((28,28,1)),
        # Conv2D + pooling 1
        layers.Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        # Conv2D + pooling 2
        layers.Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        # Output
        layers.Flatten(),
        layers.Dense(units=10, activation="softmax")
    ], name="double_conv_cnn")

    return model

# CNN3 architecture -> refinement
# Addition of a small ANN after filter + pooling layers
def _build_m3(X_train, normalizer=normalizer):
    # Normalizer
    normalizer = layers.Normalization(axis=None)
    normalizer.adapt(X_train)
    # Architecture
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        normalizer,
        layers.Reshape((28,28,1)),
        # Conv2D + pooling 1
        layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Conv2D + pooling 2
        layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Small regular ANN
        layers.Flatten(),
        layers.Dense(units=128, activation="relu"),
        layers.Dropout(0.45),
        layers.Dense(units=64, activation="relu"),
        # Output
        layers.Dense(units=10, activation="softmax"),
    ], name="cnn_dense_head")

    return model

# CNN4 architecture -> iterative refinement
# Fixed edge-filter tensor in first convolutional layer, as per Linse et al. (2024),
# https://arxiv.org/abs/2410.16897
def _build_m4(X_train, normalizer = normalizer):
    # Normalizer
    normalizer.adapt(X_train)
    # Biased weights initializer
    initializer = keras.initializers.Constant(
        get_prior_kernels(n_channels=1), # type: ignore
    )

    # Architecture
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        normalizer,
        layers.Reshape((28,28,1)),
        # Conv2D + pooling 1
        layers.Conv2D(
            filters=18, kernel_size=3,
            kernel_initializer=initializer, trainable=False,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Conv2D + pooling 2
        layers.Conv2D(
            filters=32, kernel_size=3,
            # kernel_initializer=initializer_2, trainable=True,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Small regular ANN
        layers.Flatten(),
        layers.Dense(units=128, activation="relu"),
        layers.Dropout(0.45),
        layers.Dense(units=64, activation="relu"),
        # Output
        layers.Dense(units=10, activation="softmax"),
    ], name="fixed_edge_filter_cnn")

    return model

# CNN5 architecture -> iterative refinement
# Dropped first pooling layer
def _build_m5(X_train, normalizer = normalizer):
    # Normalizer
    normalizer.adapt(X_train)
    # Biased weights initializer
    initializer = keras.initializers.Constant(
        get_prior_kernels(n_channels=1), # type: ignore
    )
    # Architecture
    model = keras.Sequential([
        layers.Input(shape=(784,)),
        normalizer,
        layers.Reshape((28,28,1)),
        # Conv2D
        layers.Conv2D(
            filters=18, kernel_size=3,
            kernel_initializer=initializer, trainable=False,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        # Conv2D 2 + pooling
        layers.Conv2D(
            filters=32, kernel_size=3,
            # kernel_initializer=initializer_2, trainable=True,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Conv2D 3
        layers.Conv2D(
            filters=32, kernel_size=3,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        # Small regular ANN
        layers.Flatten(),
        layers.Dense(units=128, activation="relu"),
        layers.Dropout(0.45),
        layers.Dense(units=64, activation="relu"),
        # Output
        layers.Dense(units=10, activation="softmax"),
    ], name="fixed_edge_filter_cnn_plus")

    return model
# endregion

MODEL_CONFIGS = {
    "m0": ModelConfig(name="baseline_ann", build=_build_m0),
    "m1": ModelConfig(name="single_conv_cnn", build=_build_m1),
    "m2": ModelConfig(name="double_conv_cnn", build=_build_m2),
    "m3": ModelConfig(name="cnn_dense_head", build=_build_m3),
    "m4": ModelConfig(name="fixed_edge_filter_cnn", build=_build_m4),
    "m5": ModelConfig(name="fixed_edge_filter_cnn_plus", build=_build_m5, epochs=30, learning_rate=0.00075)
}