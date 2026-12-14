import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import keras
import numpy as np
import tensorflow as tf

from keras import layers
from keras.models import load_model
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from keras.callbacks import ModelCheckpoint
from pathlib import Path

from comp7017.kernels import get_prior_kernels

tf.get_logger().setLevel("ERROR")

# Model container class
class ModelResults:
    def __init__(
            self,
            name: str,
            bmc_path: Path,
            history,
            train_time: float
        ):
        # TF model name
        self.name = name
        # TF model history
        self.history = history.history
        # TF model train time
        self.train_time = train_time
        # BMC path
        self.bmc_path = bmc_path

        # Intra-training validation-set results
        self.best_epoch = int(np.argmax(self.history["val_accuracy"])) + 1
        self.ckpt_val_acc = self.history["val_accuracy"][self.best_epoch - 1]
        self.ckpt_val_loss = self.history["val_loss"][self.best_epoch - 1]

        # Load best model
        self.ckpt_model = load_model(self.bmc_path)

        # Instantiate performance metrics dict
        self.performance_metrics = {}


    def calculate_metrics(self, ttv_splits, splits=("train", "val")):
        # Calculate performance metrics
        for split in splits:
            X = ttv_splits[f"X_{split}"]
            y = ttv_splits[f"y_{split}"]

            y_pred = np.argmax(
                self.ckpt_model.predict(X, batch_size=32, verbose=0),
                axis=1
            )

            self.performance_metrics[split] = {
                "precision": precision_score(y, y_pred, average="macro"),
                "recall": recall_score(y, y_pred, average="macro"),
                "f1": f1_score(y, y_pred, average="macro")
            }

    def __repr__(self):
        return f"{self.name}"

    __str__ = __repr__

# Normalizer
normalizer = layers.Normalization(axis=None)

# Model 0 -> Baseline ANN
# One 64-neuron hidden layer followed by an output layer
def _build_m0(X_train, normalizer=normalizer):

    normalizer.adapt(X_train)

    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(784,)),
        # Norm. layer
        normalizer,
        # Small dense layer
        layers.Dense(units=64, activation="relu"),
        # Output layer
        layers.Dense(units=10, activation="softmax")
    ], name="baseline_ann")

    return model

# CNN1 -> first CNN
# One convolutional layer
def _build_m1(X_train, normalizer=normalizer):
    normalizer = layers.Normalization(axis=None)
    normalizer.adapt(X_train)

    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(784,)),
        # Norm. layer
        normalizer,
        # Reshape layer
        layers.Reshape((28,28,1)),
        # Filter + pooling layer
        layers.Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        # Output layer
        layers.Flatten(),
        layers.Dense(units=10, activation="softmax")
    ], name="single_conv_cnn")

    return model

# CNN2 -> iterative refinement
# Additional convolutional layer
def _build_m2(X_train, normalizer=normalizer):

    normalizer = layers.Normalization(axis=None)
    normalizer.adapt(X_train)

    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(784,)),
        # Norm. layer
        normalizer,
        # Reshape layer
        layers.Reshape((28,28,1)),
        # Filter + pooling layer 1
        layers.Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        # Filter + pooling layer 2
        layers.Conv2D(filters=16, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D((2,2)),
        # Output layer
        layers.Flatten(),
        layers.Dense(units=10, activation="softmax")
    ], name="double_conv_cnn")

    return model

# CNN3 -> iterative refinement
# Addition of a small ANN after filter + pooling layers
def _build_m3(X_train, normalizer=normalizer):

    normalizer = layers.Normalization(axis=None)
    normalizer.adapt(X_train)

    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(784,)),
        # Norm. layer
        normalizer,
        # Reshape layer
        layers.Reshape((28,28,1)),
        # Filter + pooling layer 1
        layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Filter + pooling layer 2
        layers.Conv2D(filters=32, kernel_size=3, padding="same", activation="relu"),
        layers.MaxPooling2D(pool_size=(2,2)),
        # Small regular ANN
        layers.Flatten(),
        layers.Dense(units=128, activation="relu"),
        layers.Dropout(0.45),
        layers.Dense(units=64, activation="relu"),
        # Output layer
        layers.Dense(units=10, activation="softmax"),
    ], name="cnn_dense_head")

    return model

# CNN4 -> iterative refinement
# Fixed edge-filter tensor in first convolutional layer, as per Linse et al. (2024),
# https://arxiv.org/abs/2410.16897
def _build_m4(X_train, normalizer = normalizer):

    # region
    # Normalizer
    normalizer.adapt(X_train)

    # First-Conv2D layer initializer
    initializer = keras.initializers.Constant(
        get_prior_kernels(n_channels=1), # type: ignore
    )

    # region Model architecture
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(784,)),

        # Norm. layer
        normalizer,

        # Reshape layer
        layers.Reshape((28,28,1)),

        # Filter section 1
        layers.Conv2D(
            filters=18, kernel_size=3,
            kernel_initializer=initializer, trainable=False,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(pool_size=(2,2)),

        # Filter section 2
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

        # Output layer
        layers.Dense(units=10, activation="softmax"),
    ], name="fixed_edge_filter_cnn")
    # endregion

    return model

# CNN5 -> iterative refinement
# Dropped first pooling layer
def _build_m5(X_train, normalizer = normalizer):

    # region
    # Normalizer
    normalizer.adapt(X_train)

    # First-Conv2D layer initializer
    initializer = keras.initializers.Constant(
        get_prior_kernels(n_channels=1), # type: ignore
    )

    # region Model architecture
    model = keras.Sequential([
        # Input layer
        layers.Input(shape=(784,)),
        # Norm. layer
        normalizer,
        # Reshape layer
        layers.Reshape((28,28,1)),

        # Filter section 1
        layers.Conv2D(
            filters=18, kernel_size=3,
            kernel_initializer=initializer, trainable=False,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),

        # Filter section 2
        layers.Conv2D(
            filters=64, kernel_size=3,
            # kernel_initializer=initializer_2, trainable=True,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),

        # Filter section 3
        layers.Conv2D(
            filters=64, kernel_size=3,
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

        # Output layer
        layers.Dense(units=10, activation="softmax"),
    ], name="fixed_edge_filter_plus_cnn")
    # endregion

    return model

# Compile model
def compile_model(model, loss = "sparse_categorical_crossentropy", optimizer="adam", metrics=None):
    print("Compiling model...", end=" ", flush=True)
    if metrics is None:
        metrics = ["accuracy"]
    model.compile(loss=loss, optimizer=optimizer, metrics=metrics)
    print("Done.")

ALL_MODELS = False
CURR_MODEL = _build_m5

# Build models
def build_models(X_train):
    if ALL_MODELS:
        for i, builder in enumerate(
            (_build_m0, _build_m1, _build_m2, _build_m3, _build_m4),
            start=1
        ):
            yield i, builder(X_train)
    else:
        yield 5, CURR_MODEL(X_train)