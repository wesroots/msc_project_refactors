import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import keras
import numpy as np
import tensorflow as tf

from keras import layers
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score
from keras.callbacks import ModelCheckpoint
from pathlib import Path

from comp7017.kernels import get_prior_kernels, generate_random_kernels

tf.get_logger().setLevel("ERROR")

# Model container class
class ModelResults:
    def __init__(self, tf_model, history, train_time):
        # TF model object (BMC; best accuracy)
        self.tf_model = tf_model
        # TF model name
        self.name = tf_model.name
        # TF model history
        self.history = history.history
        # TF model train time
        self.train_time = train_time

        # Intra-training validation-set results
        self.best_epoch = int(np.argmax(self.history["val_accuracy"])) + 1
        self.ckpt_val_acc = self.history["val_accuracy"][self.best_epoch - 1]
        self.ckpt_val_loss = self.history["val_loss"][self.best_epoch - 1]

    # def test_evaluate(self, X_test, y_test) -> None:
    #     """
    #     Evalaute on test set
    #     """
    #     # Test-set softmax class probabilities for each image in test set
    #     test_probs = self.tf_model.predict(X_test, batch_size=32)
    #     # Highest probability class for each image in test set
    #     self.y_pred = np.argmax(test_probs, axis=1)

    #     # Test loss
    #     self.test_loss, self.test_acc = self.tf_model.evaluate(X_test, y_test, verbose=0)

    #     # P/R/F1
    #     self.precision = precision_score(y_test, self.y_pred, average="macro")
    #     self.recall = recall_score(y_test, self.y_pred, average="macro")
    #     self.f1 = f1_score(y_test, self.y_pred, average="macro")

    def export_results(self, path: Path):
        pass

    def __repr__(self):
        return f"{self.tf_model.name}"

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

# Model 1 -> first CNN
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
    print("Constructing normalizer...", end=" ", flush=True)
    normalizer.adapt(X_train)
    print("Done.")

    # Initializer 1
    print("Constructing 'initializer_1'...", end=" ", flush=True)
    initializer_1 = get_prior_kernels(n_channels=1)
    print("Done.")

    # Initializer 2
    print("Constructing 'initializer_2'...", end=" ", flush=True)
    initializer_2 = generate_random_kernels(shape=(3,3,18,32))
    print("Done.")
    # endregion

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
            kernel_initializer=initializer_1, trainable=False,
            padding="same", use_bias=False
        ),
        layers.BatchNormalization(),
        layers.ReLU(),
        layers.MaxPooling2D(pool_size=(2,2)),

        # Filter section 2
        layers.Conv2D(
            filters=32, kernel_size=3,
            kernel_initializer=initializer_2, trainable=True,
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

# Compile model
def compile_model(model, loss = "sparse_categorical_crossentropy", optimizer="adam", metrics=None):
    print("Compiling model...", end=" ", flush=True)
    if metrics is None:
        metrics = ["accuracy"]
    model.compile(loss=loss, optimizer=optimizer, metrics=metrics)
    print("Done.")

ALL_MODELS = True
CURR_MODEL = _build_m4

# Build models
def build_models(X_train):
    if ALL_MODELS:
        for i, builder in enumerate(
            (_build_m0, _build_m1, _build_m2, _build_m3, _build_m4),
            start=1
        ):
            yield i, builder(X_train)
    else:
        yield CURR_MODEL(X_train)