import keras
from keras import layers

from comp7017.kernels import generate_prior_kernels, generate_random_kernels
from comp7017.tf_models import normalizer

def _build_m4(X_train, normalizer = normalizer):

    # Normalizer
    print("Constructing normalizer...", end=" ", flush=True)
    normalizer.adapt(X_train)
    print("Done.")

    # Initializer 1
    print("Constructing 'initializer_1'...", end=" ", flush=True)
    initializer_1 = generate_prior_kernels(n_channels=1)
    print("Done.")
    print(f" - Shape: {initializer_1.shape}")

    # Initializer 2
    print("Constructing 'initializer_2'...", end=" ", flush=True)
    initializer_2 = generate_random_kernels(shape=(3,3,32,14))
    print("Done.")
    print(f" - Shape: {initializer_2.shape}")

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
    ], name="cnn_dense_head")

    return model