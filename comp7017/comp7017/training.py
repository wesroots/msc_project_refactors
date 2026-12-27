from comp7017.model_config import ModelConfig, TrainingResults
from comp7017.config import BMC_DIR

from keras.callbacks import ModelCheckpoint, EarlyStopping
from pathlib import Path

import time
import keras
import numpy as np

def _create_checkpoint_callback(model_config, n) -> tuple[ModelCheckpoint, Path]:
    print("Creating callback...", end=" ", flush=True)

    BMC_DIR.mkdir(parents=True, exist_ok=True)

    ckpt_file_path = BMC_DIR / f"checkpoint_{n}.{model_config.name}.keras"

    checkpoint = ModelCheckpoint(
        filepath=ckpt_file_path,
        monitor="val_loss",
        mode="min",
        save_best_only=True
    )

    print("Done.")

    return (checkpoint, ckpt_file_path)

def _create_early_stopping_callback():
    callback = EarlyStopping(
        monitor="val_loss",
        patience=5,
        min_delta=0,
        mode="min",
        restore_best_weights=True,
        verbose=1
    )

    return callback

def fit_model(
        model_config: ModelConfig, data: dict, n, verbose: int = 1
    ) -> TrainingResults:

    """
    Takes `ModelConfig` object, creates callback & BMC Path objects, fits model, and returns:
    - `history` -> list
    - `train_time` -> float
    - `bmc_path` -> Path
    """

    if verbose not in {0, 1}:
        raise ValueError(f"Verbosity mode should be either 0 or 1. Given: {verbose}.")

    early_stopping_callback = _create_early_stopping_callback()

    # Create callback object (val accuracy) and BMC path to recall ckpt weights
    checkpoint_callback, bmc_path = _create_checkpoint_callback(model_config, n)

    model = model_config.build(X_train=[data["X_train"]])

    optimizer = keras.optimizers.get(model_config.optimizer)

    if optimizer is None:
        raise ValueError(f"No optimizer returned (`model.config.optimizer` = `{model_config.optimizer}`)")

    optimizer.learning_rate = model_config.learning_rate

    if verbose != 0:
        print("Compiling model...", end=" ", flush=True)

    model.compile(
        loss=model_config.loss,
        optimizer=model_config.optimizer,
        metrics=model_config.metrics
    )
    if verbose != 0:
        print("Done.")
        print(f"Fitting model...")

    start_time = time.perf_counter()

    history = model.fit(
        data["X_train"], data["y_train"],
        batch_size=model_config.batch_size,
        epochs=model_config.epochs,
        verbose=model_config.verbose,
        validation_data=(data["X_val"], data["y_val"]),
        callbacks=[early_stopping_callback, checkpoint_callback]
    )

    train_time = time.perf_counter() - start_time

    if verbose != 0:
        print(f"Model fit; elapsed time: {train_time // 60:.0f}m {train_time % 60:.2f}s.")
        print(f"Best epoch: {int(np.argmin(history.history['val_loss']))}")

    return TrainingResults(
        name=model_config.name,
        history=history.history,
        train_time=train_time,
        bmc_path=bmc_path
    )