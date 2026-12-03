from keras.callbacks import ModelCheckpoint
from comp7017.config import BMC_DIR
from pathlib import Path

import time

BATCH_SIZE = 32
EPOCHS = 15
VERBOSE = True

def create_callback(
        name: str,
        model_number: int,
        monitor: str = "val_accuracy",
        path: Path = BMC_DIR
    ) -> tuple[ModelCheckpoint, Path]:

    print(f"Creating callback...", end=" ", flush=True)

    path.mkdir(parents=True, exist_ok=True)

    ckpt_file_path = path / f"checkpoint_{model_number}.{name}.keras"

    checkpoint = ModelCheckpoint(
        filepath=ckpt_file_path,
        monitor=monitor,
        mode="max",
        save_best_only=True
    )

    print("Done.")

    return (checkpoint, ckpt_file_path)

def fit_model(
        model, X_train, y_train, X_val, y_val, bmc_callback: ModelCheckpoint,
        batch_size=BATCH_SIZE, epochs=EPOCHS, verbose=True
    ):

    start_time = time.perf_counter()

    print(f"Beginning training...")

    hist = model.fit(
        X_train, y_train,
        batch_size=batch_size,
        epochs=epochs,
        verbose=verbose,
        validation_data=(X_val, y_val),
        callbacks=[bmc_callback]
    )

    train_time = time.perf_counter() - start_time
    print(f"Training complete; elapsed time: {train_time // 60:.0f}m {train_time % 60:.2f}s.")

    return hist, train_time