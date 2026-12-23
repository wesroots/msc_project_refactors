import numpy as np
import keras

from comp7017.model_config import ModelResults, TrainingResults
from sklearn.metrics import precision_score, recall_score, f1_score
from keras.models import load_model

def evaluate_model(training_results: TrainingResults, data) -> ModelResults:

    model: keras.Model = load_model(training_results.bmc_path)
    best_epoch = int(np.argmax(training_results.history["val_accuracy"]))

    metrics = {}

    for split, histname in zip(("train", "val"), ("", "val_")):

        X = data[f"X_{split}"]
        y = data[f"y_{split}"]

        y_pred = np.argmax(
            model.predict(X, batch_size=256, verbose=1),
            axis=1
        )

        metrics[f"{split}"] = {
            "acc": training_results.history[f"{histname}accuracy"],
            "loss": training_results.history[f"{histname}loss"],
            "precision": precision_score(y, y_pred, average="macro"),
            "recall": recall_score(y, y_pred, average="macro"),
            "f1": f1_score(y, y_pred, average="macro")
        }

    return ModelResults(
        name=training_results.name,
        train_time=training_results.train_time,
        history=training_results.history,
        bmc_path=training_results.bmc_path,
        best_epoch=best_epoch,
        val_accuracy=metrics["val"]["acc"],
        val_loss=metrics["val"]["loss"],
        val_precision=metrics["val"]["precision"],
        val_recall=metrics["val"]["recall"],
        val_f1=metrics["val"]["f1"],
        train_accuracy=metrics["train"]["acc"],
        train_loss=metrics["train"]["loss"]
    )