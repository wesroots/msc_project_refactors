import json

from comp7017.tf_models import ModelResults
from comp7017.config import TRAIN_RESULTS_DIR

from pathlib import Path

def confirm_export() -> bool:
    while True:
        response = input("Export model training results? [y/n]: ").strip().lower()

        if response in ("y", "n"):
            print("")
            return response == "y"

        print("Invalid input, please try again.")

def export_training_results(model_results: ModelResults, model_num: int, export_path: Path = TRAIN_RESULTS_DIR) -> None:
    export_dict = {
        "name": model_results.name,
        "train_time": model_results.train_time,
        "best_epoch": model_results.best_epoch,
        "ckpt_val_acc": model_results.ckpt_val_acc,
        "ckpt_val_loss": model_results.ckpt_val_loss,
        "history": model_results.history,
        "bmc_path": str(model_results.bmc_path),
        "metrics": model_results.performance_metrics
    }

    export_path = export_path / f"result_{model_num}.{model_results.name}.json"

    with open(export_path, "w") as f:
        json.dump(export_dict, f)

    print(f"Exported Model {model_num} training results as '{export_path}'")