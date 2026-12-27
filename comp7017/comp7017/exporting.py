import json

from comp7017.model_config import TrainingResults, ModelResults
from comp7017.config import TRAIN_RESULTS_DIR

from pathlib import Path

def export_results(
        training_results: TrainingResults,
        best_checkpoint_results: ModelResults,
        model_num: int,
        export_path: Path = TRAIN_RESULTS_DIR
    ) -> None:

    export_dict = {
        # Metadata
        "name": training_results.name,
        "train_time": training_results.train_time,
        "bmc_path": str(training_results.bmc_path),
        "best_epoch": best_checkpoint_results.best_epoch,
        # History
        "history": training_results.history,
        # Val Metrics
        "val_metrics": best_checkpoint_results.val_metrics,
        # Train Metrics
        "train_metrics": best_checkpoint_results.train_metrics
    }

    export_path = export_path / f"result_{model_num}.{training_results.name}.json"

    with open(export_path, "w") as f:
        json.dump(export_dict, f)

    print(f"Exported Model {model_num} training results as '{export_path}'")