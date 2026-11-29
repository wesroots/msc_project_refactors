from comp7017.tf_models import ModelResults
from comp7017.config import TRAIN_RESULTS_DIR

def export_training_results(model_results: ModelResults, model_num: int) -> None:
    export_dict = {
        "name": model_results.name,
        "train_time": model_results.train_time,
        "best_epoch": model_results.best_epoch,
        "ckpt_val_acc": model_results.ckpt_val_acc,
        "ckpt_val_loss": model_results.ckpt_val_loss,
        "history": model_results.history
    }

    export_path = TRAIN_RESULTS_DIR / f"{model_results.name}"

    # ADD EXPORT LOGIC

    print(f"Exported Model {model_num} training results to '{export_path}'")