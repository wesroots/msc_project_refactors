import sys
import argparse

from comp7017.data import download_classes, prepare_xy_splits, prepare_ttv_splits
from comp7017.training import fit_model
from comp7017.exporting import export_results
from comp7017.model_config import MODEL_CONFIGS, TrainingResults, ModelResults
from comp7017.evaluation import evaluate_model

def main(models: list[str], export: bool):

    print("<<< LOADING & PROCESSING DATA >>>")
    download_classes(verbose=1)

    X, y = prepare_xy_splits(verbose=1)
    ttv_splits = prepare_ttv_splits(X, y, verbose=1)

    if len(models) == 1 and models[0] == "all":
        models = list(MODEL_CONFIGS.keys())

    for model in models:
        print(f"\n<<< TRAINING MODEL {model[-1]} ({MODEL_CONFIGS[model].name}) >>>")
        # Given model configuration, return fitted model results:
        # `name`, `history`, `train_time`, `bmc_path`
        training_results: TrainingResults = fit_model(MODEL_CONFIGS[model], ttv_splits, model[-1], verbose=1)

        # Pass model_results object, load best ckpt model, evaluate on val and train splits, return:
        # `best_epoch`, `val_accuracy`, `val_loss`, `train_accuracy`, `train_loss`, `val_precision`, `val_recall`, `val_f1`
        ckpt_eval_results: ModelResults = evaluate_model(training_results, ttv_splits)

        if export:
            export_results(training_results, ckpt_eval_results, model_num=int(model[-1]))


if __name__ == "__main__":
    model_choices = list(MODEL_CONFIGS.keys()) + ["all"]

    parser = argparse.ArgumentParser(prog="PROG", usage="%(prog)s [options]")

    # Models argument
    parser.add_argument(
        "-m", "--models",
        type=str,
        nargs="+",
        choices= model_choices,
        default=["all"],
        help="Select models to train. E.g.: `['m0', 'm2', 'm3']`. Default = `['all']`"
    )

    # Export boolean flag argument
    parser.add_argument(
            "-e", "--export",
            action="store_true",
            help="Export training results."
        )

    args = parser.parse_args()

    main(models=args.models, export=args.export)