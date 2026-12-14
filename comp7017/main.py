from comp7017.data import load_classes, prepare_xy_splits, prepare_ttv_splits
from comp7017.tf_models import build_models, compile_model, ModelResults
from comp7017.training import create_callback, fit_model
from comp7017.exporting import confirm_export, export_training_results

def main():

    export = confirm_export()

    # ---------- LOAD DATA ----------
    print("<<< LOADING & PROCESSING DATA >>>")
    load_classes()

    X, y = prepare_xy_splits()

    ttv_splits = prepare_ttv_splits(X, y)

    # ---------- FIT MODEL ----------
    model_generator = build_models(ttv_splits["X_train"])

    for i, model in model_generator:
        print(f"<<< CONSTRUCTING & FITTING MODEL {i} ('{model.name}') >>>")
        compile_model(model)

        callback, bmc_path = create_callback(model.name, i)
        hist, train_time = fit_model(
            model=model,
            X_train=ttv_splits["X_train"],
            y_train=ttv_splits["y_train"],
            X_val=ttv_splits["X_val"],
            y_val=ttv_splits["y_val"],
            bmc_callback=callback,
            epochs=30
        )

        model_results = ModelResults(
            name=model.name,
            history=hist,
            train_time=train_time,
            bmc_path=bmc_path
        )

        model_results.calculate_metrics(ttv_splits)

        print(f"BMC val: {model_results.ckpt_val_acc:.3f} acc / {model_results.ckpt_val_loss:.3f} loss.")

        if export:
            export_training_results(model_results, i)
        else:
            print("Training data not saved.")
        print("")

if __name__ == "__main__":
    main()