import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from dataclasses import dataclass
from matplotlib.axes import Axes
from matplotlib.figure import Figure

custom_palette = ("#dddddd", "#aaaaaa", "#415a77", "#1b263b", "#000000")

@dataclass
class TrainResult:
    name: str
    train_time: float
    best_epoch: int
    ckpt_val_acc: float
    ckpt_val_loss: float
    history: dict
    bmc_path: str
    metrics: dict

def _get_attributes(
        train_results: list[TrainResult], attribute: str
    ) -> dict:
    """
    ### Returns list of dicts of name and given attribute for each model:
    ```
    [
        {
            "model_1_name": attribute,
            ...,
            "model_n_name": attribute
        }
    ]
    ```
    -----
    ### Parameters:
        - `train_results`: list of model `TrainResult` objects
        - `attributes`: list of model training attributes to fetch
    """

    attribute_dict = {}

    for res in train_results:
        attribute_dict[getattr(res, "name")] = getattr(res, attribute)

    return attribute_dict

# ---------- VALIDATION LOSS/ACC BAR PLOT ----------
# Helper function for val loss/acc bar plot
def _get_val_loss_acc_ax(
        data: pd.DataFrame,
        axis, palette=custom_palette,
        upper_y_lim: float = 1
        ) -> Axes:

    data_long = data.melt(id_vars="Model", var_name="Metric", value_name="Value")

    ax = sns.barplot(
        data_long,
        x="Metric", y="Value", hue="Model",
        ax=axis,
        palette=palette,
        linewidth=0.5, edgecolor="black",
        width=0.7
    )

    ax.set_ylim((0, upper_y_lim))

    return ax

# Wrapper for val loss/acc bar plot
def val_loss_acc_barplot(train_results: list[TrainResult]) -> Figure:
    names = []
    ckpt_val_acc_list = []
    ckpt_val_loss_list = []

    for i, model in enumerate(train_results):
        names.append(f"M{i} — '{model.name}'")
        ckpt_val_acc_list.append(model.ckpt_val_acc)
        ckpt_val_loss_list.append(model.ckpt_val_loss)

    table = pd.DataFrame({
        "Model": names,
        "Validation Accuracy": ckpt_val_acc_list,
        "Validation Loss": ckpt_val_loss_list
    })

    fig = plt.figure(figsize=(9,5))
    gs = gridspec.GridSpec(
        1,2,
        top=0.88
    )

    acc_fig_ax = fig.add_subplot(gs[0,0])
    acc_ax = _get_val_loss_acc_ax(table.drop(columns=["Validation Loss"]), axis=acc_fig_ax, upper_y_lim=1)

    loss_fig_ax = fig.add_subplot(gs[0,1])
    loss_ax = _get_val_loss_acc_ax(table.drop(columns=["Validation Accuracy"]), axis=loss_fig_ax, upper_y_lim=0.6)

    acc_ax.legend_ = None
    loss_ax.legend(loc="upper right", fontsize=8)

    for ax in (acc_ax, loss_ax):
        # Spine
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

        # Gridlines
        ax.yaxis.grid(True, alpha=0.1, color="black", linewidth=1)
        ax.set_axisbelow(True)

        # Format axis labels
        # Remove x labels "Metric"
        ax.set_xlabel("")
        ax.set_ylabel("Value", fontsize=12)

    loss_ax.set_title("Loss", fontsize=14)
    acc_ax.set_title("Accuracy", fontsize=14)
    fig.suptitle("Validation Loss & Accuracy", fontsize=14)

    return fig

# ---------- P/R/F1 BAR PLOT ----------
def _get_metrics_df_long(metrics_dict: dict, split: str) -> pd.DataFrame:
    rows = []

    # Loop over all models and metrics
    for i, (model_name, metric_splits) in enumerate(metrics_dict.items()):
        row = {
            "model": fr"M{i} — '{model_name}'",
            "Precision": metric_splits[split]["precision"],
            "Recall": metric_splits[split]["recall"],
            "F1": metric_splits[split]["f1"]
        }

        rows.append(row)

    df = pd.DataFrame(rows)
    df_long = df.melt(id_vars="model", var_name="metric", value_name="Value")
    df_long["split"] = split

    return df_long

def _get_metrics_axis(df_long: pd.DataFrame, axis, name: str, upper_y_lim=1) -> Axes:
    ax = sns.barplot(
        data=df_long,
        x="metric", y="Value", hue="model",
        ax=axis,
        palette=custom_palette,
        linewidth=0.5, edgecolor="black",
        width=0.7
    )

    ax.set_ylim((0, upper_y_lim))
    ax.set_xlabel(name)

    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    ax.yaxis.grid(True, alpha=0.1, color="black", linewidth=1)
    ax.set_axisbelow(True)

    return ax

def p_r_f1_barplot(train_results: list[TrainResult]):
    metrics_dict = _get_attributes(train_results, "metrics")

    train_df_long = _get_metrics_df_long(metrics_dict, "train")
    val_df_long = _get_metrics_df_long(metrics_dict, "val")

    fig = plt.figure(figsize=(9,5))
    gs = gridspec.GridSpec(
        1,2,
        top=0.88
    )

    train_metrics_fig_ax = fig.add_subplot(gs[0,0])
    train_metrics_ax = _get_metrics_axis(train_df_long, name= "Train set",axis=train_metrics_fig_ax)

    val_metrics_fig_ax = fig.add_subplot(gs[0,1])
    val_metrics_ax = _get_metrics_axis(val_df_long, name= "Validation set", axis=val_metrics_fig_ax)

    train_metrics_ax.legend_ = None
    val_metrics_ax.legend(loc="lower right", fontsize=8)

    return fig