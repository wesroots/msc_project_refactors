import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from dataclasses import dataclass
from matplotlib.axes import Axes
from matplotlib.figure import Figure

custom_palette = ("#dddddd", "#aaaaaa", "#415a77", "#1b263b", "#000000")

TITLE_FONT_SIZE = 16
AXIS_FONT_SIZE = 14
XY_LABEL_FONT_SIZE = 12
LEGEND_FONT_SIZE = 8
FIGSIZE_M = (9,5)
FIGSIZE_L = (11,5)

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

def _format_axes(
        ax: Axes,
        labels: tuple[str, str] = ("", ""),
        title: str = "",
        spines: bool = True,
        grid: bool = True,
        legend: bool = True,
        legend_loc: str | None = None,
        ylim: tuple = (0,1)
    ) -> None:

    if spines:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    if grid:
        ax.yaxis.grid(True, alpha=0.1, color="black", linewidth=1)
        ax.set_axisbelow(True)

    if not legend:
        ax.legend_ = None
    else:
        ax.legend(fontsize=LEGEND_FONT_SIZE)

    ax.set_xlabel(labels[0], fontsize=XY_LABEL_FONT_SIZE)
    ax.set_ylabel(labels[1], fontsize=XY_LABEL_FONT_SIZE)

    ax.set_title(title, fontsize=AXIS_FONT_SIZE)

    ax.set_ylim(ylim)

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

    ckpt_val_acc_dict = _get_attributes(train_results, "ckpt_val_acc")
    ckpt_val_loss_dict = _get_attributes(train_results, "ckpt_val_loss")

    names = [f"M{i} — '{x}'" for i, x in enumerate(ckpt_val_acc_dict.keys())]

    df = pd.DataFrame({
        "Model": names,
        "Best Checkpoint Validation Accuracy": ckpt_val_acc_dict.values(),
        "Best Checkpoint Validation Loss": ckpt_val_loss_dict.values()
    })

    fig = plt.figure(figsize=FIGSIZE_M)
    gs = gridspec.GridSpec(
        1,2,
        top=0.88
    )

    acc_fig_ax = fig.add_subplot(gs[0,0])
    acc_ax = _get_val_loss_acc_ax(df.drop(columns=["Best Checkpoint Validation Loss"]), axis=acc_fig_ax, upper_y_lim=1)

    loss_fig_ax = fig.add_subplot(gs[0,1])
    loss_ax = _get_val_loss_acc_ax(df.drop(columns=["Best Checkpoint Validation Accuracy"]), axis=loss_fig_ax, upper_y_lim=0.6)

    acc_ax.legend_ = None
    loss_ax.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)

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
        ax.set_ylabel("Value", fontsize=XY_LABEL_FONT_SIZE)

    loss_ax.set_title("Loss", fontsize=AXIS_FONT_SIZE)
    acc_ax.set_title("Accuracy", fontsize=AXIS_FONT_SIZE)
    fig.suptitle("Validation Loss & Accuracy", fontsize=TITLE_FONT_SIZE)

    return fig

# ---------- P/R/F1 BAR PLOT ----------
def _get_metrics_df_long(metrics_dict: dict, split: str) -> pd.DataFrame:
    """
    Takes metrics dictionary in the form:
    ```
    {
        "train": {
            "precision": value,
            "recall": value,
            "f1": value
        },
        "val": {
            "precision": value,
            "recall": value,
            "f1": value
        }
    }
    ```
    and returns a long-form pandas `DataFrame` for plotting.
    """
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

    fig = plt.figure(figsize=FIGSIZE_M)
    gs = gridspec.GridSpec(
        1,2,
        top=0.88
    )

    train_metrics_fig_ax = fig.add_subplot(gs[0,0])
    train_metrics_ax = _get_metrics_axis(train_df_long, name= "Train set",axis=train_metrics_fig_ax)

    val_metrics_fig_ax = fig.add_subplot(gs[0,1])
    val_metrics_ax = _get_metrics_axis(val_df_long, name= "Validation set", axis=val_metrics_fig_ax)

    train_metrics_ax.legend_ = None
    val_metrics_ax.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE)

    fig.suptitle("Precision/Recall/F1", fontsize=TITLE_FONT_SIZE)

    return fig

# ---------- TRAIN/VAL HISTORY LINE PLOTS ----------
def plot_history(train_results: list[TrainResult], models: set[int] | None = None) -> Figure:

    # If `models` is left empty, create loop for all models
    # If `models` specifies model histories to plot, create a list to loop over
    if models is None:
        model_loop = set(range(len(train_results)))
    else:
        if max(models) > len(train_results):
            oob_model_nums = list(filter(lambda num: num > len(train_results), models))
            raise ValueError(f"Model numbers must be less than or equal to the length of `train_results` ({oob_model_nums}).")
        model_loop = models

    for model_num in model_loop:
        train_acc_hist = train_results[model_num].history["accuracy"]
        train_loss_hist = train_results[model_num].history["loss"]

        val_acc_hist = train_results[model_num].history["val_accuracy"]
        val_loss_hist = train_results[model_num].history["val_loss"]

        fig = plt.figure(figsize=FIGSIZE_L)
        gs = gridspec.GridSpec(
            1,2
        )

        h_acc_ax = fig.add_subplot(gs[0,0])
        h_loss_ax = fig.add_subplot(gs[0,1])

        for axis, history in zip(
            (h_acc_ax, h_loss_ax),
            ((train_acc_hist, val_acc_hist), (train_loss_hist, val_loss_hist))
        ):
            sns.lineplot(
                y=history[0], x=range(len(train_acc_hist)),
                color=custom_palette[1],
                ax=axis,
                label="Training Set"
            )

            sns.lineplot(
                y=history[1], x=range(len(val_acc_hist)),
                color=custom_palette[3],
                ax=axis,
                label="Validation Set"
            )

        _format_axes(h_acc_ax, ylim=(0.4, 1), legend=False, labels=("Epoch", "Value"), title="Accuracy")
        _format_axes(h_loss_ax, labels=("Epoch", "Value"), title="Loss")

        fig.suptitle(f"Train/Val History per Epoch (M{model_num} — '{train_results[model_num].name}')", fontsize=TITLE_FONT_SIZE)