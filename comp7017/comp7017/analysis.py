import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Literal

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from comp7017.model_config import ModelResults

custom_palette = (
    "#212529",
    "#343a40",
    "#495057",
    "#6c757d",
    "#adb5bd",
    "#ced4da"
)

TITLE_FONT_SIZE = 16
AXIS_FONT_SIZE = 14
XY_LABEL_FONT_SIZE = 12
LEGEND_FONT_SIZE = 8
FIGSIZE_M = (9,5)
FIGSIZE_L = (11,5)

LegendLoc = Literal[
    "best",
    "upper right",
    "upper left",
    "lower left",
    "lower right",
    "right",
    "center left",
    "center right",
    "lower center",
    "upper center",
    "center"
]

def _format_axes(
        ax: Axes,
        labels: tuple[str, str] = ("", ""),
        title: str = "",
        spines: bool = True,
        grid: bool = True,
        legend: bool = True,
        legend_loc: LegendLoc | None = None,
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
        ax.legend(fontsize=LEGEND_FONT_SIZE, loc=legend_loc)

    ax.set_xlabel(labels[0], fontsize=XY_LABEL_FONT_SIZE)
    ax.set_ylabel(labels[1], fontsize=XY_LABEL_FONT_SIZE)

    ax.set_title(title, fontsize=AXIS_FONT_SIZE)

    ax.set_ylim(ylim)

def _get_metrics_axis(
    df_long: pd.DataFrame,
    axis: Axes,
    x: str = "metric",
    y: str = "value",
    hue: str = "model"
) -> Axes:
    ax = sns.barplot(
        data=df_long,
        x=x, y=y, hue=hue,
        ax=axis,
        palette=custom_palette,
        linewidth=0.5, edgecolor="black",
        width=0.7
    )

    return ax

# ---------- VALIDATION LOSS/ACC BAR PLOT ----------
# ---------- VALIDATION LOSS/ACC BAR PLOT ----------
def val_loss_acc_barplot(model_results: list[ModelResults]) -> Figure:

    long_list = []

    for result in model_results:
        for metric in ("accuracy", "loss"):
            long_list.append({
                "Model": result.name,
                "metric": metric.title(),
                "value": result.val_metrics[metric][result.best_epoch]
            })

    fig = plt.figure(figsize=FIGSIZE_M)

    ax = _get_metrics_axis(
        pd.DataFrame(long_list),
        fig.add_subplot(),
        x="metric",
        y="value",
        hue="Model"
    )

    _format_axes(ax, legend_loc="upper right", labels=("Metric", "Value"))

    fig.suptitle("Validation Loss & Accuracy", fontsize=TITLE_FONT_SIZE)

    return fig


# ---------- P/R/F1 BAR PLOT ----------
def p_r_f1_barplot(model_results: list[ModelResults]) -> Figure | pd.DataFrame:

    long_list = []

    for split in ("val", "train"):
        for result in model_results:
            for metric in ("precision", "recall", "f1"):
                metric_dict = getattr(result, f"{split}_metrics")
                long_list.append({
                    "Model": result.name,
                    "split": split,
                    "metric": metric.title(),
                    "value": metric_dict[metric]
                })

    fig = plt.figure(figsize=FIGSIZE_L)
    gs = gridspec.GridSpec(
        1,2
    )

    long_df = pd.DataFrame(long_list)

    train_metrics_ax = _get_metrics_axis(
        long_df[long_df["split"] == "train"],
        fig.add_subplot(gs[0,0]),
        x="metric",
        y="value",
        hue="Model",
    )

    val_metrics_ax = _get_metrics_axis(
        long_df[long_df["split"] == "val"],
        fig.add_subplot(gs[0,1]),
        x="metric",
        y="value",
        hue="Model"
    )

    labels = ("Metric", "Value")
    _format_axes(train_metrics_ax, legend=False, labels=labels, title="Training")
    _format_axes(val_metrics_ax, legend_loc="lower right", labels=labels, title="Validation")

    fig.suptitle("Training/Validation Set P/R/F1", fontsize=TITLE_FONT_SIZE)

    return fig


def performance_summary(model_results: list[ModelResults]):
    rows = []

    for result in model_results:
        row = {}
        best_epoch = result.best_epoch
        row["Model"] = result.name
        for split in ("train", "val"):
            metrics = (
                result.train_metrics if split == "train"
                else result.val_metrics
            )

            row[f"{split[0].upper()}A"] = metrics["accuracy"][best_epoch]
            row[f"{split[0].upper()}L"] = metrics["loss"][best_epoch]
            row[f"{split[0].upper()}P"] = metrics["precision"]
            row[f"{split[0].upper()}R"] = metrics["recall"]
            row[f"{split[0].upper()}F1"] = metrics["f1"]

        rows.append(row)

    return pd.DataFrame(rows).round(4)


# ---------- TRAIN/VAL HISTORY LINE PLOTS ----------
def plot_history(model_results: list[ModelResults], models: set[int] | None = None) -> Figure | None:

    # Plot all models unless specific zero-based model indices are given.
    if models is None:
        model_loop = range(len(model_results))
    else:
        oob_model_nums = sorted(num for num in models if not 0 <= num < len(model_results))
        if oob_model_nums:
            raise ValueError(f"Invalid model indices: {oob_model_nums}.")
        model_loop = sorted(models)

    fig = None

    max_epochs = 0
    min_acc = 1
    for i in model_loop:
        epochs = len(model_results[i].history["accuracy"])
        if epochs > max_epochs:
            max_epochs = epochs

        model_min_acc = min(model_results[i].history["accuracy"])
        if model_min_acc < min_acc:
            min_acc = model_min_acc

    for model_num in model_loop:
        train_acc_hist = model_results[model_num].history["accuracy"]
        train_loss_hist = model_results[model_num].history["loss"]

        val_acc_hist = model_results[model_num].history["val_accuracy"]
        val_loss_hist = model_results[model_num].history["val_loss"]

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
                color=custom_palette[-2],
                ax=axis,
                label="Training Set"
            )

            sns.lineplot(
                y=history[1], x=range(len(val_acc_hist)),
                color=custom_palette[0],
                ax=axis,
                label="Validation Set"
            )

        lower_acc_lim = max(0, min_acc - 0.05)
        _format_axes(h_acc_ax, ylim=(lower_acc_lim, 1), legend=False, labels=("Epoch", "Value"), title="Accuracy")
        _format_axes(h_loss_ax, labels=("Epoch", "Value"), title="Loss")

        for ax in (h_acc_ax, h_loss_ax):
            ax.set_xlim((0, max_epochs))

        fig.suptitle(f"Train/Val History per Epoch (M{model_num} — '{model_results[model_num].name}')", fontsize=TITLE_FONT_SIZE)

    return fig