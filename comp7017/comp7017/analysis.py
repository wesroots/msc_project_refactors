import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from comp7017.model_config import ModelResults

custom_palette = ("#dddddd", "#aaaaaa", "#415a77", "#1b263b", "#000000")

TITLE_FONT_SIZE = 16
AXIS_FONT_SIZE = 14
XY_LABEL_FONT_SIZE = 12
LEGEND_FONT_SIZE = 8
FIGSIZE_M = (9,5)
FIGSIZE_L = (11,5)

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

# ---------- SHARED METRIC BAR PLOT HELPERS ----------
def _get_metrics_df_long(
    model_results: list[ModelResults],
    attributes: list[str],
    labels: dict[str, str] | None = None
) -> pd.DataFrame:
    """Return one row per model and requested metric.

    History-valued metrics use the zero-based best checkpoint epoch.
    Scalar metrics are used as stored.
    """
    rows = []

    for i, res in enumerate(model_results):
        for attribute in attributes:
            value = getattr(res, attribute)

            if isinstance(value, list):
                value = value[res.best_epoch]

            rows.append({
                "Model": f"M{i} — '{res.name}'",
                "Metric": labels.get(attribute, attribute) if labels else attribute,
                "Value": value
            })

    return pd.DataFrame(rows, columns=["Model", "Metric", "Value"])


def _get_metrics_axis(
    df_long: pd.DataFrame,
    axis: Axes,
    name: str,
    upper_y_lim: float = 1
) -> Axes:
    ax = sns.barplot(
        data=df_long,
        x="Metric", y="Value", hue="Model",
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


# ---------- VALIDATION LOSS/ACC BAR PLOT ----------
def val_loss_acc_barplot(train_results: list[ModelResults]) -> Figure:

    labels = {
        "val_accuracy": "Best Checkpoint Validation Accuracy",
        "val_loss": "Best Checkpoint Validation Loss"
    }
    df_long = _get_metrics_df_long(
        train_results, ["val_accuracy", "val_loss"], labels
    )

    fig = plt.figure(figsize=FIGSIZE_M)
    gs = gridspec.GridSpec(
        1,2,
        top=0.88
    )

    acc_fig_ax = fig.add_subplot(gs[0,0])
    acc_ax = _get_metrics_axis(
        df_long[df_long["Metric"] == labels["val_accuracy"]],
        axis=acc_fig_ax, name="", upper_y_lim=1
    )

    loss_fig_ax = fig.add_subplot(gs[0,1])
    loss_ax = _get_metrics_axis(
        df_long[df_long["Metric"] == labels["val_loss"]],
        axis=loss_fig_ax, name="", upper_y_lim=0.6
    )

    acc_ax.legend_ = None
    loss_ax.legend(loc="upper right", fontsize=LEGEND_FONT_SIZE)

    for ax in (acc_ax, loss_ax):
        ax.set_ylabel("Value", fontsize=XY_LABEL_FONT_SIZE)

    loss_ax.set_title("Loss", fontsize=AXIS_FONT_SIZE)
    acc_ax.set_title("Accuracy", fontsize=AXIS_FONT_SIZE)
    fig.suptitle("Validation Loss & Accuracy", fontsize=TITLE_FONT_SIZE)

    return fig


# ---------- P/R/F1 BAR PLOT ----------
def p_r_f1_barplot(model_results: list[ModelResults]) -> Figure:

    metric_names = ["precision", "recall", "f1"]
    train_attributes = [f"train_{name}" for name in metric_names]
    val_attributes = [f"val_{name}" for name in metric_names]

    metric_labels = ["Precision", "Recall", "F1"]
    val_df = _get_metrics_df_long(
        model_results, val_attributes, dict(zip(val_attributes, metric_labels))
    )

    fig = plt.figure(figsize=FIGSIZE_M)
    gs = gridspec.GridSpec(
        1,2,
        top=0.88
    )

    train_metrics_fig_ax = fig.add_subplot(gs[0,0])
    if model_results and all(
        getattr(res, attribute, None) is not None
        for res in model_results
        for attribute in train_attributes
    ):
        train_df = _get_metrics_df_long(
            model_results, train_attributes, dict(zip(train_attributes, metric_labels))
        )
        train_metrics_ax = _get_metrics_axis(
            train_df, name="Train set", axis=train_metrics_fig_ax
        )
        train_metrics_ax.legend_ = None
    else:
        # Current exports contain validation P/R/F1 only. Preserve the layout
        # without inventing training metrics or substituting accuracy/loss.
        train_metrics_ax = train_metrics_fig_ax
        for side in ("top", "right"):
            train_metrics_ax.spines[side].set_visible(False)
        train_metrics_ax.yaxis.grid(True, alpha=0.1, color="black", linewidth=1)
        train_metrics_ax.set_axisbelow(True)
        train_metrics_ax.set_ylim((0, 1))
        train_metrics_ax.set_xlim(-0.5, 2.5)
        train_metrics_ax.set_xticks(range(3), metric_labels)
        train_metrics_ax.set_xlabel("Train set")
        train_metrics_ax.set_ylabel("Value")
        train_metrics_ax.text(
            0.5, 0.5, "Training metrics not exported",
            ha="center", va="center", transform=train_metrics_ax.transAxes
        )

    val_metrics_fig_ax = fig.add_subplot(gs[0,1])
    val_metrics_ax = _get_metrics_axis(
        val_df, name="Validation set", axis=val_metrics_fig_ax
    )
    val_metrics_ax.legend(loc="lower right", fontsize=LEGEND_FONT_SIZE)

    fig.suptitle("Precision/Recall/F1", fontsize=TITLE_FONT_SIZE)

    return fig


# ---------- TRAIN/VAL HISTORY LINE PLOTS ----------
def plot_history(model_results: list[ModelResults], models: set[int] | None = None) -> Figure | None:

    # Plot all models unless specific zero-based model indices are supplied.
    if models is None:
        model_loop = range(len(model_results))
    else:
        oob_model_nums = sorted(num for num in models if not 0 <= num < len(model_results))
        if oob_model_nums:
            raise ValueError(f"Invalid model indices: {oob_model_nums}.")
        model_loop = sorted(models)

    fig = None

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

        fig.suptitle(f"Train/Val History per Epoch (M{model_num} — '{model_results[model_num].name}')", fontsize=TITLE_FONT_SIZE)

    return fig