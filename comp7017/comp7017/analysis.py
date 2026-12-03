import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from dataclasses import dataclass

custom_palette = ("#1b263b", "#415a77", "#aaaaaa", "#dddddd")

@dataclass
class ModelResults:
    name: str
    train_time: float
    best_epoch: int
    ckpt_val_acc: float
    ckpt_val_loss: float
    history: dict
    bmc_path: str
    metrics: dict

    # def __repr__(self):
    #     return f"model_{self.name}"

def _create_bar_ax(data: pd.DataFrame, axis, palette=custom_palette, upper_y_lim: int = 1):
    data_long = data.melt(id_vars="Model", var_name="Metric", value_name="Value")

    ax = sns.barplot(
        data_long,
        x="Metric", y="Value", hue="Model",
        ax=axis,
        palette=palette,
        linewidth=1, edgecolor="black",
        width=0.7
    )

    ax.set_ylim((0, upper_y_lim))

    return ax

def val_loss_acc_bar_plot(model_results: ModelResults):
    names = []
    ckpt_val_acc_list = []
    ckpt_val_loss_list = []

    for i, model in enumerate(model_results):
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
    acc_ax = _create_bar_ax(table.drop(columns=["Validation Loss"]), axis=acc_fig_ax, upper_y_lim=1)

    loss_fig_ax = fig.add_subplot(gs[0,1])
    loss_ax = _create_bar_ax(table.drop(columns=["Validation Accuracy"]), axis=loss_fig_ax, upper_y_lim=0.6)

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

    # sns.barplot(table)