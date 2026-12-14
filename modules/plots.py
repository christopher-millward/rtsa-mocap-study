"""
Functions for plotting data from the statistics pipeline.

Author: Christopher Millward
"""
from matplotlib.ticker import StrMethodFormatter
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import ptitprince as pt
from scipy import stats
import seaborn as sns
import numpy as np
from typing import Literal

from config import (
    CUMULATIVE_MOTION_RAINCLOUD_PATH,
    OPERATED_CUMULATIVE_MOTION_HEATMAP_PATH,
    OPERATED_PERCENT_OF_TOTAL_HEATMAP_PATH,
    OPERATED_ROTATION_RATE_HEATMAP_PATH,
    RESULTS_PICKLE_PATH,
    ROTATION_RATE_RAINCLOUD_PATH,
)
from modules.general_utilities import (
    HEATMAP_FIELDS,
    add_percent_of_total_heatmaps,
    stack_heatmaps,
    summarize_heatmap_stack,
)
from modules.statistics import (
    NON_OPERATED_CUMULATIVE_ROTATION,
    NON_OPERATED_ROTATION_RATE,
    OPERATED_CUMULATIVE_ROTATION,
    OPERATED_ROTATION_RATE,
    PERCENT_OF_TOTAL_SUMMARY_STATISTIC,
    create_rotation_data_dataframe,
    operated_rotation_rate_subgroups,
)
from schema import ParticipantDetails


# -------------------------------------------------------------------
# Set Defaults
# -------------------------------------------------------------------
sns.set_theme(
    style="whitegrid",
    context="paper",
)
fig_size = (7.16, 5.0)  # 1 column width in inches
palette = "cividis"  # color palette for plots
dpi = 600  # dots per inch for the plots
transparent = False  # whether to save plots with transparent background
titles = False

# Heatmap display settings for each metric: (divisor applied to values for
# display, colour bar label after the statistic name, quantity named in the
# title).
HEATMAP_DISPLAY: dict[str, tuple[float, str, str]] = {
    "cumulative_rotation": (
        1000, "Rotation (degrees) $\\times 10^3$", "Rotation"),
    "rotation_rate": (
        1000, "Rotation Rate (degrees per hour) $\\times 10^3$", "Rotation"),
    "percent_of_total": (
        1, "% of Total Rotation", "Percentage of Total Rotation"),
}


# -------------------------------------------------------------------
# Plotting Functions
# -------------------------------------------------------------------
def plot_raincloud(
        data: list[ParticipantDetails],
        out_path: Path,
        fig_size: tuple[float, float] = fig_size,
        palette: str = palette,
        transparent: bool = transparent,
        dpi: int = 600,
        titles: bool = titles,
        metric: Literal["cumulative_rotation",
                        "rotation_rate"] = "cumulative_rotation",

) -> None:
    """Plot a raincloud plot of the cumulative totals.

    Args:
        data (list[ParticipantDetails]): List of ParticipantDetails objects.
        out_path (str): Path to save the plot.
        fig_size (tuple): Size of the figure.
    """
    # Prep data
    rotation_data = create_rotation_data_dataframe(data)
    if metric == "cumulative_rotation":
        operated_column = OPERATED_CUMULATIVE_ROTATION
        non_operated_column = NON_OPERATED_CUMULATIVE_ROTATION
        x_label = "Cumulative Humerothoracic Rotation (degrees)"
        title = "Distribution of Cumulative Humerothoracic Rotation"
    else:
        operated_column = OPERATED_ROTATION_RATE
        non_operated_column = NON_OPERATED_ROTATION_RATE
        x_label = "Humerothoracic Rotation Rate (degrees per hour)"
        title = "Distribution of Humerothoracic Rotation Rate"

    rotation_values = rotation_data[
        ["participant", operated_column, non_operated_column]
    ].rename(columns={
        operated_column: "Operated",
        non_operated_column: "Non-operated",
    })
    df_long = pd.melt(
        rotation_values,
        id_vars=["participant"],
        var_name="side",
        value_name="total",
    )

    # calculate p-value for paired t-test
    t_stat, p_value = stats.ttest_rel(
        rotation_values['Operated'],
        rotation_values['Non-operated']
    )

    # Make raincloud
    # set the theme for the plot
    fig, ax = plt.subplots(figsize=fig_size)

    # Overlay paired observations first
    for participant, group in df_long.groupby("participant"):
        if len(group) == 2:
            x = [
                group.loc[group["side"] == "Operated", "total"].iloc[0],
                group.loc[group["side"] == "Non-operated", "total"].iloc[0],
            ]

            ax.plot(
                x,
                [0, 1],
                color="gray",
                alpha=0.25,
                linewidth=0.75,
                zorder=0,
            )

    # Create raincloud plot
    pt.RainCloud(
        data=df_long,
        x="side",  # type: ignore
        y="total",  # type: ignore
        jitter=False,
        palette=palette,
        hue="side",  # type: ignore
        bw=0.2,
        width_viol=0.7,
        orient="h",
        ax=ax,
    )

    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1e}"))
    # ax.set_xlim(left=2e6)  # I manually set this after seeing the plot.

    ax.set_xlabel(x_label)
    ax.set_ylabel("Arm")
    if titles:
        ax.set_title(
            f"{title} "
            "in Operated vs. Non-Operated Sides"
        )

    # Annotate p-value
    # annotation_x_pos = 1.6e6
    annotation_x_pos = df_long["total"].max()
    x_min = 5e3
    x_range = annotation_x_pos - x_min
    x_bracket = annotation_x_pos + 0.05 * x_range
    bracket_width = 0.02 * x_range

    # Draw bracket
    ax.plot(
        [x_bracket, x_bracket],
        [0, 1],
        color="black",
        linewidth=1,
    )

    ax.plot(
        [x_bracket - bracket_width, x_bracket],
        [0, 0],
        color="black",
        linewidth=1,
    )

    ax.plot(
        [x_bracket - bracket_width, x_bracket],
        [1, 1],
        color="black",
        linewidth=1,
    )

    # Add p-value text
    ax.text(
        x_bracket + 0.01 * x_range,
        0.5,
        f"$p = {p_value:.2f}$",
        ha="left",
        va="center",
        fontsize=8,
    )

    plt.savefig(out_path, dpi=dpi, bbox_inches="tight",
                transparent=transparent)


def plot_rotation_rate_raincloud(
    data: list[ParticipantDetails],
    out_path: Path = ROTATION_RATE_RAINCLOUD_PATH,
    fig_size: tuple[float, float] = (fig_size[0], 9.0),
    palette: str = palette,
    transparent: bool = transparent,
    dpi: int = dpi,
    titles: bool = titles,
) -> None:
    """Plot stacked rainclouds of rotation rate by arm and by subgroup.

    One raincloud per group, top to bottom: operated arm, non-operated arm,
    then the operated arm of men, women, RTSA on the dominant arm and RTSA
    on the non-dominant arm. Each pair is annotated with the p-value of the
    test reported in the statistics workbook:

    * Operated vs non-operated: both arms come from the same participant, so
      pairing lines are drawn and a paired t-test is used.
    * Subgroups: every participant has one operated arm, so the groups
      within each pair are independent, no pairing lines are drawn and
      Welch's t-test is used.

    The subgroups come from `operated_rotation_rate_subgroups`, so they have
    the same validation and exclusions as the statistics workbook.

    Args:
        data (list[ParticipantDetails]): List of ParticipantDetails objects.
        out_path (Path): Path to save the plot.
        fig_size (tuple): Size of the figure.
        palette (str): Color palette for the groups.
        transparent (bool): Whether to save with a transparent background.
        dpi (int): Resolution of the saved figure.
        titles (bool): Whether to add a title.
    """
    # Prep data: one row per (group, participant) in long format
    rotation_data = create_rotation_data_dataframe(data)
    arms = {
        "Operated — all": rotation_data[OPERATED_ROTATION_RATE],
        "Non-operated — all": rotation_data[NON_OPERATED_ROTATION_RATE],
    }
    comparisons = {
        "Arm": arms,
        **{
            name: {
                f"Operated — {label.lower()}": values
                for label, values in comparison.items()
            }
            for name, comparison in operated_rotation_rate_subgroups(
                data).items()
        },
    }
    groups = {
        label: values
        for comparison in comparisons.values()
        for label, values in comparison.items()
    }
    order = list(groups)
    df_long = pd.concat(
        [
            pd.DataFrame({"group": label, "rate": values.to_numpy()})
            for label, values in groups.items()
        ],
        ignore_index=True,
    )

    # Make raincloud
    fig, ax = plt.subplots(figsize=fig_size)

    # Overlay paired observations of the two arms first
    for operated, non_operated in zip(*arms.values()):
        ax.plot(
            [operated, non_operated],
            [0, 1],
            color="gray",
            alpha=0.25,
            linewidth=0.75,
            zorder=0,
        )

    pt.RainCloud(
        data=df_long,
        x="group",  # type: ignore
        y="rate",  # type: ignore
        order=order,
        hue="group",  # type: ignore
        hue_order=order,
        palette=sns.color_palette(palette, n_colors=len(order)),
        jitter=False,
        bw=0.2,
        width_viol=0.7,
        orient="h",
        ax=ax,
    )
    # RainCloud adds a redundant legend when hue is set
    if ax.get_legend() is not None:
        ax.get_legend().remove()

    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.1e}"))
    ax.set_xlabel("Humerothoracic Rotation Rate (degrees per hour)")
    ax.set_ylabel("")
    ax.set_yticks(
        range(len(order)),
        [f"{label}\n(n = {len(groups[label])})" for label in order],
    )
    if titles:
        ax.set_title(
            "Distribution of Humerothoracic Rotation Rate by Arm, and in "
            "Operated Shoulders by Sex and Arm Dominance"
        )

    # Annotate each pair with a bracket and its t-test p-value
    x_min, x_max = df_long["rate"].min(), df_long["rate"].max()
    x_range = x_max - x_min
    x_bracket = x_max + 0.05 * x_range
    bracket_width = 0.02 * x_range
    for position, comparison in enumerate(comparisons.values()):
        first, second = comparison.values()
        if comparison is arms:
            _, p_value = stats.ttest_rel(first, second)
        else:
            _, p_value = stats.ttest_ind(first, second, equal_var=False)
        y_top, y_bottom = 2 * position, 2 * position + 1
        ax.plot(
            [x_bracket - bracket_width, x_bracket, x_bracket,
             x_bracket - bracket_width],
            [y_top, y_top, y_bottom, y_bottom],
            color="black",
            linewidth=1,
        )
        ax.text(
            x_bracket + 0.01 * x_range,
            (y_top + y_bottom) / 2,
            f"$p = {p_value:.2f}$",
            ha="left",
            va="center",
            fontsize=8,
        )

    plt.savefig(out_path, dpi=dpi, bbox_inches="tight",
                transparent=transparent)
    plt.close(fig)


def plot_heatmap(
    data: list[ParticipantDetails],
    side: Literal["operated", "non_operated"],
    value: Literal["cumulative_motion", "elevation", "poe", "ir_er"],
    motion_type: Literal["humerothoracic", "glenohumeral"],
    out_path: Path,
    fig_size: tuple[float, float] = fig_size,
    palette: str = palette,
    transparent: bool = transparent,
    dpi: int = dpi,
    titles: bool = titles,
    metric: Literal["cumulative_rotation",
                    "rotation_rate",
                    "percent_of_total"] = "cumulative_rotation",
    statistic: Literal["mean", "median"] = "mean",
) -> None:
    """Plot a heatmap of the per-bin summary across all participants.

    Each cell is coloured by the mean or median across participants and
    annotated with "mean (SD)" or "median (IQR)".

    Args:
        data (list[ParticipantDetails]): List of ParticipantDetails objects.
        side: The arm to plot.
        value: The heatmap array to plot.
        motion_type: The type of motion to plot.
        out_path (Path): Path to save the plot.
        fig_size (tuple): Size of the figure.
        palette (str): Color map for the heatmap.
        transparent (bool): Whether to save with a transparent background.
        dpi (int): Resolution of the saved figure.
        titles (bool): Whether to add a title.
        metric: Which heatmap to plot (see HEATMAP_DISPLAY).
        statistic: "mean" (annotated with SD) or "median" (annotated with
            IQR).
    """

    # Prep the data
    stacked_heatmaps = stack_heatmaps(
        data=data,
        side=side,
        value=value,
        motion_type=motion_type,
        metric=metric,
    )
    summary = summarize_heatmap_stack(stacked_heatmaps, statistic)
    scale, unit_label, title_quantity = HEATMAP_DISPLAY[metric]

    # plot the heatmap with the summary statistic and its spread
    root_heatmap = getattr(getattr(data[0], side)[0], motion_type)
    root_heatmap = getattr(root_heatmap, HEATMAP_FIELDS[metric])
    x_min = root_heatmap.poe_range_start
    x_max = root_heatmap.poe_range_end
    y_min = 0
    y_max = root_heatmap.elevation_range_end
    step = root_heatmap.bin_width

    # Bin-edge labels (one more than the number of bins), so both ends of
    # each axis are labelled, e.g. POE runs -180 ... 180, not -180 ... 160
    x_edges = np.arange(x_min, x_max + step, step)
    y_edges = np.arange(y_min, y_max + step, step)

    # Scale values for display
    center_scaled = summary.center / scale
    spread_scaled = summary.spread / scale

    # Create annotation strings: "mean (SD)" or "median (IQR)"
    annotations = np.empty(center_scaled.shape, dtype=object)

    for i in range(center_scaled.shape[0]):
        for j in range(center_scaled.shape[1]):
            annotations[i, j] = (
                f"{center_scaled[i, j]:.1f}\n"
                f"({spread_scaled[i, j]:.1f})"
            )

    # Create heatmap
    fig, ax = plt.subplots(figsize=fig_size)

    sns.heatmap(
        center_scaled,
        annot=annotations,
        annot_kws={"fontsize": 8},
        fmt="",
        cmap=palette,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": f"{statistic.capitalize()} {unit_label}"},
        ax=ax,
    )

    # Place ticks on the cell boundaries (cell i spans i to i + 1)
    ax.set_xticks(np.arange(len(x_edges)))
    ax.set_xticklabels(x_edges)
    ax.set_yticks(np.arange(len(y_edges)))
    ax.set_yticklabels(y_edges)

    ax.invert_yaxis()
    ax.tick_params(axis="x", labelrotation=0)
    ax.set_xlabel("Plane of Elevation (degrees)")
    ax.set_ylabel("Elevation (degrees)")
    plt.tight_layout()
    if titles:
        ax.set_title(
            f"{statistic.capitalize()} ({summary.spread_label}) "
            f"{motion_type.capitalize()} {title_quantity} Observed in RTSA Shoulders "
            f"in Each Range of Elevation and Plane of Elevation"
        )

    plt.savefig(out_path, dpi=dpi, bbox_inches="tight",
                transparent=transparent)


def create_and_save_all_figures(
    data: list[ParticipantDetails],
    fig_size: tuple[float, float] = fig_size,
    palette: str = palette,
    transparent: bool = transparent,
    titles: bool = titles,
    dpi=dpi
):
    """Plot all figures for the statistics pipeline.

    Args:
        data (list[ParticipantDetails]): List of ParticipantDetails objects.
        out_dir (str): Directory to save the plots.
        fig_size (tuple): Size of the figure.
        palette (str): Color palette for the plots.
    """
    plot_raincloud(
        data=data,
        out_path=CUMULATIVE_MOTION_RAINCLOUD_PATH,
        fig_size=fig_size,
        palette=palette,
        transparent=transparent,
        dpi=dpi,
        titles=titles
    )

    plot_rotation_rate_raincloud(
        data=data,
        palette=palette,
        transparent=transparent,
        dpi=dpi,
        titles=titles,
    )

    plot_heatmap(
        data=data,
        side="operated",
        value="cumulative_motion",
        motion_type="humerothoracic",
        out_path=OPERATED_CUMULATIVE_MOTION_HEATMAP_PATH,
        fig_size=fig_size,
        palette=palette,
        transparent=transparent,
        dpi=dpi,
        titles=titles
    )

    plot_heatmap(
        data=data,
        side="operated",
        value="cumulative_motion",
        motion_type="humerothoracic",
        out_path=OPERATED_ROTATION_RATE_HEATMAP_PATH,
        fig_size=fig_size,
        palette=palette,
        transparent=transparent,
        dpi=dpi,
        titles=titles,
        metric="rotation_rate",
    )

    plot_heatmap(
        data=data,
        side="operated",
        value="cumulative_motion",
        motion_type="humerothoracic",
        out_path=OPERATED_PERCENT_OF_TOTAL_HEATMAP_PATH,
        fig_size=fig_size,
        palette=palette,
        transparent=transparent,
        dpi=dpi,
        titles=titles,
        metric="percent_of_total",
        statistic=PERCENT_OF_TOTAL_SUMMARY_STATISTIC,
    )


# -------------------------------------------------------------------
# main() runner to re-plot all figures if this module is run directly
# -------------------------------------------------------------------
def main():
    """Re-plot all figures if this module is run directly."""
    # Load data from pickle
    data = pd.read_pickle(Path(RESULTS_PICKLE_PATH))

    # (Re)build percent-of-total heatmaps, in case the pickle predates them
    data = add_percent_of_total_heatmaps(data)

    # Create and save all figures
    create_and_save_all_figures(data)


if __name__ == "__main__":
    main()
