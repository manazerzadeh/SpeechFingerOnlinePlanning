"""Figure style and plots for SpeechFingerOnlinePlanning version 1 (SFOP1)."""

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import rcParams

import utils

EFFECTOR_TITLES = {"speech": "Speech", "hand": "Right hand"}
EFFECTOR_COLORS = dict(zip(utils.EFFECTOR_ORDER, sns.color_palette("colorblind", 2)))


def set_figure_style(scale="1col"):
    """Set rcParams for publication figures.

    scale: "1col" (7.62 cm wide), "1.5col" (11.6 cm) or "2col" (16.5 cm); height follows the golden ratio.
    """
    widths_cm = {"1col": 7.62, "1.5col": 11.6, "2col": 16.5}
    if scale not in widths_cm:
        raise ValueError("Invalid scale. Choose from '1col', '1.5col', or '2col'.")

    width_in = widths_cm[scale] / 2.54
    golden_ratio = (5**0.5 - 1) / 2
    rcParams["figure.figsize"] = (width_in, width_in * golden_ratio)

    rcParams["font.size"] = 10
    rcParams["axes.titlesize"] = 12
    rcParams["axes.labelsize"] = 9
    rcParams["xtick.labelsize"] = 7
    rcParams["ytick.labelsize"] = 7
    rcParams["legend.fontsize"] = 8
    rcParams["figure.titleweight"] = "bold"

    rcParams["axes.linewidth"] = 0.75
    rcParams["xtick.major.width"] = 0.75
    rcParams["ytick.major.width"] = 0.75

    rcParams["text.usetex"] = False
    rcParams["axes.formatter.use_mathtext"] = True


def add_subpanel_label(ax, label, fontsize=20, position=(-0.1, 1.05)):
    """Add a bold subpanel label (e.g. 'a') to the top-left of `ax`."""
    ax.text(position[0], position[1], label, transform=ax.transAxes,
            fontsize=fontsize, fontweight="bold", va="top", ha="left")


def _relabel_effector_legend(ax, title="Effector"):
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, [EFFECTOR_TITLES.get(l, l) for l in labels], title=title, frameon=False)


def plot_horizon(per_condition, y="ET", ylabel=None, ax=None):
    """`y` against window size, one line per effector (mean +/- SE across subjects)."""
    if ax is None:
        _, ax = plt.subplots()
    sns.pointplot(
        data=per_condition, x="windowSize", y=y, order=utils.WINDOW_SIZES,
        hue="effector_name", hue_order=utils.EFFECTOR_ORDER, palette=EFFECTOR_COLORS,
        dodge=0.2, errorbar="se", ax=ax,
    )
    _relabel_effector_legend(ax)
    ax.set(xlabel="Window size (digits visible)", ylabel=ylabel or y)
    sns.despine(ax=ax, trim=True)
    return ax


def plot_blocks(trials, y="ET", ylabel=None, ax=None):
    """Median `y` of correct trials across blocks, one line per effector (mean +/- SE across subjects)."""
    if ax is None:
        _, ax = plt.subplots()
    per_block = (utils.correct_trials(trials)
                 .groupby(["SubNum", "BN", "effector_name"], observed=True)[y].median().reset_index())
    sns.pointplot(
        data=per_block, x="BN", y=y,
        hue="effector_name", hue_order=utils.EFFECTOR_ORDER, palette=EFFECTOR_COLORS,
        dodge=0.2, errorbar="se", ax=ax,
    )
    _relabel_effector_legend(ax)
    ax.set(xlabel="Block", ylabel=ylabel or y)
    sns.despine(ax=ax, trim=True)
    return ax


def plot_by_position(per_position, y="IOI", ylabel=None):
    """`y` across sequence positions, one line per window size, one panel per effector."""
    per_position = per_position.assign(windowSize=per_position["windowSize"].astype(str))
    g = sns.catplot(
        data=per_position, kind="point", x="N", y=y,
        hue="windowSize", hue_order=[str(w) for w in utils.WINDOW_SIZES], palette="viridis",
        col="effector_name", col_order=utils.EFFECTOR_ORDER,
        errorbar="se", height=3.5, aspect=1.1,
    )
    g.set_axis_labels("Position", ylabel or y)
    for ax, eff in zip(g.axes.flat, utils.EFFECTOR_ORDER):
        ax.set_title(EFFECTOR_TITLES[eff])
    g.legend.set_title("Window size")
    return g
