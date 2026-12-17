"""Figure style and plots for SpeechFingerOnlinePlanning version 1 (SFOP1)."""

import matplotlib.pyplot as plt
import numpy as np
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
    """Median `y` of correct trials in each subject's 1st, 2nd, ... test block of each effector,
    one line per effector (mean +/- SE across subjects). Blocks alternate between effectors and
    half of the subjects start with each, so block numbers are counted within each effector."""
    if ax is None:
        _, ax = plt.subplots()
    per_block = (utils.correct_trials(trials)
                 .groupby(["SubNum", "effectorBlock", "effector_name"], observed=True)[y].median().reset_index())
    sns.pointplot(
        data=per_block, x="effectorBlock", y=y,
        hue="effector_name", hue_order=utils.EFFECTOR_ORDER, palette=EFFECTOR_COLORS,
        dodge=0.2, errorbar="se", ax=ax,
    )
    _relabel_effector_legend(ax)
    ax.set(xlabel="Test block of the effector", ylabel=ylabel or y)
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


def plot_horizon_fit(per_condition, fits, y="MT", ylabel=None, ax=None):
    """Data and fitted exponential against window size, one colour per effector.

    Points: mean +/- SE across subjects of each subject's median `y`. Line: mean across subjects
    of each subject's fitted curve (`utils.effective_horizon`). Triangles on the x axis: mean
    effective horizon. The x axis is linear in window size, so 8 sits three steps after 5.
    """
    if ax is None:
        _, ax = plt.subplots()
    w_grid = np.linspace(1, max(utils.WINDOW_SIZES), 200)
    for i, eff in enumerate(utils.EFFECTOR_ORDER):
        color = EFFECTOR_COLORS[eff]
        data = per_condition[per_condition["effector_name"] == eff]
        summary = data.groupby("windowSize")[y].agg(["mean", "sem"])
        offset = (i - 0.5) * 0.1
        ax.errorbar(summary.index + offset, summary["mean"], yerr=summary["sem"], fmt="o", color=color,
                    capsize=0, label=EFFECTOR_TITLES[eff])
        f = fits[(fits["effector_name"] == eff)].dropna(subset=["tau"])
        curves = np.array([utils.horizon_curve(w_grid, r.asymptote, r.benefit, r.tau) for r in f.itertuples()])
        ax.plot(w_grid, curves.mean(axis=0), color=color)
        ax.plot(f["effectiveHorizon"].mean(), 0, marker="^", color=color, markersize=8,
                transform=ax.get_xaxis_transform(), clip_on=False)
    ax.set_xticks(utils.WINDOW_SIZES)
    ax.set(xlabel="Window size (digits visible)", ylabel=ylabel or y)
    ax.legend(title="Effector", frameon=False)
    sns.despine(ax=ax, trim=True)
    return ax


def plot_paired_parameters(fits, params, labels=None):
    """One panel per fitted parameter: each subject's speech and hand values joined by a line,
    with the mean +/- SE of each effector."""
    labels = labels or params
    fig, axes = plt.subplots(1, len(params), figsize=(2.6 * len(params), 3.2))
    for ax, param, label in zip(np.atleast_1d(axes), params, labels):
        wide = fits.pivot(index="SubNum", columns="effector_name", values=param)[utils.EFFECTOR_ORDER]
        for _, row in wide.iterrows():
            ax.plot([0, 1], row.to_numpy(), color="gray", alpha=0.5, lw=1)
        for x, eff in enumerate(utils.EFFECTOR_ORDER):
            ax.errorbar(x, wide[eff].mean(), yerr=wide[eff].sem(), fmt="o", color=EFFECTOR_COLORS[eff],
                        markersize=8, capsize=0, zorder=3)
        ax.set(xticks=[0, 1], xticklabels=[EFFECTOR_TITLES[e] for e in utils.EFFECTOR_ORDER],
               xlim=(-0.4, 1.4), ylabel=label)
        sns.despine(ax=ax, trim=True)
    fig.tight_layout()
    return fig


def plot_effector_scatter(fits, params, labels=None, identity=()):
    """One panel per fitted parameter: each subject's hand value (x) against their speech value (y),
    marked with the subject number, with the least-squares line and Pearson r in the title.
    Parameters listed in `identity` get the line speech = hand."""
    labels = labels or params
    fig, axes = plt.subplots(1, len(params), figsize=(3.4 * len(params), 3.4))
    for ax, param, label in zip(np.atleast_1d(axes), params, labels):
        wide = fits.pivot(index="SubNum", columns="effector_name", values=param).dropna()
        x, y = wide["hand"].to_numpy(), wide["speech"].to_numpy()
        ax.scatter(x, y, color="black", s=30, zorder=3)
        for sub, xi, yi in zip(wide.index, x, y):
            ax.annotate(str(sub), (xi, yi), xytext=(4, 4), textcoords="offset points", fontsize=9)
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.array([x.min(), x.max()])
        ax.plot(xs, intercept + slope * xs, color="gray", lw=1)
        if param in identity:
            lims = [min(x.min(), y.min()), max(x.max(), y.max())]
            ax.plot(lims, lims, ls="--", color="lightgray", lw=1, zorder=0)
        r = np.corrcoef(x, y)[0, 1]
        ax.set(xlabel=f"Hand: {label}", ylabel=f"Speech: {label}", title=f"r = {r:.2f} (n = {len(wide)})")
        sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_recovery(recovery, params=utils.HORIZON_PARAMS, labels=None, pad=0.15, full_range=False):
    """True (x) against recovered (y) values, one row per effector and one column per parameter.

    Both axes have the same limits (the range of true values, widened by `pad` of it on each side,
    not below 0)
    and the same scale. Dashed line: recovered = true; solid line: least-squares line of recovered on
    true, with its slope, intercept and Pearson r. Recovered values outside the limits are drawn on
    the edge as open triangles and counted. With `full_range`, the limits cover all true and recovered
    values instead, so every point is shown."""
    labels = labels or params
    effectors = [e for e in utils.EFFECTOR_ORDER if e in set(recovery["effector_name"])]
    fig, axes = plt.subplots(len(effectors), len(params), figsize=(3.3 * len(params), 3.4 * len(effectors)),
                             squeeze=False)
    for row, eff in zip(axes, effectors):
        df = recovery[recovery["effector_name"] == eff]
        for ax, param, label in zip(row, params, labels):
            ok = df[[f"true_{param}", param]].dropna()
            x, y = ok[f"true_{param}"].to_numpy(), ok[param].to_numpy()
            span = x.max() - x.min()
            if full_range:
                lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
                lo, hi = max(lo - 0.03 * (hi - lo), 0), hi + 0.03 * (hi - lo)
            else:
                lo, hi = max(x.min() - pad * span, 0), x.max() + pad * span
            inside = (y >= lo) & (y <= hi)
            ax.scatter(x[inside], y[inside], s=6, alpha=0.3, color=EFFECTOR_COLORS[eff], linewidths=0)
            ax.scatter(x[~inside], np.clip(y[~inside], lo, hi), s=14, marker="^", facecolors="none",
                       edgecolors="gray", linewidths=0.6)
            ax.plot([lo, hi], [lo, hi], color="gray", lw=1, ls="--")
            slope, intercept = np.polyfit(x, y, 1)
            ax.plot([lo, hi], [intercept + slope * lo, intercept + slope * hi], color="black", lw=1.2)
            r = np.corrcoef(x, y)[0, 1]
            text = f"r = {r:.2f}\nslope = {slope:.2f}\nintercept = {intercept:.3g}"
            if (~inside).any():
                text += f"\n{(~inside).sum()} off axis"
            ax.text(0.03, 0.97, text, transform=ax.transAxes, va="top", ha="left", fontsize=8)
            ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"True {label}", ylabel=f"Recovered {label}",
                   title=EFFECTOR_TITLES[eff])
            ax.set_aspect("equal")
            ax.title.set_fontsize(10)
            sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_parameter_correlations(matrices, title=None):
    """Heatmap of a parameter correlation matrix per effector (as `utils.recovered_correlations` returns)."""
    effectors = [e for e in utils.EFFECTOR_ORDER if e in matrices.index.get_level_values(0)]
    fig, axes = plt.subplots(1, len(effectors), figsize=(3.6 * len(effectors), 3.0), squeeze=False)
    for ax, eff in zip(axes[0], effectors):
        sns.heatmap(matrices.loc[eff], vmin=-1, vmax=1, cmap="RdBu_r", annot=True, fmt=".2f",
                    square=True, cbar=False, ax=ax)
        ax.set(title=EFFECTOR_TITLES[eff], xlabel="", ylabel="")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_null_correlations(null, observed=None, xlabel="r"):
    """Histogram per effector of correlations expected by chance (`utils.small_sample_correlations`),
    with the observed value as a vertical line when `observed` (effector -> r) is given."""
    effectors = [e for e in utils.EFFECTOR_ORDER if e in set(null["effector_name"])]
    fig, axes = plt.subplots(1, len(effectors), figsize=(3.4 * len(effectors), 2.8), squeeze=False, sharey=True)
    for ax, eff in zip(axes[0], effectors):
        r = null.loc[null["effector_name"] == eff, "r"]
        ax.hist(r, bins=np.linspace(-1, 1, 41), color=EFFECTOR_COLORS[eff], alpha=0.7)
        if observed is not None and eff in observed:
            ax.axvline(observed[eff], color="black", lw=1.5)
            p = (r.abs() >= abs(observed[eff])).mean()
            ax.set_title(f"{EFFECTOR_TITLES[eff]}: observed r = {observed[eff]:.2f}, P(|r| ≥ obs) = {p:.3f}",
                         fontsize=9)
        else:
            ax.set_title(EFFECTOR_TITLES[eff])
        ax.set(xlabel=xlabel, ylabel="Simulated experiments")
        sns.despine(ax=ax)
    fig.tight_layout()
    return fig
