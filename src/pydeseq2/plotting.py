"""Plots of the fitted model."""

from collections.abc import Sequence
from typing import Literal

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.axes import Axes


def make_scatter(
    disps: list,
    legend_labels: list,
    x_val: np.ndarray,
    log: bool = True,
    save_path: str | None = None,
    ax: Axes | None = None,
    **kwargs,
) -> None:
    """
    Create a scatter plot using matplotlib.

    Used in :meth:`pydeseq2.dds.DeseqDataSet.plot_dispersions()`.

    Parameters
    ----------
    disps
        List of ndarrays to plot.
    legend_labels
        List of strings that correspond to plotted targets values for legend.
    x_val
        1D array to plot (example: ``dds.varm['_normed_means']``).
    log
        Whether or not to log scale features and targets axes.
    save_path
        The path where to save the plot.
        If left None, the plot won't be saved.
    ax
        The axes to plot on.
        If left None, a new figure is created and shown.
    **kwargs
        Matplotlib keyword arguments for the scatter plot.
    """
    # Adding more colors if plotting more than 3 traces
    if len(disps) == 3:
        colors = "kbr"
    else:
        colors = "kbrcmyg"

    # Standardizing font; init plot
    plt.rcParams.update({"font.size": 10})
    show = ax is None
    if ax is None:
        _, ax = plt.subplots(dpi=600, layout="tight")

    # log scale axes
    if log is True:
        ax.set_yscale("log")
        ax.set_xscale("log")

    # scale axes according to data spread
    ax.set_adjustable("datalim")

    # Set default alpha and s parameters, if not already specified
    kwargs.setdefault("alpha", 0.5)
    kwargs.setdefault("s", 0.6)

    # create scatter plot per trace
    for disp, color in list(zip(disps, colors, strict=False)):
        ax.scatter(x=x_val, y=disp, c=color, **kwargs)

    # label legend + axes
    ax.legend(legend_labels, loc="best")
    ax.set_xlabel("mean of normalized counts")
    ax.set_ylabel("dispersion")
    if save_path is not None:
        ax.figure.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()


def make_MA_plot(
    results_df: pd.DataFrame,
    padj_thresh: float = 0.05,
    log: bool = True,
    save_path: str | None = None,
    lfc_null: float = 0,
    alt_hypothesis: Literal["greaterAbs", "lessAbs", "greater", "less"] | None = None,
    ax: Axes | None = None,
    **kwargs,
) -> None:
    """
    Create an log ratio (M)-average (A) plot using matplotlib.

    Useful for looking at log fold-change versus mean expression between two groups/samples/etc.
    Uses matplotlib to emulate the ``make_MA()`` function in DESeq2 in R.

    Parameters
    ----------
    results_df
        Resultant dataframe after running DeseqStats() and .summary().
    padj_thresh
        P-value threshold to subset scatterplot colors on.
    log
        Whether or not to log scale features and targets axes.
    save_path
        The path where to save the plot.
        If left None, the plot won't be saved.
    lfc_null
        The (log2) log fold change under the null hypothesis.
    alt_hypothesis
        The alternative hypothesis for computing wald p-values.
    ax
        The axes to plot on.
        If left None, a new figure is created.
    **kwargs
        Matplotlib keyword arguments for the scatter plot.
    """
    colors = results_df["padj"].apply(lambda x: "darkred" if x < padj_thresh else "gray")

    if ax is None:
        _, ax = plt.subplots(dpi=600, layout="tight")

    # Set default alpha and s parameters, if not already specified
    kwargs.setdefault("alpha", 0.5)
    kwargs.setdefault("s", 0.2)

    ax.scatter(
        x=results_df["baseMean"],
        y=results_df["log2FoldChange"],
        c=colors,
        **kwargs,
    )

    ax.set_adjustable("datalim")

    if log is True:
        ax.set_xscale("log")

    ax.set_xlabel("mean of normalized counts")
    ax.set_ylabel("log2 fold change")

    ax.axhline(lfc_null, color="red", alpha=0.5, linestyle="--", zorder=3)
    if alt_hypothesis and alt_hypothesis in ["greaterAbs", "lessAbs"]:
        ax.axhline(-lfc_null, color="red", alpha=0.5, linestyle="--", zorder=3)

    if save_path is not None:
        ax.figure.savefig(save_path, bbox_inches="tight")


def make_rle_plot(
    counts: np.ndarray,
    sample_names: Sequence[str],
    save_path: str | None = None,
    ax: Axes | None = None,
    **kwargs,
) -> None:
    """
    Create a relative log expression (RLE) plot using matplotlib.

    Used in :meth:`pydeseq2.dds.DeseqDataSet.plot_rle()`.

    Parameters
    ----------
    counts
        Counts, one row per sample and one column per gene.
    sample_names
        Names of the samples, used as labels of the x axis.
    save_path
        The path where to save the plot.
        If left None, the plot won't be saved.
    ax
        The axes to plot on.
        If left None, a new figure is created and shown.
    **kwargs
        Matplotlib keyword arguments for the box plot.
    """
    log_counts = np.log2(counts + 1)
    rle = log_counts - np.median(log_counts, axis=0)

    show = ax is None
    if ax is None:
        _, ax = plt.subplots(dpi=600, layout="tight")

    kwargs.setdefault("showfliers", False)
    ax.boxplot(rle.T, tick_labels=sample_names, **kwargs)
    ax.tick_params(axis="x", labelrotation=90)
    ax.axhline(0, color="red", alpha=0.5, linestyle="--", zorder=3)

    ax.set_xlabel("sample")
    ax.set_ylabel("relative log expression")
    if save_path is not None:
        ax.figure.savefig(save_path, bbox_inches="tight")
    if show:
        plt.show()


def make_counts_plot(
    counts: np.ndarray,
    groups: pd.Categorical | np.ndarray,
    title: str,
    xlabel: str,
    ylabel: str,
    log: bool = True,
    ax: Axes | None = None,
    **kwargs,
) -> Axes:
    """
    Plot the counts of one gene by group, or against a numeric variable.

    Used in :meth:`pydeseq2.dds.DeseqDataSet.plot_counts()`.

    Parameters
    ----------
    counts
        Counts of the gene, one per sample.
    groups
        Group of each sample (categorical), or a numeric variable.
    title
        Title of the plot.
    xlabel
        Label of the x axis.
    ylabel
        Label of the y axis.
    log
        Whether to log scale the y axis.
    ax
        The axes to plot on.
        If left None, a new figure is created.
    **kwargs
        Matplotlib keyword arguments for the scatter plot.

    Returns
    -------
    The axes.
    """
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    kwargs.setdefault("color", "black")
    kwargs.setdefault("alpha", 0.7)
    kwargs.setdefault("s", 20)
    if isinstance(groups, pd.Categorical):
        # an unfilled box plot of each group, with whiskers over the range of the data
        ax.boxplot(
            [counts[groups.codes == i] for i in range(len(groups.categories))],
            positions=range(len(groups.categories)),
            whis=(0, 100),
            widths=0.4,
            showfliers=False,
            boxprops={"color": "0.5"},
            whiskerprops={"color": "0.5"},
            capprops={"color": "0.5"},
            medianprops={"color": "0.3"},
        )
        # small horizontal jitter, the same at each call
        jitter = np.random.default_rng(0).uniform(-0.08, 0.08, len(counts))
        ax.scatter(groups.codes + jitter, counts, zorder=3, **kwargs)
        ax.set_xticks(range(len(groups.categories)), groups.categories)
        ax.set_xlim(-0.5, len(groups.categories) - 0.5)
    else:
        ax.scatter(groups, counts, **kwargs)
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax


def make_outlier_ecdf_plot(
    values: np.ndarray,
    info: pd.DataFrame,
    cutoff: float,
    xlabel: str,
    floor: float,
    xmin: float,
    ylim: tuple[float, float] = (0.95, 1.0),
    labels: bool = True,
    subtitle: str | None = None,
    ax: Axes | None = None,
) -> Axes:
    """
    Plot the ECDF across genes of an outlier measure, with one line per sample, zoomed in on the upper tail.

    Used in :meth:`pydeseq2.dds.DeseqDataSet.plot_outlier_ecdf()`.

    Parameters
    ----------
    values
        Values of the measure (samples x genes), NaN for no value.
    info
        One row per sample, with the boolean column ``labeled``, as returned by
        :func:`pydeseq2.outliers.outlier_tail_quantiles`.
    cutoff
        Cutoff drawn as a dashed line.
    xlabel
        Label of the x axis.
    floor
        Values below are shown at ``floor``.
    xmin
        Lower limit of the x axis.
    ylim
        Range of the ECDF shown.
    labels
        Whether to write the names of the labeled samples at the bottom right, in the color of their line.
        Otherwise, a legend is shown.
    subtitle
        Text shown as the title of the axes.
    ax
        The axes to plot on.
        If left None, a new figure is created.

    Returns
    -------
    The axes.
    """
    if ax is None:
        _, ax = plt.subplots(layout="constrained")
    values = np.maximum(values, floor)
    labeled = np.flatnonzero(info["labeled"].to_numpy())
    colors = plt.get_cmap("tab10")

    def ecdf(i):
        v = np.sort(values[i][~np.isnan(values[i])])
        return v, np.arange(1, len(v) + 1) / len(v)

    for i in np.flatnonzero(~info["labeled"].to_numpy()):
        ax.step(*ecdf(i), where="post", color="0.75", lw=0.8)
    for j, i in enumerate(labeled):
        ax.step(*ecdf(i), where="post", color=colors(j % 10), lw=1.2, label=info.index[int(i)])
    ax.axvline(cutoff, color="black", linestyle="--", lw=0.8)

    # the x axis ends past the 99.9th percentile of the labeled samples (not the maximum, as a single extreme value
    # would stretch the axis)
    shown = labeled if len(labeled) else np.arange(len(values))
    with np.errstate(invalid="ignore"):
        tail = np.nanquantile(values[shown], 0.999, axis=1)
    ax.set_xscale("log")
    ax.set_xlim(xmin, max(1.1 * np.nanmax(tail, initial=floor), 10 * xmin))
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("ECDF")
    if subtitle:
        ax.set_title(subtitle, fontsize="medium")

    if len(labeled) and labels:
        # names at the bottom right, in the color of their line, with the sample with the most values beyond the
        # cutoff at the bottom
        at_cutoff = [np.nanmean(values[i][~np.isnan(values[i])] <= cutoff) for i in labeled]
        order = np.lexsort((-info["log_z_score"].to_numpy()[labeled], np.asarray(at_cutoff)))
        for rank, j in enumerate(order):
            ax.text(
                0.97,
                0.04 + 0.06 * rank,
                info.index[labeled[j]],
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize="small",
                color=colors(j % 10),
            )
    elif len(labeled):
        ax.legend(loc="lower right", fontsize="small")
    return ax


def make_outlier_gene_plot(
    data: pd.DataFrame,
    k: float,
    title: str,
    facet_by: str | None = None,
    ax: Axes | None = None,
) -> Axes | np.ndarray:
    """
    Plot the counts of one gene with a robust center and band for each group of samples.

    Used in :meth:`pydeseq2.dds.DeseqDataSet.plot_outlier_gene()`.

    Parameters
    ----------
    data
        One row per sample, as returned by :func:`pydeseq2.outliers.robust_gene_fit`. If it has a column ``bin``, there
        is one panel per bin.
    k
        Half-width of the band, in scales.
    title
        Title of the plot.
    facet_by
        Name of the variable of the bins, if any.
    ax
        The axes to plot on, if there are no bins.
        If left None, a new figure is created.

    Returns
    -------
    The axes, or an array of axes, one per bin.
    """
    panels = list(data.groupby("bin", observed=True)) if "bin" in data else [(None, data)]
    if ax is None:
        widths = [len(d) + d["group"].nunique() for _, d in panels]
        fig, axes = plt.subplots(
            1,
            len(panels),
            sharey=True,
            squeeze=False,
            width_ratios=widths,
            layout="constrained",
            figsize=(min(max(6.4, 0.2 * sum(widths) + 1), 16), 4.8),
        )
        axes = axes[0]
    elif len(panels) > 1:
        raise ValueError("ax can only be given without facet_by, as there is one panel per bin.")
    else:
        axes, fig = np.array([ax]), ax.figure

    all_groups = list(pd.Categorical(data["group"]).categories)
    markers = ["o", "^", "s", "D", "v", "P", "X", "*"]
    for a, (bin_label, d) in zip(axes, panels, strict=True):
        # position of each sample in its panel, with a gap between the groups present in the panel
        x = np.arange(len(d)) + pd.Categorical(d["group"]).remove_unused_categories().codes
        ticks, tick_labels = [], []
        for group, rows in d.groupby("group", observed=True):
            gx = x[(d["group"] == group).to_numpy()]
            center, scale = rows["center"].mean(), rows["scale"].mean()
            a.fill_between([gx.min() - 0.5, gx.max() + 0.5], center - k * scale, center + k * scale, color="0.88", lw=0)
            a.hlines(center, gx.min() - 0.5, gx.max() + 0.5, color="black", lw=1)
            ticks.append(gx.mean())
            tick_labels.append(str(group))
        # the shape of a point shows its group, the color whether it is an outlier
        outlier = d["outlier"].to_numpy()
        colors = np.where(outlier, "firebrick", "black")
        for code in np.unique(group_codes := pd.Categorical(d["group"], categories=all_groups).codes):
            in_group = group_codes == code
            a.scatter(
                x[in_group], d["y"][in_group], c=colors[in_group], marker=markers[code % len(markers)], s=24, zorder=3
            )
        for xi, (sample, row) in zip(x[outlier], d[outlier].iterrows(), strict=True):
            a.annotate(
                f"{sample} ({row['normalized_count']:,.0f})",
                (xi, row["y"]),
                xytext=(0, 6),
                textcoords="offset points",
                ha="center",
                fontsize="small",
                color="firebrick",
            )
        a.set_xticks(ticks, tick_labels, rotation=90 if len(ticks) > 4 else 0)
        a.set_xlim(-1, x.max() + 1)
        if bin_label is not None:
            a.set_title(str(bin_label), fontsize="medium")

    # the y axis is on the log2(normalized count + 1) scale, labeled in normalized counts: 0, 1, 3, 10, 30, ...
    # the band is cut at a count of 0, below which there is nothing to see
    lo = max(min(data["y"].min(), (data["center"] - k * data["scale"]).min()), 0)
    hi = max(data["y"].max(), (data["center"] + k * data["scale"]).max())
    breaks = np.array([0, *(c * 10.0**e for e in range(10) for c in (1, 3))])
    breaks = breaks[(np.log2(breaks + 1) >= lo - 0.5) & (np.log2(breaks + 1) <= hi + 0.5)]
    if 0 in breaks:
        breaks = breaks[breaks != 1]  # 0 and 1 would overlap
    axes[0].set_yticks(np.log2(breaks + 1), [f"{b:,.0f}" for b in breaks])
    pad = 0.12 * (hi - lo)
    axes[0].set_ylim(lo - pad, hi + pad)
    axes[0].set_ylabel("normalized count (log scale)")
    fig.suptitle(title)
    note = f"line: robust center, band: ± {k:g} robust SDs, red: outlier, labeled with its normalized count"
    if facet_by is not None:
        note = (
            f"samples in quantile bins of {facet_by}. Approximate line and band: mean of the fits of the samples "
            f"of the group in the bin\n{note}, flagged by the fit of the sample, not the band"
        )
    fig.supxlabel(note, fontsize="small", color="0.3")
    return axes[0] if len(axes) == 1 else axes
