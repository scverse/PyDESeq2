"""Diagnostics of count outliers, as in DESeq2 (>= 1.55.17).

Robust residuals, the number of outlier counts of each sample, and the data of the plots
:meth:`plot_outlier_ecdf() <pydeseq2.dds.DeseqDataSet.plot_outlier_ecdf>` and
:meth:`plot_outlier_gene() <pydeseq2.dds.DeseqDataSet.plot_outlier_gene>`.
These functions are used by the methods of :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>` of the same names.
Arrays are samples x genes, as the counts of a :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>`.
"""

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import f  # type: ignore
from scipy.stats import median_abs_deviation  # type: ignore

from pydeseq2._logging import logger
from pydeseq2.cooks import asymptotic_dispersion
from pydeseq2.cooks import cooks_eligible
from pydeseq2.cooks import huber_regression

if TYPE_CHECKING:
    from pydeseq2.dds import DeseqDataSet


def robust_residuals(
    normed_counts: np.ndarray, design_matrix: np.ndarray, alpha0: float, min_count: float = 5.0, k: float = 1.345
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Robust Pearson residuals of the log counts.

    The residuals of :math:`y = \log_2(\textrm{normalized count} + 1)` from a Huber M-estimator regression on the
    design matrix (see :func:`huber_regression() <pydeseq2.cooks.huber_regression>`), divided by the approximate
    standard deviation of :math:`y`, :math:`\sqrt{1/\mu + \alpha_0} / \log 2`, with :math:`\mu` the back-transformed
    fit. Residuals are NaN where :math:`\mu` is below ``min_count``, as the log of small counts is discrete.

    Parameters
    ----------
    normed_counts
        Normalized counts of genes with a non-zero count (samples x genes).
    design_matrix
        Design matrix (samples x coefficients).
    alpha0
        Dispersion of a typical gene at high counts, see
        :func:`asymptotic_dispersion() <pydeseq2.cooks.asymptotic_dispersion>`.
    min_count
        Minimum fitted normalized count of a residual.
    k
        Tuning constant of the Huber weights.

    Returns
    -------
    y
        Log2 normalized counts plus one.
    fitted
        Robust fit of ``y``.
    residuals
        Robust Pearson residuals.
    """
    y = np.log2(normed_counts + 1)
    fitted, scale = huber_regression(y, np.asarray(design_matrix, dtype=float), alpha0, k=k)
    residuals = (y - fitted) / scale
    residuals[2**fitted - 1 < min_count] = np.nan
    return y, fitted, residuals


def pca_robust_residuals(residuals: np.ndarray, n: int = 4) -> tuple[np.ndarray, np.ndarray]:
    r"""Principal component analysis of the samples, on the robust Pearson residuals.

    The fits include the effect of the design, so the residuals show the variation that the design does not explain.
    Samples with many outlier counts are expected to separate from the others. NaN residuals are set to zero, and the
    residuals are clipped at :math:`\pm\sqrt{m}` for :math:`m` samples, so that a few extreme counts do not dominate.

    Parameters
    ----------
    residuals
        Robust Pearson residuals (samples x genes).
    n
        Number of principal components.

    Returns
    -------
    components
        The first ``n`` principal components (samples x components).
    fraction_variance
        Fraction of the variance explained by each of these components.
    """
    r = residuals[:, ~np.isnan(residuals).all(axis=0)]
    bound = np.sqrt(r.shape[0])
    r = np.clip(np.nan_to_num(r), -bound, bound)
    r = r - r.mean(axis=0)
    u, s, _ = np.linalg.svd(r, full_matrices=False)
    n = min(n, len(s))
    return u[:, :n] * s[:n], (s**2 / (s**2).sum())[:n]


def sample_groups(obs: pd.DataFrame, intgroup: list[str]) -> pd.Categorical:
    """Group of each sample, the combination of the levels of the variables ``intgroup``, joined by " : ".

    The groups are ordered by the levels of the variables (their categories if categorical, otherwise sorted).
    """
    factors = [pd.Categorical(obs[v]) for v in intgroup]
    labels: list[object] = [" : ".join(map(str, levels)) for levels in zip(*factors, strict=True)]
    order = [" : ".join(map(str, levels)) for levels in itertools.product(*(x.categories for x in factors))]
    present = set(labels)
    return pd.Categorical(labels, categories=[g for g in order if g in present])


@dataclass(repr=False)
class OutlierSummary:
    """Summary of the count outliers of a dataset, returned by :func:`detect_outliers`.

    Printing it shows the number of genes with an outlier, and the samples with the most outliers.
    """

    #: Threshold on Cook's distance (NaN if Cook's distances are not available).
    cooks_cutoff: float
    #: Number of genes with an outlier, in a sample eligible for flagging (their p-values are set to NaN).
    n_outlier_rows: int
    #: Number of genes with a non-zero count.
    n_tested_rows: int
    #: Number of genes with a Cook's distance above the cutoff in any sample, eligible or not.
    n_large_cooks_rows: int
    #: Table with one row per sample, giving the variables of the design, whether the sample is eligible for flagging,
    #: and the number of genes in which the sample has an outlier, in total and split into counts above (large) and
    #: below (drop-out) the fit, by Cook's distance (``cooks_*``, NA for samples which are not eligible) and by the
    #: robust residuals (``robust_*``, if :meth:`add_robust_residuals()
    #: <pydeseq2.dds.DeseqDataSet.add_robust_residuals>` was run, with ``robust_tested``, the number of genes with a
    #: residual).
    per_sample: pd.DataFrame
    #: Threshold on the absolute robust residuals (``None`` if robust residuals are not available).
    robust_cutoff: float | None = None
    #: Number of genes with a robust residual beyond the cutoff in any sample.
    n_robust_outlier_rows: int = 0
    #: Number of genes with a robust residual in any sample.
    n_robust_tested_rows: int = 0

    @property
    def frac_outlier_rows(self) -> float:
        """Fraction of the genes with a non-zero count which have an outlier."""
        return self.n_outlier_rows / self.n_tested_rows if self.n_tested_rows else 0.0

    @property
    def frac_large_cooks_rows(self) -> float:
        """Fraction of the genes with a non-zero count with a Cook's distance above the cutoff in any sample."""
        return self.n_large_cooks_rows / self.n_tested_rows if self.n_tested_rows else 0.0

    @property
    def _has_cooks(self) -> bool:
        return not np.isnan(self.cooks_cutoff) and bool(self.per_sample["cooks_total"].notna().any())

    @property
    def _has_robust(self) -> bool:
        return self.robust_cutoff is not None

    def top_samples(self, n: int | None = None) -> pd.DataFrame:
        """Return the samples with the most genes with an outlier.

        Parameters
        ----------
        n
            Number of samples to return for each of Cook's distance and the robust residuals, the samples with the
            most genes with an outlier. A sample can be among the top ``n`` for both, so up to ``2 * n`` samples are
            returned. If ``None``, all samples are returned.

        Returns
        -------
        The rows of :attr:`per_sample` of these samples, ordered by the number of genes with an outlier by Cook's
        distance (or if not available, by the robust residuals).
        """
        ps = self.per_sample
        cooks = ps["cooks_total"].fillna(0).to_numpy(dtype=float) if self._has_cooks else np.zeros(len(ps))
        robust = ps["robust_total"].to_numpy(dtype=float) if self._has_robust else np.zeros(len(ps))
        by_cooks = np.lexsort((-robust, -cooks))
        by_robust = np.lexsort((-cooks, -robust))
        order = by_cooks if self._has_cooks or not self._has_robust else by_robust
        if n is not None:
            keep = set(by_cooks[:n]) if self._has_cooks else set()
            if self._has_robust:
                keep |= set(by_robust[:n])
            order = np.array([i for i in order if i in keep], dtype=int)
        return ps.iloc[order]

    def to_string(self, n: int = 5) -> str:
        """Return the summary of the outliers as text.

        Parameters
        ----------
        n
            Number of samples shown for each measure, those with the most outliers (see :meth:`top_samples`).

        Returns
        -------
        The summary.
        """
        lines = ["DESeq outlier summary", ""]
        cutoff = f"{self.cooks_cutoff:.3g}"
        if np.isnan(self.cooks_cutoff):
            lines.append("Cook's distances not available")
        elif self._has_cooks:
            lines.append(
                f"Cook's distance cutoff {cutoff}: {self.n_outlier_rows} of {self.n_tested_rows} genes "
                f"({100 * self.frac_outlier_rows:.1f}%) have an outlier count"
            )
        else:
            lines += [
                f"Cook's distance cutoff {cutoff}: {self.n_large_cooks_rows} of {self.n_tested_rows} genes "
                f"({100 * self.frac_large_cooks_rows:.1f}%) have a large Cook's distance in some sample,",
                "but no sample can be flagged (each has leverage above 1/3 in the design, e.g. fewer than 3 replicates",
                "per group), so p-values are not set to NaN."
                + ("" if self._has_robust else " Run add_robust_residuals() for more detail."),
            ]
        ps = self.per_sample
        if self._has_robust:
            lines.append(
                f"Robust residuals beyond +/-{self.robust_cutoff:g}: {int(ps['robust_large'].sum())} large counts and "
                f"{int(ps['robust_dropout'].sum())} drop-outs, in {self.n_robust_outlier_rows} of "
                f"{self.n_robust_tested_rows} genes"
            )
        if not self._has_cooks and not self._has_robust:
            return "\n".join(lines)

        top = self.top_samples(n)
        totals = np.zeros(len(top))
        if self._has_cooks:
            totals += top["cooks_total"].fillna(0).to_numpy(dtype=float)
        if self._has_robust:
            totals += top["robust_total"].to_numpy(dtype=float)
        top = top[totals > 0]
        if len(top) == 0:
            return "\n".join([*lines, "", "No outlier counts found"])

        design_vars = [c for c in ps.columns if c != "eligible" and not c.startswith(("cooks_", "robust_"))]
        table = pd.DataFrame({"sample": top.index.astype(str)})
        for v in design_vars[:4]:
            values = top[v]
            text = values.map("{:.3g}".format) if pd.api.types.is_float_dtype(values) else values.astype(str)
            table[v] = text.to_numpy()
        if self._has_cooks:
            table["Cook's distance"] = _count_cells(top, "cooks")
        if self._has_robust:
            table["robust residual"] = _count_cells(top, "robust")

        if n >= len(ps):
            lines += ["", "All samples with outliers"]
        else:
            measures = {
                (True, True): "each of Cook's distance and robust residuals",
                (True, False): "Cook's distance",
                (False, True): "robust residuals",
            }[(self._has_cooks, self._has_robust)]
            lines += ["", f"Top {n} of {len(ps)} samples by {measures} (all samples: top_samples())"]
        lines.append("Number of genes with outliers: total (large counts / drop-outs)")
        widths = {c: max(len(c), table[c].str.len().max()) for c in table.columns}

        def row(values):
            cells = [str(x).ljust(widths[c]) if c == "sample" else str(x).rjust(widths[c]) for c, x in values]
            return ("  " + "  ".join(cells)).rstrip()

        lines.append(row([(c, c) for c in table.columns]))
        lines += [row(list(r.items())) for _, r in table.iterrows()]
        if len(design_vars) > 4:
            lines.append(f"({len(design_vars) - 4} more design variables not shown, see per_sample)")
        return "\n".join(lines)

    def __str__(self) -> str:  # noqa: D105
        return self.to_string()

    __repr__ = __str__


def _count_cells(top: pd.DataFrame, measure: str) -> list[str]:
    """Cells "total (large / drop-out)", with each number padded to a common width so that the columns line up."""
    columns = [top[f"{measure}_{x}"] for x in ("total", "large", "dropout")]
    text = [c.map(lambda x: "NA" if pd.isna(x) else str(int(x))) for c in columns]
    widths = [t.str.len().max() for t in text]
    return [
        "-" if pd.isna(total) else f"{t:>{widths[0]}} ({lg:>{widths[1]}} / {d:>{widths[2]}})"
        for total, t, lg, d in zip(columns[0], *text, strict=True)
    ]


def _design_variables(dds: "DeseqDataSet") -> list[str]:
    """Variables of the design formula which are columns of ``obs``, in their order in the formula."""
    try:
        variables = [v for v in dds.variables if v in dds.obs.columns]
    except ValueError:
        return []
    # ordered by their first occurrence in the formula, which is only used to order columns of the outlier summary
    return sorted(variables, key=lambda v: str(dds.design).find(v))


def detect_outliers(
    dds: "DeseqDataSet", cooks_cutoff: float | None = None, robust_cutoff: float = 3.0
) -> OutlierSummary:
    """Summarize the count outliers identified by Cook's distance and, if available, by the robust residuals.

    Only samples with a leverage of at most 1/3 in the design can be flagged by Cook's distance (for a design with
    groups only, the samples in a group of 3 or more), see :func:`cooks_eligible() <pydeseq2.cooks.cooks_eligible>`.
    Genes with an outlier in such a sample are given a NaN p-value. Counts are not modified.

    Parameters
    ----------
    dds
        A :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>` for which Cook's distances were calculated.
    cooks_cutoff
        Threshold on Cook's distance. Defaults to the 0.99 quantile of the :math:`F(p, m - p)` distribution, with
        :math:`p` coefficients and :math:`m` samples.
    robust_cutoff
        Threshold on the absolute robust residuals, if
        :meth:`add_robust_residuals() <pydeseq2.dds.DeseqDataSet.add_robust_residuals>` was run.

    Returns
    -------
    The summary.
    """
    counts = np.asarray(dds.X, dtype=float)
    tested = dds.var["non_zero"].to_numpy() if "non_zero" in dds.var else counts.sum(axis=0) > 0
    design_matrix = dds.obsm["design_matrix"].to_numpy(dtype=float)
    m, p = design_matrix.shape

    per_sample = dds.obs[_design_variables(dds)].copy()
    per_sample.index = per_sample.index.rename("sample")
    eligible = cooks_eligible(design_matrix) if m > p else np.zeros(m, dtype=bool)
    per_sample["eligible"] = eligible
    for x in ("total", "large", "dropout"):
        per_sample[f"cooks_{x}"] = pd.array([pd.NA] * m, dtype="Int64")

    cutoff, n_outlier, n_large = np.nan, 0, 0
    if "cooks" in dds.layers and m > p:
        cutoff = f.ppf(0.99, p, m - p) if cooks_cutoff is None else cooks_cutoff
        large_cooks = np.nan_to_num(dds.layers["cooks"], nan=-np.inf) > cutoff
        n_large = int(large_cooks.any(axis=0).sum())
        is_out = large_cooks & eligible[:, None]
        n_outlier = int(is_out.any(axis=0).sum())
        per_sample.loc[eligible, "cooks_total"] = is_out[eligible].sum(axis=1)
        if "_mu_LFC" in dds.obsm:
            # direction of the outlier: count above (large count) or below (drop-out) the fitted mean
            mu = np.full(counts.shape, np.nan)
            mu[:, dds.var["non_zero"].to_numpy()] = dds.obsm["_mu_LFC"]
            per_sample.loc[eligible, "cooks_large"] = (is_out & (counts >= mu))[eligible].sum(axis=1)
            per_sample.loc[eligible, "cooks_dropout"] = (is_out & (counts < mu))[eligible].sum(axis=1)

    summary = OutlierSummary(
        cooks_cutoff=float(cutoff),
        n_outlier_rows=n_outlier,
        n_tested_rows=int(tested.sum()),
        n_large_cooks_rows=n_large,
        per_sample=per_sample,
    )
    if "robust_pearson" in dds.layers:
        r = dds.layers["robust_pearson"]
        is_pos = np.nan_to_num(r) > robust_cutoff
        is_neg = np.nan_to_num(r) < -robust_cutoff
        per_sample["robust_total"] = (is_pos | is_neg).sum(axis=1)
        per_sample["robust_large"] = is_pos.sum(axis=1)
        per_sample["robust_dropout"] = is_neg.sum(axis=1)
        per_sample["robust_tested"] = (~np.isnan(r)).sum(axis=1)
        summary.robust_cutoff = robust_cutoff
        summary.n_robust_outlier_rows = int((is_pos | is_neg).any(axis=0).sum())
        summary.n_robust_tested_rows = int((~np.isnan(r)).any(axis=0).sum())
    return summary


def outlier_tail_quantiles(
    dds: "DeseqDataSet",
    kind: Literal["cooks", "robust"] = "cooks",
    prob: float = 0.99,
    n_label: int | None = None,
    z_cutoff: float = 3.0,
    max_label: int = 10,
) -> pd.DataFrame:
    """How heavy the upper tail of Cook's distances, or of the absolute robust residuals, is for each sample.

    The heaviness of the tail of a sample is the ``prob`` quantile of its values across genes. The samples which
    stand out (labeled in :meth:`plot_outlier_ecdf() <pydeseq2.dds.DeseqDataSet.plot_outlier_ecdf>`) are by
    default those for which the log of this quantile is more than ``z_cutoff`` median absolute deviations above the
    median over samples, at most ``max_label`` of them.

    Parameters
    ----------
    dds
        A :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>` for which Cook's distances, or robust residuals, were
        calculated.
    kind
        ``"cooks"`` for Cook's distance, or ``"robust"`` for the absolute robust residuals.
    prob
        Quantile of the values of each sample used to rank samples.
    n_label
        If not ``None``, the number of samples to label, those with the largest quantile.
    z_cutoff
        For the automatic choice of the samples to label, the number of median absolute deviations above the median.
    max_label
        For the automatic choice, the maximum number of samples to label.

    Returns
    -------
    One row per sample, with the columns ``tail_quantile``, ``log_z_score`` (how far the log of the tail quantile is
    above the median over samples, in median absolute deviations) and ``labeled``.
    """
    values, floor = _outlier_values(dds, kind)
    with np.errstate(invalid="ignore"):
        q = np.nanquantile(values, prob, axis=1)
    lq = np.log(np.maximum(q, floor))
    mad = median_abs_deviation(lq, scale="normal")
    z = (lq - np.median(lq)) / mad if mad > 0 else np.zeros(len(lq))
    if n_label is None:
        n_stand_out = int((z > z_cutoff).sum())
        n_label = min(n_stand_out, max_label)
        if n_stand_out > max_label:
            logger.info(
                "plot_outlier_ecdf: labeling capped at %d samples (%d samples have a z-score above %g)",
                max_label,
                n_stand_out,
                z_cutoff,
            )
    labeled = np.zeros(len(z), dtype=bool)
    labeled[np.argsort(-z, kind="stable")[:n_label]] = True
    return pd.DataFrame(
        {"tail_quantile": q, "log_z_score": z, "labeled": labeled}, index=dds.obs_names.rename("sample")
    )


def _outlier_values(dds: "DeseqDataSet", kind: str) -> tuple[np.ndarray, float]:
    """Cook's distances or absolute robust residuals, and the smallest value shown in the ECDF plot."""
    if kind == "cooks":
        if "cooks" not in dds.layers:
            raise KeyError("Cook's distances not found: run deseq2() or calculate_cooks() first.")
        return dds.layers["cooks"], 1e-3
    if kind == "robust":
        if "robust_pearson" not in dds.layers:
            raise KeyError("Robust residuals not found: run add_robust_residuals() first.")
        return np.abs(dds.layers["robust_pearson"]), 1e-2
    raise ValueError(f"kind must be 'cooks' or 'robust', not {kind!r}.")


def robust_gene_fit(
    dds: "DeseqDataSet",
    gene: str | int,
    intgroup: str | list[str] | None = None,
    k: float = 3.0,
    facet_by: str | None = None,
    nbins: int = 4,
) -> pd.DataFrame:
    r"""Robust estimate of the expected value of the counts of one gene in each group of samples.

    The center of each group is a Huber M-estimator of location of :math:`y = \log_2(\textrm{normalized count} + 1)`,
    as in :meth:`add_robust_residuals() <pydeseq2.dds.DeseqDataSet.add_robust_residuals>`, and the scale is the
    approximate standard deviation of :math:`y`, :math:`\sqrt{1/\mu + \alpha_0} / \log 2` (see
    :func:`robust_residuals`). A count is an outlier if it is more than ``k`` scales from the center.

    Parameters
    ----------
    dds
        A :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>` with size factors. If gene-wise dispersions were not
        estimated, :math:`\alpha_0` is zero.
    gene
        Name or index of the gene.
    intgroup
        Variables of ``obs`` that define the groups of samples. Defaults to the categorical variables of the design.
    k
        Number of scales from the center of an outlier.
    facet_by
        Name of a numeric variable of ``obs``, such as a continuous variable of the design. If given, the center and
        scale of each sample are from the robust fit of the design matrix, and the samples are split into ``nbins``
        quantile bins of this variable (in column ``bin``).
    nbins
        Number of quantile bins of ``facet_by``.

    Returns
    -------
    One row per sample, ordered by bin and group, with the columns ``group``, (``bin``), ``normalized_count``, ``y``,
    ``center``, ``scale``, ``deviation`` (``y - center``) and ``outlier``. ``y``, ``center`` and ``deviation`` are on
    the :math:`\log_2(\textrm{normalized count} + 1)` scale, and ``scale`` is a standard deviation on that scale.
    """
    index = gene_index(dds, gene)
    groups = sample_groups(dds.obs, resolve_intgroup(dds, intgroup))
    if "normed_counts" not in dds.layers:
        dds.fit_size_factors(fit_type=dds.size_factors_fit_type)
    normed_counts = dds.layers["normed_counts"][:, index]
    y = np.log2(normed_counts + 1)
    if facet_by is None:
        design_matrix = pd.get_dummies(groups).to_numpy(dtype=float)
        bins: pd.Categorical | None = None
    else:
        values = dds.obs[facet_by] if facet_by in dds.obs else None
        if values is None or not pd.api.types.is_numeric_dtype(values):
            raise ValueError("facet_by must be the name of a numeric column of obs.")
        breaks = np.unique(np.quantile(values, np.linspace(0, 1, nbins + 1)))
        if len(breaks) < 3:
            raise ValueError("facet_by has too few distinct values for nbins.")
        design_matrix = dds.obsm["design_matrix"].to_numpy(dtype=float)
        bins = pd.cut(values.to_numpy(dtype=float), breaks.tolist(), include_lowest=True, precision=2)

    alpha0 = 0.0
    if "genewise_dispersions" in dds.var:
        non_zero = dds.var["non_zero"].to_numpy()
        alpha0 = asymptotic_dispersion(
            dds.var["genewise_dispersions"].to_numpy()[non_zero], dds.var["_normed_means"].to_numpy()[non_zero]
        )
    fitted, scale = huber_regression(y[:, None], design_matrix, alpha0)
    center, scale = fitted[:, 0], scale[:, 0]

    df = pd.DataFrame(
        {
            "group": groups,
            "normalized_count": normed_counts,
            "y": y,
            "center": center,
            "scale": scale,
            "deviation": y - center,
            "outlier": np.abs(y - center) > k * scale,
        },
        index=dds.obs_names.rename("sample"),
    )
    if bins is not None:
        df.insert(1, "bin", pd.Series(bins, index=df.index))
    return df.sort_values(["group"] if bins is None else ["bin", "group"], kind="stable")


def gene_index(dds: "DeseqDataSet", gene: str | int) -> int:
    """Position of a gene, given by name or by position."""
    if isinstance(gene, str):
        if gene not in dds.var_names:
            raise KeyError(f"Gene {gene!r} not found.")
        return int(dds.var_names.get_loc(gene))
    if not 0 <= gene < dds.n_vars:
        raise IndexError(f"Gene index {gene} out of range.")
    return int(gene)


def resolve_intgroup(dds: "DeseqDataSet", intgroup: str | list[str] | None) -> list[str]:
    """Variables that define groups of samples, by default the categorical variables of the design."""
    if intgroup is None:
        intgroup = [v for v in _design_variables(dds) if not pd.api.types.is_numeric_dtype(dds.obs[v])]
        if not intgroup:
            raise ValueError("The design has no categorical variable: give intgroup, columns of obs.")
    intgroup = [intgroup] if isinstance(intgroup, str) else list(intgroup)
    missing = [v for v in intgroup if v not in dds.obs.columns]
    if missing:
        raise KeyError(f"Variables of intgroup not in obs: {missing}.")
    return intgroup


def max_eligible_cooks(dds: "DeseqDataSet", gene: int) -> float:
    """Return the largest Cook's distance of a gene over the samples eligible for flagging (NaN if not available)."""
    design_matrix = dds.obsm["design_matrix"].to_numpy(dtype=float)
    if "cooks" not in dds.layers or design_matrix.shape[0] <= design_matrix.shape[1]:
        return np.nan
    cooks = dds.layers["cooks"][cooks_eligible(design_matrix), gene]
    return float(np.nanmax(cooks)) if len(cooks) and not np.isnan(cooks).all() else np.nan
