"""Example data: loaders for the data shipped with PyDESeq2, and simulated datasets."""

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

import numpy as np
import pandas as pd

import pydeseq2

if TYPE_CHECKING:
    from pydeseq2.dds import DeseqDataSet

#: Default parameters of the outliers of :func:`make_example_dataset`.
DEFAULT_OUTLIER_PARAMS = {
    "gene_frac": 0.05,
    "mean_samples_geometric": 2.0,
    "size_log2": 4.0,
    "size_sd": 0.5,
    "sample_sd": 2.0,
    "positive_frac": 0.5,
}

#: Default parameters of the batch effect of :func:`make_example_dataset`.
DEFAULT_BATCH_PARAMS = {"gene_frac": 0.8, "effect_sd": 0.25, "shift": 1.0}


def load_example_data(
    modality: Literal["raw_counts", "metadata"] = "raw_counts",
    dataset: Literal["synthetic"] = "synthetic",
    debug: bool = False,
    debug_seed: int = 42,
) -> pd.DataFrame:
    """Load synthetic example data.

    May load either metadata or rna-seq data.
    For now, this function may only return the synthetic data provided as part of this repo, but new datasets might be added in the future.

    Parameters
    ----------
    modality
        Data modality. "raw_counts" or "metadata".
    dataset
        The dataset for which to return gene expression data.
        If "synthetic", will return the synthetic data that is used for CI unit tests.
    debug
        If true, subsample 10 samples and 100 genes at random.
        (Note that the "synthetic" dataset is already 10 features 100.)
    debug_seed
        Seed for the debug mode.

    Returns
    -------
    Requested data modality.
    """
    assert modality in [
        "raw_counts",
        "metadata",
    ], "The modality argument must be one of the following: raw_counts, metadata"

    assert dataset in ["synthetic"], "The dataset argument must be one of the following: synthetic."

    # Load data
    datasets_path = Path(pydeseq2.__file__).parent / "datasets"
    if not datasets_path.exists():
        datasets_path = Path(pydeseq2.__file__).parents[2] / "datasets"

    if dataset == "synthetic":
        path_to_data = datasets_path / "synthetic"
        if Path(path_to_data).is_dir():
            # Cast the Paths to strings to have coherent types wrt to the url case (that
            # does not handle Paths), else mypy throws an error.
            path_to_data_counts = str(path_to_data / "test_counts.csv")
            path_to_data_metadata = str(path_to_data / "test_metadata.csv")
        else:
            # if the path does not exist (as is the case in RDT) load it from github
            url_to_data = "https://raw.githubusercontent.com/scverse/PyDESeq2/main/datasets/synthetic/"
            path_to_data_counts = url_to_data + "/test_counts.csv"
            path_to_data_metadata = url_to_data + "/test_metadata.csv"

        if modality == "raw_counts":
            df = pd.read_csv(
                path_to_data_counts,
                sep=",",
                index_col=0,
            ).T
        elif modality == "metadata":
            df = pd.read_csv(
                path_to_data_metadata,
                sep=",",
                index_col=0,
            )

    if debug:
        # TODO: until we provide a larger dataset, this option is useless
        # subsample 10 samples and 100 genes
        df = df.sample(n=10, axis=0, random_state=debug_seed)
        if modality == "raw_counts":
            df = df.sample(n=100, axis="index", random_state=debug_seed)

    return df


def make_example_dataset(
    n: int = 1000,
    m: int = 12,
    beta_sd: float = 0.0,
    intercept_mean: float = 7.0,
    intercept_sd: float = 2.0,
    disp_mean_rel: Callable[[np.ndarray], np.ndarray] = lambda x: 4 / x + 0.1,
    size_factors: np.ndarray | None = None,
    outliers: bool | dict[str, float] | None = None,
    de_frac: float = 1.0,
    batch_effect: bool | dict[str, float] | None = None,
    seed: int | np.random.Generator | None = None,
    **kwargs: Any,
) -> "DeseqDataSet":
    """Make a simulated dataset of negative binomial counts from two conditions.

    As ``makeExampleDESeqDataSet()`` of DESeq2 (>= 1.55.17), with the same parameters (except for the default of
    ``intercept_mean``), but not the same random numbers.
    By default, there are no fold changes between the two conditions, see ``beta_sd``.

    Parameters
    ----------
    n
        Number of genes.
    m
        Number of samples. The first ``ceil(m / 2)`` are in condition A, the others in condition B.
    beta_sd
        Standard deviation of the log2 fold changes between conditions, normally distributed with mean zero (for the
        fraction of genes ``de_frac``).
    intercept_mean
        Mean of the log2 expected counts in condition A, by default 7 (about 128 counts), higher than the default of
        DESeq2 (4, about 16 counts), so that most genes have counts typical of bulk RNA-seq.
    intercept_sd
        Standard deviation of the log2 expected counts in condition A.
    disp_mean_rel
        Dispersion as a function of the expected count in condition A.
    size_factors
        Size factors of the samples, by default all one.
    outliers
        ``None`` or ``False`` for no outliers, ``True`` for outliers with the default parameters, or a dict overriding
        some of them (the defaults resemble outliers of a large bulk RNA-seq cohort):

        - ``gene_frac`` (0.05): fraction of genes with outliers, exactly ``round(gene_frac * n)``.
        - ``mean_samples_geometric`` (2): the number of samples with an outlier in such a gene is 1 plus a Geometric
          random variable with this mean (at most ``m``).
        - ``size_log2`` (4): median absolute log2 fold change of the expected count of an outlier.
        - ``size_sd`` (0.5): standard deviation of the log of the absolute log2 fold changes, which are log-normal.
        - ``sample_sd`` (2): standard deviation of the log of the outlier propensity of each sample, drawn once for
          the dataset. Samples with a higher propensity have outliers in more genes. 0 for equal propensities.
        - ``positive_frac`` (0.5): probability that a sample has large counts as outliers, instead of drop-outs
          (counts that are too small). The type is drawn once for each sample.

        Outlier counts are drawn again from the changed expected count, and all other counts are unchanged.
    de_frac
        Fraction of genes with a non-zero log2 fold change, exactly ``round(de_frac * n)``.
    batch_effect
        ``None`` or ``False`` for no batch variable, ``True`` for a continuous batch variable with the default
        parameters, or a dict overriding some of them. The variable is in ``obs["batch"]``, with a standard deviation of
        one within each condition, so it is a confounder (it is not in the design):

        - ``gene_frac`` (0.8): fraction of genes affected by batch, exactly ``round(gene_frac * n)``, chosen
          independently of the differentially expressed genes.
        - ``effect_sd`` (0.25): standard deviation of the log2 fold changes per unit of batch of these genes.
        - ``shift`` (1): difference of the mean of the batch variable between the two conditions.

        Batch effects are applied to the expected counts before outliers are added.
    seed
        Seed of the random number generator, or a generator.
    **kwargs
        Keyword arguments of :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>`, e.g. ``design`` (by default
        ``"~condition"``) or ``quiet``.

    Returns
    -------
    The dataset, with the true values of each gene in ``var``: ``true_intercept``, ``true_beta`` (log2 scale),
    ``true_disp``, and with a batch effect ``true_batch_beta`` (log2 fold change per unit of batch).
    With outliers, ``obs["outlier_rate"]`` is the probability that a sample has an outlier in a random gene,
    ``obs["outlier_type"]`` is ``"positive"`` or ``"negative"``, the layer ``"true_outlier_log2fc"`` is the log2 fold
    change of the expected count of each outlier (zero if not an outlier), and the layer ``"original_counts"`` has the
    counts before outliers were added.
    """
    from pydeseq2.dds import DeseqDataSet

    rng = np.random.default_rng(seed)
    outlier_params = _example_params(outliers, DEFAULT_OUTLIER_PARAMS, "outliers")
    batch_params = _example_params(batch_effect, DEFAULT_BATCH_PARAMS, "batch_effect")
    if not 0 <= de_frac <= 1:
        raise ValueError("de_frac must be between 0 and 1.")

    intercept = rng.normal(intercept_mean, intercept_sd, n)
    beta = rng.normal(0, beta_sd, n)
    beta[rng.choice(n, n - round(de_frac * n), replace=False)] = 0
    dispersion = np.asarray(disp_mean_rel(2**intercept), dtype=float)
    n_a = -(-m // 2)
    condition = np.repeat(["A", "B"], [n_a, m - n_a])
    sf = np.ones(m) if size_factors is None else np.asarray(size_factors, dtype=float)
    mu = sf[:, None] * 2 ** (intercept + np.outer(condition == "B", beta))  # samples x genes

    obs = pd.DataFrame({"condition": pd.Categorical(condition)}, index=[f"sample{j + 1}" for j in range(m)])
    var = pd.DataFrame(
        {"true_intercept": intercept, "true_beta": beta, "true_disp": dispersion},
        index=[f"gene{i + 1}" for i in range(n)],
    )
    if batch_params is not None:
        x = (condition == "B").astype(float)
        batch = rng.normal(size=m) + batch_params["shift"] * (x - x.mean())
        batch_beta = rng.normal(0, batch_params["effect_sd"], n)
        batch_beta[rng.choice(n, n - round(batch_params["gene_frac"] * n), replace=False)] = 0
        mu *= 2 ** np.outer(batch, batch_beta)
        obs["batch"] = batch
        var["true_batch_beta"] = batch_beta

    counts = _rnbinom(rng, mu, dispersion)
    layers = {}
    if outlier_params is not None:
        original = counts.copy()
        log2fc, rate, positive = _add_outliers(rng, counts, mu, dispersion, outlier_params)
        obs["outlier_rate"] = rate
        obs["outlier_type"] = pd.Categorical(np.where(positive, "positive", "negative"), ["positive", "negative"])
        layers = {"original_counts": original, "true_outlier_log2fc": log2fc}

    kwargs.setdefault("design", "~condition" if m > 1 else "~1")
    dds = DeseqDataSet(counts=pd.DataFrame(counts, index=obs.index, columns=var.index), metadata=obs, **kwargs)
    for column in var.columns:
        dds.var[column] = var[column].to_numpy()
    for name, layer in layers.items():
        dds.layers[name] = layer
    return dds


def _example_params(
    value: bool | dict[str, float] | None, defaults: dict[str, float], name: str
) -> dict[str, float] | None:
    """Complete parameters of :func:`make_example_dataset`, or ``None`` if not requested."""
    if value is None or value is False:
        return None
    params = dict(defaults)
    if value is True:
        return params
    if not isinstance(value, dict):
        raise TypeError(f"{name} should be None, True, False or a dict.")
    unknown = set(value) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown parameters of {name}: {sorted(unknown)}. Allowed: {list(defaults)}.")
    params.update({k: float(v) for k, v in value.items()})
    if not all(np.isfinite(v) for v in params.values()) or not 0 <= params["gene_frac"] <= 1:
        raise ValueError(f"Parameters of {name} should be finite, with gene_frac between 0 and 1.")
    return params


def _rnbinom(rng: np.random.Generator, mu: np.ndarray, dispersion: np.ndarray) -> np.ndarray:
    """Negative binomial counts with mean ``mu`` and size ``1 / dispersion``."""
    size = 1 / dispersion
    return rng.negative_binomial(size, size / (size + mu)).astype(int)


def _add_outliers(
    rng: np.random.Generator, counts: np.ndarray, mu: np.ndarray, dispersion: np.ndarray, params: dict[str, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add outliers to simulated counts (samples x genes), in place, as ``addSimulatedOutliers()`` of DESeq2.

    A fixed number of genes is chosen, and each gets 1 plus a Geometric number of outlier samples, drawn with
    per-sample rates which are fixed for the dataset. Each sample has one type of outlier, large counts or drop-outs,
    and the absolute log2 fold change of each outlier is log-normal.

    Returns
    -------
    log2fc
        Log2 fold change of the expected count of each outlier (samples x genes), zero if not an outlier.
    rate
        Probability that a sample has an outlier in a random gene.
    positive
        Whether each sample has large counts as outliers, instead of drop-outs.
    """
    m, n = counts.shape
    w = np.exp(rng.normal(0, params["sample_sd"], m))
    rate = w / w.sum() * params["gene_frac"] * params["mean_samples_geometric"]
    positive = rng.random(int(m)) < params["positive_frac"]
    direction = np.where(positive, 1.0, -1.0)
    log2fc = np.zeros((m, n))
    for i in rng.choice(n, round(params["gene_frac"] * n), replace=False):
        k = min(m, rng.geometric(1 / params["mean_samples_geometric"]))
        j = rng.choice(m, k, replace=False, p=rate / rate.sum())
        log2fc[j, i] = direction[j] * np.exp(rng.normal(np.log(params["size_log2"]), params["size_sd"], k))
    samples, genes = np.nonzero(log2fc)
    # the mean is capped, so that counts do not overflow
    new_mu = np.minimum(mu[samples, genes] * 2 ** log2fc[samples, genes], 1e7)
    counts[samples, genes] = _rnbinom(rng, new_mu, dispersion[genes])
    return log2fc, rate, positive
