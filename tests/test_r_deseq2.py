"""Compare PyDESeq2 with DESeq2, which is run through rpy2.

These tests require R and DESeq2, and are skipped if rpy2 is not installed.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import f

import tests
from pydeseq2.datasets import load_example_data
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from tests.test_pydeseq2 import assert_res_almost_equal

ro = pytest.importorskip("rpy2.robjects")
r_deseq2 = pytest.importorskip("rpy2.robjects.packages").importr("DESeq2")
DESEQ2_VERSION = tuple(int(x) for x in ro.r('as.character(packageVersion("DESeq2"))')[0].split("."))
# Cook's distance changed in DESeq2 1.55.17: its dispersion is estimated around a robust fit, samples are eligible
# for flagging by their leverage, and counts far from the robust fit are compared with a fit to the other samples.
requires_robust_cooks = pytest.mark.skipif(DESEQ2_VERSION < (1, 55, 17), reason="Cook's distance of DESeq2 >= 1.55.17")


def load_data(dataset):
    """Load the counts and metadata of the synthetic or of the continuous dataset."""
    if dataset == "synthetic":
        return (
            load_example_data(modality="raw_counts", dataset="synthetic", debug=False),
            load_example_data(modality="metadata", dataset="synthetic", debug=False),
        )
    data_path = Path(tests.__file__).parent / "data" / dataset
    return (
        pd.read_csv(data_path / "test_counts.csv", index_col=0).T,
        pd.read_csv(data_path / "test_metadata.csv", index_col=0),
    )


def run_pydeseq2(counts_df, metadata, design, contrast, dds_kwargs, ds_kwargs):
    """Run PyDESeq2 and return its results.

    The contrast is either a list of a factor and two of its levels, or the name of a coefficient.
    """
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, **dds_kwargs)
    dds.deseq2()
    if isinstance(contrast, str):
        contrast = (dds.obsm["design_matrix"].columns == contrast).astype(float)
    ds = DeseqStats(dds, contrast=contrast, **ds_kwargs)
    ds.summary()
    return ds.results_df


def fit_r_deseq2(counts_df, metadata, design, deseq_kwargs):
    """Run DESeq() and return the fitted DESeqDataSet."""
    col_data = ro.DataFrame(
        {
            name: ro.FloatVector(col) if pd.api.types.is_numeric_dtype(col) else ro.FactorVector(ro.StrVector(col))
            for name, col in metadata.items()
        }
    )
    col_data.rownames = ro.StrVector(metadata.index)
    counts = ro.r["matrix"](
        ro.IntVector(counts_df.to_numpy().ravel()),
        nrow=counts_df.shape[1],
        dimnames=ro.r["list"](ro.StrVector(counts_df.columns), ro.StrVector(counts_df.index)),
    )
    dds = r_deseq2.DESeqDataSetFromMatrix(countData=counts, colData=col_data, design=ro.Formula(design))
    # outlier replacement was removed from DESeq2 (>= 1.55.6), turn it off for earlier versions
    return r_deseq2.DESeq(dds, quiet=True, minReplicatesForReplace=np.inf, **deseq_kwargs)


def run_r_deseq2(counts_df, metadata, design, contrast, deseq_kwargs, results_kwargs):
    """Run DESeq2 and return its results.

    The contrast is either a list of a factor and two of its levels, or the name of a coefficient.
    """
    dds = fit_r_deseq2(counts_df, metadata, design, deseq_kwargs)
    if isinstance(contrast, str):
        res = r_deseq2.results(dds, name=contrast, **results_kwargs)
    else:
        res = r_deseq2.results(dds, contrast=ro.StrVector(contrast), **results_kwargs)
    res = ro.r["as.data.frame"](res)
    return pd.DataFrame({name: np.asarray(col) for name, col in res.items()}, index=list(res.rownames))


@pytest.mark.parametrize(
    ("dataset", "design", "contrast"),
    [
        ("synthetic", "~condition", ["condition", "B", "A"]),
        ("synthetic", "~group + condition", ["condition", "B", "A"]),
        ("synthetic", "~group + condition", ["group", "Y", "X"]),
        ("synthetic", "~group * condition", ["condition", "B", "A"]),
        ("continuous", "~measurement", "measurement"),
        ("continuous", "~condition + measurement", "measurement"),
        ("continuous", "~condition + measurement", ["condition", "B", "A"]),
        ("continuous", "~group + condition + measurement", ["group", "Y", "X"]),
        ("continuous", "~condition * measurement", ["condition", "B", "A"]),
    ],
)
def test_design(dataset, design, contrast):
    """Test that PyDESeq2 matches DESeq2 for different designs and contrasts."""
    counts_df, metadata = load_data(dataset)

    res = run_pydeseq2(counts_df, metadata, design, contrast, {}, {})
    r_res = run_r_deseq2(counts_df, metadata, design, contrast, {}, {})

    assert_res_almost_equal(res, r_res, tol=0.04 if dataset == "continuous" else 0.02)


def test_single_sample_level():
    """Test that PyDESeq2 matches DESeq2 when zero counts in a single-sample level or in a whole condition make coefficients diverge."""
    counts_df, metadata = load_data("synthetic")
    metadata = metadata.assign(batch=["b2"] + ["b1"] * (len(metadata) - 1))
    counts_df = counts_df.copy()
    counts_df.iloc[0, :5] = 0
    counts_df.loc[metadata.condition == "B", "gene6"] = 0
    design, contrast = "~batch + group + condition", ["batch", "b2", "b1"]

    res = run_pydeseq2(counts_df, metadata, design, contrast, {}, {})
    r_res = run_r_deseq2(counts_df, metadata, design, contrast, {}, {})

    assert_res_almost_equal(res, r_res, tol=0.005)
    assert (abs(r_res.lfcSE - res.lfcSE) / r_res.lfcSE).max() < 0.005


@pytest.mark.parametrize(
    ("dataset", "design", "reduced", "contrast"),
    [
        ("synthetic", "~group + condition", "~group", ["condition", "B", "A"]),
        ("synthetic", "~group * condition", "~group + condition", ["condition", "B", "A"]),
        ("synthetic", "~group + condition", "~1", ["condition", "B", "A"]),
        ("continuous", "~group + condition + measurement", "~condition", ["group", "Y", "X"]),
    ],
)
def test_lrt(dataset, design, reduced, contrast):
    """Test that the likelihood ratio test of PyDESeq2 matches DESeq2."""
    counts_df, metadata = load_data(dataset)

    res = run_pydeseq2(counts_df, metadata, design, contrast, {}, {"reduced": reduced})
    r_res = run_r_deseq2(counts_df, metadata, design, contrast, {"test": "LRT", "reduced": ro.Formula(reduced)}, {})

    assert_res_almost_equal(res, r_res)
    assert (abs(r_res.stat - res.stat) / r_res.stat).max() < 2e-3


def test_lrt_outlier():
    """Test that the likelihood ratio test of PyDESeq2 matches DESeq2 when a count is flagged as an outlier."""
    counts_df, metadata = load_data("synthetic")
    counts_df = counts_df.copy()
    counts_df.iloc[3, 1] = 2000
    design, reduced, contrast = "~group + condition", "~group", ["condition", "B", "A"]

    res = run_pydeseq2(counts_df, metadata, design, contrast, {}, {"reduced": reduced})
    r_res = run_r_deseq2(counts_df, metadata, design, contrast, {"test": "LRT", "reduced": ro.Formula(reduced)}, {})

    assert np.isnan(res.loc["gene2", "pvalue"])

    assert_res_almost_equal(res, r_res)
    assert (abs(r_res.stat - res.stat) / r_res.stat).max() < 2e-3


@requires_robust_cooks
def test_single_nonzero_count():
    """Test that PyDESeq2 matches DESeq2 for a gene with a single non-zero count, which is not flagged as an outlier.

    The dispersion of its Cook's distance is shrunk toward the trend at its robust mean, of at least 5 normalized counts.
    """
    counts_df, metadata = load_data("synthetic")
    counts_df = counts_df.copy()
    counts_df["gene5"] = 0
    counts_df.iloc[3, 4] = 2000
    design, contrast = "~condition", ["condition", "B", "A"]

    res = run_pydeseq2(counts_df, metadata, design, contrast, {}, {})
    r_res = run_r_deseq2(counts_df, metadata, design, contrast, {}, {})

    # The LFC of gene5 diverges, as all its counts in condition B are zero
    assert not np.isnan(res.loc["gene5", "pvalue"]) and not np.isnan(r_res.loc["gene5", "pvalue"])
    assert_res_almost_equal(res.drop(index="gene5"), r_res.drop(index="gene5"))


def three_per_group_with_outliers():
    """Three samples of each condition of the synthetic dataset, with a large count in two genes.

    Both counts are compared with a fit to the other samples, and gene1 is flagged as an outlier, but not gene4.
    """
    counts_df, metadata = load_data("synthetic")
    samples = ["sample1", "sample2", "sample3", "sample98", "sample99", "sample100"]
    counts_df, metadata = counts_df.loc[samples].copy(), metadata.loc[samples]
    counts_df.loc["sample2", "gene1"] = 2000
    counts_df.loc["sample99", "gene4"] = 10000
    return counts_df, metadata


@requires_robust_cooks
# With three samples per condition, the parametric trend falls back to a local trend, in DESeq2 too
@pytest.mark.filterwarnings("ignore:The dispersion trend curve fitting did not converge")
@pytest.mark.parametrize(
    ("dataset", "design"),
    [
        ("three_per_group", "~condition"),
        ("synthetic", "~group + condition"),
        ("continuous", "~group + condition + measurement"),
    ],
)
def test_cooks(dataset, design):
    """Test that the Cook's dispersions and distances, and the flagged genes, of PyDESeq2 match those of DESeq2."""
    if dataset == "three_per_group":
        counts_df, metadata = three_per_group_with_outliers()
    else:
        counts_df, metadata = load_data(dataset)
        counts_df = counts_df.copy()
        counts_df.iloc[3, 1] *= 20

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, quiet=True)
    dds.deseq2()
    r_dds = fit_r_deseq2(counts_df, metadata, design, {})
    r_mcols = ro.r["as.data.frame"](ro.r["mcols"](r_dds))
    r_disp_cooks = np.asarray(r_mcols.rx2("dispCooks"))
    r_max_cooks = np.asarray(r_mcols.rx2("maxCooks"))
    r_cooks = np.asarray(ro.r["assay"](r_dds, "cooks")).T

    np.testing.assert_allclose(dds.var["cooks_dispersions"], r_disp_cooks, rtol=1e-2)
    large = r_cooks > 1e-3
    np.testing.assert_allclose(dds.layers["cooks"][large], r_cooks[large], rtol=1e-2)
    num_samples, num_vars = dds.obsm["design_matrix"].shape
    cooks_cutoff = f.ppf(0.99, num_vars, num_samples - num_vars)
    np.testing.assert_array_equal(dds.cooks_outlier(), r_max_cooks > cooks_cutoff)


@pytest.mark.parametrize(
    ("dds_kwargs", "ds_kwargs", "deseq_kwargs", "results_kwargs"),
    [
        ({"fit_type": "mean"}, {}, {"fitType": "mean"}, {}),
        ({"fit_type": "local"}, {}, {"fitType": "local"}, {}),
        ({"size_factors_fit_type": "poscounts"}, {}, {"sfType": "poscounts"}, {}),
        ({}, {"independent_filter": False}, {}, {"independentFiltering": False}),
        ({}, {"alpha": 0.01}, {}, {"alpha": 0.01}),
    ],
)
def test_options(dds_kwargs, ds_kwargs, deseq_kwargs, results_kwargs):
    """Test that PyDESeq2 matches DESeq2 when setting the corresponding options."""
    counts_df, metadata = load_data("synthetic")
    design, contrast = "~condition", ["condition", "B", "A"]

    res = run_pydeseq2(counts_df, metadata, design, contrast, dds_kwargs, ds_kwargs)
    r_res = run_r_deseq2(counts_df, metadata, design, contrast, deseq_kwargs, results_kwargs)

    assert_res_almost_equal(res, r_res)


@requires_robust_cooks
def test_outlier_diagnostics():
    """Test that the robust residuals, the summary of outliers and the data of the outlier plots match DESeq2."""
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.conversion import localconverter

    from pydeseq2.outliers import outlier_tail_quantiles
    from pydeseq2.outliers import robust_gene_fit
    from tests.test_outliers import simulate_outliers

    counts_df, metadata = simulate_outliers()
    design = "~batch + condition"
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, quiet=True)
    dds.deseq2()
    dds.add_robust_residuals()
    r_dds = ro.r("DESeq2::addRobustResiduals")(fit_r_deseq2(counts_df, metadata, design, {"warnOutliersFraction": 1}))

    # The residuals differ a little, as the dispersion of their scale is from the gene-wise dispersions
    r_residuals = np.asarray(ro.r('function(d) assays(d)[["robustPearson"]]')(r_dds)).T
    residuals = dds.layers["robust_pearson"]
    np.testing.assert_array_equal(np.isnan(residuals), np.isnan(r_residuals))
    present = ~np.isnan(residuals)
    assert np.median(np.abs(residuals[present] - r_residuals[present])) < 0.01

    r_fraction = np.asarray(ro.r('function(d) attr(DESeq2::pcaRobustResiduals(d), "percentVar")')(r_dds))
    np.testing.assert_allclose(dds.pca_robust_residuals()[1], r_fraction, rtol=0.01)

    with localconverter(ro.default_converter + pandas2ri.converter):
        r_per_sample = ro.conversion.get_conversion().rpy2py(
            ro.r("function(d) DESeq2::detectOutliers(d)$perSample")(r_dds)
        )
        r_gene = ro.conversion.get_conversion().rpy2py(
            ro.r(
                'function(d) suppressMessages(DESeq2::plotOutlierGene(d, "gene1", intgroup=c("batch", "condition"), '
                "returnData=TRUE))"
            )(r_dds)
        )
        r_tails = {
            kind: ro.conversion.get_conversion().rpy2py(
                ro.r(f'function(d) DESeq2::plotOutlierECDF(d, type="{kind}", returnData=TRUE)')(r_dds)
            )
            for kind in ("cooks", "robust")
        }

    per_sample = dds.detect_outliers().per_sample
    for r_col, col in [("cooksTotal", "cooks_total"), ("cooksLarge", "cooks_large"), ("cooksDropout", "cooks_dropout")]:
        np.testing.assert_array_equal(per_sample[col].to_numpy(dtype=float), r_per_sample[r_col].to_numpy(dtype=float))
    # a few residuals are close to the cutoff
    for r_col, col in [("robustLarge", "robust_large"), ("robustDropout", "robust_dropout")]:
        assert np.abs(per_sample[col].to_numpy() - r_per_sample[r_col].to_numpy()).max() <= 1

    for kind, r_tail in r_tails.items():
        tail = outlier_tail_quantiles(dds, kind)
        np.testing.assert_allclose(tail["tail_quantile"], r_tail["tailQuantile"], rtol=0.01)
        np.testing.assert_array_equal(tail["labeled"], r_tail["labeled"])

    gene = robust_gene_fit(dds, "gene1", ["batch", "condition"])
    r_gene = r_gene.set_index("sample").loc[gene.index]
    np.testing.assert_allclose(gene["center"], r_gene["center"], atol=1e-2)
    np.testing.assert_allclose(gene["scale"], r_gene["scale"], rtol=1e-2)
    np.testing.assert_array_equal(gene["outlier"], r_gene["outlier"])
