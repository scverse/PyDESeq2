import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from formulaic import model_matrix

import tests
from pydeseq2.datasets import load_example_data
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.ds import DeseqStats
from pydeseq2.preprocessing import deseq2_norm
from pydeseq2.preprocessing import deseq2_norm_fit
from pydeseq2.preprocessing import deseq2_norm_transform


@pytest.fixture
def counts_df():
    return load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )


@pytest.fixture
def metadata():
    return load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )


# Single-factor tests


def test_size_factors_ratio(counts_df, metadata):
    """Test that the size_factors calcuation by ratio matches R."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_size_factors.csv"),
        index_col=0,
    )["x"].values

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.fit_size_factors()

    np.testing.assert_array_almost_equal(dds.obs["size_factors"], r_size_factors)


def test_size_factors_poscounts(counts_df, metadata):
    """Test that the size_factors calcuation by poscount matches R."""
    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.fit_size_factors("poscounts")

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_size_factors_poscount.csv"),
        index_col=0,
    )["sizeFactor"].values

    np.testing.assert_array_almost_equal(dds.obs["size_factors"], r_size_factors)


def test_size_factors_poscounts_keeps_genes_with_unit_counts():
    """Test that poscounts only excludes all-zero genes, as in DESeq2.

    A gene whose positive counts are all 1 has a log geometric mean of 0 over
    the positive counts. DESeq2's ``geoMeanNZ`` keeps it, so it must contribute
    to the size factors. Reference values come from DESeq2 1.52.0
    ``estimateSizeFactors(dds, type="poscounts")`` on the same counts.
    """
    counts = pd.DataFrame(
        {
            "g1": [10, 20, 30, 40],
            "g2": [0, 15, 25, 5],
            "g3": [7, 0, 9, 30],
            "g4": [100, 80, 0, 60],
            "ones": [1, 0, 1, 1],
            "g6": [3, 9, 27, 0],
        },
        index=["s1", "s2", "s3", "s4"],
    )
    metadata = pd.DataFrame({"condition": ["A", "A", "B", "B"]}, index=counts.index)

    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~condition")
    dds.fit_size_factors("poscounts")

    assert dds.filtered_genes.all()
    np.testing.assert_array_almost_equal(dds.obs["size_factors"], [0.672073, 1.335417, 0.917367, 1.214572])

    # Without the gene, the size factors change: it is not dropped silently.
    dds_without = DeseqDataSet(counts=counts.drop(columns="ones"), metadata=metadata, design="~condition")
    dds_without.fit_size_factors("poscounts")
    np.testing.assert_array_almost_equal(dds_without.obs["size_factors"], [0.478107, 1.213430, 1.390664, 1.239476])


def test_size_factors_control_genes(counts_df, metadata):
    """Test that the size_factors calculation properly takes control_genes"""

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", control_genes=["gene4"])

    dds.fit_size_factors()

    np.testing.assert_array_almost_equal(
        dds.obs["size_factors"],
        counts_df["gene4"] / np.exp(np.log(counts_df["gene4"]).mean()),
    )
    # We should have gene4 as control gene again.
    dds.fit_size_factors(fit_type="poscounts")

    # Gene 4 has no zero counts, so we should get the same as before
    np.testing.assert_array_almost_equal(
        dds.obs["size_factors"],
        counts_df["gene4"] / np.exp(np.log(counts_df["gene4"]).mean()),
    )


def test_size_factors_control_genes_iterative():
    """Test that iterative size factors honor control_genes (issue #560).

    The control genes encode known size factors s = [1, 1, 1, 1, 3, 3, 3, 3]
    (the last four samples are sequenced 3x deeper), so both the ratio and the
    iterative methods must recover s / geomean(s) instead of the uncontrolled
    fit.
    """
    s = np.array([1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0])
    counts = pd.DataFrame(
        np.hstack(
            [
                # control genes: exactly proportional to s, so they pin down
                # the size factors with no ambiguity
                np.tile([50.0, 60.0, 70.0, 80.0, 90.0], (8, 1)) * s[:, None],
                # target genes: same 3x depth ratio but with within-group
                # noise, so dispersion estimation stays non-degenerate
                np.array(
                    [
                        [10, 22, 33, 41, 52, 61, 74, 79],
                        [24, 15, 36, 27, 68, 43, 104, 83],
                        [14, 26, 21, 31, 44, 77, 61, 91],
                        [31, 17, 44, 23, 92, 53, 128, 71],
                        [11, 17, 29, 46, 35, 49, 86, 135],
                        [26, 36, 44, 14, 78, 108, 133, 43],
                        [19, 23, 37, 25, 55, 67, 116, 77],
                        [41, 27, 51, 37, 122, 83, 158, 109],
                    ]
                ),
            ]
        ),
        columns=[f"ctrl{i}" for i in range(5)] + [f"g{i}" for i in range(8)],
        index=[f"s{i}" for i in range(8)],
    )
    metadata = pd.DataFrame({"condition": ["A", "A", "A", "A", "B", "B", "B", "B"]}, index=counts.index)
    expected = s / np.exp(np.log(s).mean())

    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design="~condition",
        control_genes=[f"ctrl{i}" for i in range(5)],
    )

    dds.fit_size_factors()
    np.testing.assert_array_almost_equal(dds.obs["size_factors"], expected, decimal=4)

    dds.fit_size_factors(fit_type="iterative")
    np.testing.assert_array_almost_equal(dds.obs["size_factors"], expected, decimal=3)


def test_size_factors_control_genes_ratio_fallback():
    """Test that the ratio->iterative fallback honors control_genes (issue #560).

    Every gene contains a zero, so the ratio method falls back to the iterative
    fit; the fallback must restrict that fit to the control genes, exactly like
    an explicit ``fit_type="iterative"`` call, and must differ from the
    uncontrolled fit.
    """
    counts = pd.DataFrame(
        {
            "ctrl1": [50, 60, 70, 80, 0, 180, 210, 240],
            "ctrl2": [60, 50, 80, 0, 180, 150, 240, 210],
            "ctrl3": [70, 80, 0, 60, 210, 240, 150, 180],
            "g1": [10, 20, 30, 40, 0, 60, 70, 80],
            "g2": [20, 30, 0, 40, 60, 70, 80, 10],
            "g3": [30, 0, 30, 40, 90, 0, 90, 120],
            "g4": [0, 20, 30, 40, 0, 60, 70, 80],
            "g5": [10, 20, 30, 0, 30, 60, 70, 0],
        },
        index=[f"s{i}" for i in range(8)],
    )
    metadata = pd.DataFrame({"condition": ["A", "A", "A", "A", "B", "B", "B", "B"]}, index=counts.index)

    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design="~condition",
        control_genes=["ctrl1", "ctrl2", "ctrl3"],
    )
    with pytest.warns(UserWarning, match="Switching to iterative mode"):
        dds.fit_size_factors()
    sf_fallback = dds.obs["size_factors"].to_numpy().copy()

    dds.fit_size_factors(fit_type="iterative")
    np.testing.assert_array_equal(dds.obs["size_factors"], sf_fallback)

    # The uncontrolled fit must give different size factors.
    dds.control_genes = None
    dds.fit_size_factors(fit_type="iterative")
    assert not np.allclose(dds.obs["size_factors"], sf_fallback)


def test_size_factors_iterative_all_zero_control_genes():
    """Test that all-zero control genes raise a clear error in iterative mode."""
    counts = pd.DataFrame(
        {
            "ctrl1": [0, 0, 0, 0],
            "ctrl2": [0, 0, 0, 0],
            "g1": [10, 20, 30, 40],
            "g2": [20, 30, 10, 40],
        },
        index=[f"s{i}" for i in range(4)],
    )
    metadata = pd.DataFrame({"condition": ["A", "A", "B", "B"]}, index=counts.index)

    dds = DeseqDataSet(
        counts=counts,
        metadata=metadata,
        design="~condition",
        control_genes=["ctrl1", "ctrl2"],
    )
    with pytest.raises(ValueError, match="No control gene has non-zero counts"):
        dds.fit_size_factors(fit_type="iterative")


def test_deseq_independent_filtering_parametric_fit(counts_df, metadata, tol=0.02):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_res.csv"),
        index_col=0,
    )

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
        fit_type="parametric",
    )
    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


def test_parametric_trend_fallback(counts_df, metadata):
    """Test that the dispersion trend falls back to a local regression when the parametric fit fails, as in DESeq2."""
    counts_df = counts_df * 2 ** np.arange(10)[::-1]
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", quiet=True)

    with pytest.warns(UserWarning, match="Switching to a local dispersion trend"):
        dds.fit_dispersion_trend()
    assert dds.uns["disp_function_type"] == "local"

    with pytest.warns(UserWarning, match="Switching to a local dispersion trend"):
        dds.vst()
    assert dds.vst_fit_type == "local"


@pytest.mark.parametrize("fit_type", ["mean", "local"])
def test_deseq_independent_filtering_curve_fit(fit_type, counts_df, metadata, tol=0.02):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error, with a mean or a local fit."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(
        os.path.join(test_path, f"data/single_factor/r_test_res_{fit_type}_curve.csv"),
        index_col=0,
    )

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
        fit_type=fit_type,
    )
    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


def test_parametric_trend_min_disp():
    """Test that the parametric trend is fitted without the genes whose gene-wise dispersion is at its lower bound, as in DESeq2."""
    rng = np.random.default_rng(0)
    means = np.repeat(rng.lognormal(5, 1, (8, 300)), 2, axis=0)
    counts = rng.poisson(means)
    counts[:, :60] = rng.negative_binomial(5, 5 / (5 + means[:, :60]))
    samples = [f"sample{i}" for i in range(16)]
    counts_df = pd.DataFrame(counts, index=samples, columns=[f"gene{i}" for i in range(300)])
    metadata = pd.DataFrame({"condition": ["A", "B"] * 8, "donor": np.repeat(list("abcdefgh"), 2)}, index=samples)
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~donor + condition", quiet=True)

    dds.fit_dispersion_trend()

    assert (dds.var["genewise_dispersions"] == dds.min_disp).mean() > 0.5
    assert dds.uns["disp_function_type"] == "parametric"


def test_parametric_trend_single_count_gene():
    """Test that a gene with a single positive count does not change the parametric trend, as in DESeq2."""
    rng = np.random.default_rng(1)
    means = rng.lognormal(4, 1.5, 100)
    lfcs = rng.normal(0, 0.5, (2, 100))
    lfcs[0] = 0
    disps = 0.05 + 1 / means
    counts = rng.negative_binomial(1 / disps, 1 / (1 + disps * means * np.exp(np.repeat(lfcs, 6, axis=0))))
    samples = [f"sample{i}" for i in range(12)]
    counts_df = pd.DataFrame(counts, index=samples, columns=[f"gene{i}" for i in range(100)])
    counts_df["geneX"] = [0] * 11 + [30]
    metadata = pd.DataFrame({"condition": np.repeat(["A", "B"], 6)}, index=samples)

    trend_coeffs = []
    for genes in [counts_df.columns[:-1], counts_df.columns]:
        dds = DeseqDataSet(counts=counts_df[genes], metadata=metadata, design="~condition", quiet=True)
        dds.fit_dispersion_trend()
        trend_coeffs.append(dds.uns["trend_coeffs"])

    assert trend_coeffs[1] == pytest.approx(trend_coeffs[0])


def test_deseq_without_independent_filtering_parametric_fit(counts_df, metadata, tol=0.02):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error, with a parametric fit and no independent filtering."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_res_no_independent_filtering.csv"),
        index_col=0,
    )

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
        fit_type="parametric",
    )
    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"], independent_filter=False)
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


@pytest.mark.parametrize("alt_hypothesis", ["lessAbs", "greaterAbs", "less", "greater"])
def test_alt_hypothesis(alt_hypothesis, counts_df, metadata, tol=0.02):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error, with the alternative hypothesis test."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(
        os.path.join(test_path, f"data/single_factor/r_test_res_{alt_hypothesis}.csv"),
        index_col=0,
    )

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", n_cpus=2)
    dds.deseq2()

    ds = DeseqStats(
        dds,
        contrast=["condition", "B", "A"],
        lfc_null=-0.5 if alt_hypothesis == "less" else 0.5,
        alt_hypothesis=alt_hypothesis,
        n_cpus=2,
    )
    ds.summary()

    # check that the same p-values are NaN
    assert (ds.results_df.pvalue.isna() == r_res.pvalue.isna()).all()
    assert (ds.results_df.padj.isna() == r_res.padj.isna()).all()

    # Check that the same LFC and Wald statistics are found (up to tol)
    assert (abs(r_res.log2FoldChange - ds.results_df.log2FoldChange) / abs(r_res.log2FoldChange)).max() < tol
    if alt_hypothesis == "lessAbs":
        ds.results_df.stat = ds.results_df.stat.abs()
    assert (abs(r_res.stat - ds.results_df.stat) / abs(r_res.stat)).max() < tol
    # Check for the same pvalue and padj where stat != 0
    assert (
        abs(r_res.pvalue[r_res.stat != 0] - ds.results_df.pvalue[ds.results_df.stat != 0])
        / r_res.pvalue[r_res.stat != 0]
    ).max() < tol


@pytest.mark.parametrize("alt_hypothesis", [None, "lessAbs", "greaterAbs", "less", "greater"])
def test_alt_hypothesis_contrast(alt_hypothesis, counts_df, metadata):
    """Test that lfc_null and the alternative hypothesis apply to the contrast, whichever coefficients of the design it combines."""
    res = []
    for design in ("~condition", '~C(condition, contr.treatment(base="B"))', "~0 + condition"):
        dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, quiet=True)
        dds.deseq2()
        ds = DeseqStats(
            dds,
            contrast=["condition", "B", "A"],
            lfc_null=-0.5 if alt_hypothesis == "less" else 0.5,
            alt_hypothesis=alt_hypothesis,
            quiet=True,
        )
        ds.summary()
        res.append(ds.results_df[["stat", "pvalue"]])

    for other in res[1:]:
        pd.testing.assert_frame_equal(res[0], other, rtol=1e-3)


def test_deseq_no_refit_cooks(counts_df, metadata, tol=0.02):
    """Test that the outputs of the DESeq2 function *without cooks refit* match those of the original R package, up to a tolerance in relative error.
    Note: this is just to check that the workflow runs bug-free, as we expect no outliers in the synthetic dataset.
    """

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(os.path.join(test_path, "data/single_factor/r_test_res.csv"), index_col=0)

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
        refit_cooks=False,
    )
    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


@pytest.mark.parametrize(("design", "is_outlier"), [("~condition", False), ("~group + condition", True)])
def test_cooks_outlier_with_higher_counts(counts_df, metadata, design, is_outlier):
    """Test that a gene with 3 or more samples above its Cook's outlier is kept only for a single two-level factor, as in DESeq2."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, refit_cooks=False, quiet=True)
    dds.deseq2()

    sample = np.argsort(dds.X[:, 0])[dds.n_obs // 2]
    dds.layers["cooks"][:, 0] = 0
    dds.layers["cooks"][sample, 0] = 1e3
    del dds.var["_pvalue_cooks_outlier"]

    assert dds.cooks_outlier().iloc[0] == is_outlier


def test_lfc_shrink_prior_new_all_zeroes(counts_df, metadata):
    """Test that a gene left with only zero counts by outlier replacement does not enter the prior of lfc_shrink."""
    counts_df = counts_df.copy()
    counts_df["gene5"] = 0
    counts_df.iloc[3, 4] = 2000
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", fit_type="mean", quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "B", "A"], quiet=True)
    ds.summary()

    prior_var = ds._fit_prior_var(coeff_idx=1)
    ds.LFC.loc["gene5"] = np.nan

    assert prior_var == ds._fit_prior_var(coeff_idx=1)


def test_lfc_shrink_default_coeff(counts_df, metadata):
    """Test that lfc_shrink shrinks the coefficient tested by the contrast when coeff is not given."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition", quiet=True)
    dds.deseq2()

    res = []
    for coeff in (None, "condition[T.B]"):
        ds = DeseqStats(dds, contrast=["condition", "B", "A"], quiet=True)
        ds.summary()
        ds.lfc_shrink(coeff=coeff)
        res.append(ds.results_df)

    pd.testing.assert_frame_equal(*res)


def test_lfc_shrink_default_coeff_several_coefficients(counts_df, metadata):
    """Test that lfc_shrink without coeff raises a ValueError for a contrast involving several coefficients."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition", quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=np.array([0, 1, 1]), quiet=True)
    ds.summary()

    with pytest.raises(ValueError, match="not a single LFC coefficient"):
        ds.lfc_shrink()


def test_lfc_shrink_reference_level(counts_df, metadata):
    """Test that lfc_shrink without coeff requires the reference level of the contrast to be that of the design."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "A", "B"], quiet=True)
    ds.summary()

    with pytest.raises(ValueError, match="reference level"):
        ds.lfc_shrink()

    ds_B_vs_A = DeseqStats(dds, contrast=["condition", "B", "A"], quiet=True)
    ds_B_vs_A.summary()
    ds_B_vs_A.lfc_shrink()

    dds = DeseqDataSet(
        counts=counts_df, metadata=metadata, design='~C(condition, contr.treatment(base="B"))', quiet=True
    )
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "A", "B"], quiet=True)
    ds.summary()
    ds.lfc_shrink()

    np.testing.assert_allclose(ds.results_df.log2FoldChange, -ds_B_vs_A.results_df.log2FoldChange, atol=1e-3)


def test_lfc_shrink_replaced_counts(counts_df, metadata):
    """Test that lfc_shrink fits a refitted gene on its replaced counts, as apeglm does on the replaceCounts of DESeq2."""
    counts_df = counts_df.copy()
    counts_df.iloc[3, 1] = 2000
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "B", "A"], quiet=True)
    ds.summary()

    ds.lfc_shrink()

    np.testing.assert_allclose(ds.results_df.loc["gene2", ["log2FoldChange", "lfcSE"]], [0.4574, 0.1536], rtol=0.02)


def test_lfc_shrink_new_all_zeroes(counts_df, metadata):
    """Test that lfc_shrink leaves a gene at zero when outlier replacement left it with only zero counts."""
    counts_df = counts_df.copy()
    counts_df["gene5"] = 0
    counts_df.iloc[3, 4] = 2000
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", fit_type="mean", quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "B", "A"], quiet=True)
    ds.summary()

    ds.lfc_shrink()

    assert (ds.results_df.loc["gene5", ["log2FoldChange", "lfcSE"]] == 0).all()


@pytest.mark.parametrize("backend", ["threading", "multiprocessing", "sequential"])
def test_joblib_backends(counts_df, metadata, backend):
    """Test that the joblib backends other than loky give the same results."""
    res = []
    for inference in (DefaultInference(n_cpus=2), DefaultInference(n_cpus=2, backend=backend)):
        dds = DeseqDataSet(counts=counts_df, metadata=metadata, inference=inference, quiet=True)
        dds.deseq2()
        ds = DeseqStats(dds, contrast=["condition", "B", "A"], inference=inference, quiet=True)
        ds.summary()
        ds.lfc_shrink()
        res.append(ds.results_df)

    pd.testing.assert_frame_equal(*res)


def test_lrt_reduced_design_matrix(counts_df, metadata):
    """Test that the likelihood ratio test gives the same results with a reduced formula or design matrix."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition", quiet=True)
    dds.deseq2()

    res = []
    for reduced in ("~group", model_matrix("~group", metadata)):
        ds = DeseqStats(dds, contrast=["condition", "B", "A"], reduced=reduced, quiet=True)
        ds.summary()
        res.append(ds.results_df)

    pd.testing.assert_frame_equal(*res)


def test_lrt_unchanged_by_lfc_shrink(counts_df, metadata):
    """Test that LFC shrinkage leaves the statistics of the likelihood ratio test unchanged."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition", quiet=True)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "B", "A"], reduced="~group", quiet=True)
    ds.summary()
    stats = ds.statistics.copy()

    ds.lfc_shrink(coeff="condition[T.B]")
    ds.run_likelihood_ratio_test()

    pd.testing.assert_series_equal(ds.statistics, stats)


@pytest.mark.parametrize(
    ("design", "reduced"),
    [("~group + condition", "~group + condition"), ("~condition", "~group")],
)
def test_lrt_invalid_reduced(counts_df, metadata, design, reduced):
    """Test that a reduced design that is not nested in the full design with fewer columns raises a ValueError."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, quiet=True)
    dds.deseq2()

    with pytest.raises(ValueError, match="reduced design must"):
        DeseqStats(dds, contrast=["condition", "B", "A"], reduced=reduced, quiet=True)


def test_lrt_lfc_null(counts_df, metadata):
    """Test that a ValueError is raised when lfc_null is used with a likelihood ratio test."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition", quiet=True)
    dds.deseq2()

    with pytest.raises(ValueError, match="only supported by the Wald test"):
        DeseqStats(dds, contrast=["condition", "B", "A"], reduced="~group", lfc_null=1, quiet=True).summary()


def test_lfc_shrinkage(counts_df, metadata, tol=0.02):
    """Test that the outputs of the lfc_shrink function match those of the original R package (starting from the same inputs), up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())
    r_res = pd.read_csv(os.path.join(test_path, "data/single_factor/r_test_res.csv"), index_col=0)
    r_shrunk_res = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_lfc_shrink_res.csv"),
        index_col=0,
    )

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_size_factors.csv"),
        index_col=0,
    ).squeeze()

    r_dispersions = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_dispersions.csv"),
        index_col=0,
    ).squeeze()

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.deseq2()
    dds.obs["size_factors"] = r_size_factors.values
    dds.var["dispersions"] = r_dispersions.values
    dds.varm["LFC"].iloc[:, 1] = r_res.log2FoldChange.values * np.log(2)

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()
    res.SE = r_res.lfcSE * np.log(2)
    res.lfc_shrink(coeff="condition[T.B]")
    shrunk_res = res.results_df

    # Check that the same LFC are found (up to tol)
    assert (abs(r_shrunk_res.log2FoldChange - shrunk_res.log2FoldChange) / abs(r_shrunk_res.log2FoldChange)).max() < tol


def test_lfc_shrinkage_no_apeAdapt(counts_df, metadata, tol=0.02):
    """Test that the outputs of the lfc_shrink function match those of the original R package (starting from the same inputs), up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())
    r_res = pd.read_csv(os.path.join(test_path, "data/single_factor/r_test_res.csv"), index_col=0)
    r_shrunk_res = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_lfc_shrink_no_apeAdapt_res.csv"),
        index_col=0,
    )

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_size_factors.csv"),
        index_col=0,
    ).squeeze()

    r_dispersions = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_test_dispersions.csv"),
        index_col=0,
    ).squeeze()

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.deseq2()
    dds.obs["size_factors"] = r_size_factors.values
    dds.var["dispersions"] = r_dispersions.values
    dds.varm["LFC"].iloc[:, 1] = r_res.log2FoldChange.values * np.log(2)

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()
    res.SE = r_res.lfcSE * np.log(2)
    res.lfc_shrink(coeff="condition[T.B]", adapt=False)
    shrunk_res = res.results_df

    # Check that the same LFC are found (up to tol)
    assert (abs(r_shrunk_res.log2FoldChange - shrunk_res.log2FoldChange) / abs(r_shrunk_res.log2FoldChange)).max() < tol


def test_iterative_size_factors(counts_df, metadata, tol=0.02):
    """Test that the outputs of the iterative size factor method match those of the original R package (starting from the same inputs), up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/single_factor/r_iterative_size_factors.csv"),
        index_col=0,
    ).squeeze()

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds._fit_iterate_size_factors()

    # Check that the same LFC are found (up to tol)
    assert (abs(r_size_factors.values - dds.obs["size_factors"].values) / abs(r_size_factors.values)).max() < tol


def test_lfc_shrinkage_large_counts(counts_df, metadata, tol=0.02):
    """Test that the outputs of the lfc_shrink function match those of the original R package (starting from the same inputs), up to a tolerance in relative error in the presence of a gene with very large counts."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())
    r_res = pd.read_csv(os.path.join(test_path, "data/large_counts/r_test_res.csv"), index_col=0)
    r_shrunk_res = pd.read_csv(
        os.path.join(test_path, "data/large_counts/r_test_lfc_shrink_res.csv"),
        index_col=0,
    )

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/large_counts/r_test_size_factors.csv"),
        index_col=0,
    ).squeeze()

    r_dispersions = pd.read_csv(
        os.path.join(test_path, "data/large_counts/r_test_dispersions.csv"),
        index_col=0,
    ).squeeze()

    counts_df = pd.DataFrame(
        data=[
            [25, 405, 1355, 12558, 489843],
            [28, 480, 2144, 13844, 514571],
            [12, 690, 1919, 15632, 564106],
            [31, 420, 1684, 11513, 556380],
            [34, 278, 3849, 11577, 412551],
            [19, 249, 3086, 7296, 295565],
            [17, 491, 4089, 13805, 280945],
            [15, 251, 2785, 10492, 214062],
        ],
        index=["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"],
        columns=["g1", "g2", "g3", "g4", "g5"],
    )

    metadata_df = pd.DataFrame(
        data=["A", "A", "A", "A", "B", "B", "B", "B"],
        index=["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4"],
        columns=["condition"],
    )

    dds = DeseqDataSet(counts=counts_df, metadata=metadata_df, design="~condition")
    dds.deseq2()

    dds.obs["size_factors"] = r_size_factors.values
    dds.var["dispersions"] = r_dispersions.values
    dds.varm["LFC"].iloc[:, 1] = r_res.log2FoldChange.values * np.log(2)

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()
    res.SE = r_res.lfcSE * np.log(2)
    res.lfc_shrink(coeff="condition[T.B]")
    shrunk_res = res.results_df

    # Check that the same LFC are found (up to tol)
    assert (abs(r_shrunk_res.log2FoldChange - shrunk_res.log2FoldChange) / abs(r_shrunk_res.log2FoldChange)).max() < tol


# Multi-factor tests
@pytest.mark.parametrize("with_outliers", [True, False])
def test_multifactor_deseq(counts_df, metadata, with_outliers, tol=0.04):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    if with_outliers:
        r_res = pd.read_csv(
            os.path.join(test_path, "data/multi_factor/r_test_res_outliers.csv"),
            index_col=0,
        )
    else:
        r_res = pd.read_csv(
            os.path.join(test_path, "data/multi_factor/r_test_res.csv"),
            index_col=0,
        )

    if with_outliers:
        # Introduce outlier counts and a condition level with a single replicate
        counts_df.loc["sample1", "gene1"] = 2000
        counts_df.loc["sample11", "gene7"] = 1000
        metadata.loc["sample1", "condition"] = "C"

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition")
    dds.deseq2()

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()
    res_df = res.results_df

    # Check results
    assert_res_almost_equal(res_df, r_res, tol)


def test_multifactor_lfc_shrinkage(counts_df, metadata, tol=0.02):
    """Test that the outputs of the lfc_shrink function match those of the original R package (starting from the same inputs), up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())
    r_res = pd.read_csv(os.path.join(test_path, "data/multi_factor/r_test_res.csv"), index_col=0)
    r_shrunk_res = pd.read_csv(
        os.path.join(test_path, "data/multi_factor/r_test_lfc_shrink_res.csv"),
        index_col=0,
    )

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/multi_factor/r_test_size_factors.csv"),
        index_col=0,
    ).squeeze()

    r_dispersions = pd.read_csv(
        os.path.join(test_path, "data/multi_factor/r_test_dispersions.csv"), index_col=0
    ).squeeze()

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition")
    dds.deseq2()
    dds.obs["size_factors"] = r_size_factors.values
    dds.var["dispersions"] = r_dispersions.values
    dds.varm["LFC"].iloc[:, 1] = r_res.log2FoldChange.values * np.log(2)

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()
    res.SE = r_res.lfcSE * np.log(2)
    res.lfc_shrink(coeff="condition[T.B]")
    shrunk_res = res.results_df

    # Check that the same LFC found (up to tol)
    assert (abs(r_shrunk_res.log2FoldChange - shrunk_res.log2FoldChange) / abs(r_shrunk_res.log2FoldChange)).max() < tol


# Continuous tests
@pytest.mark.parametrize("with_outliers", [True, False])
def test_continuous_deseq(
    with_outliers,
    tol=0.04,
):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error, with a continuous factor."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    counts_df = pd.read_csv(os.path.join(test_path, "data/continuous/test_counts.csv"), index_col=0).T

    metadata = pd.read_csv(os.path.join(test_path, "data/continuous/test_metadata.csv"), index_col=0)

    # Load R results
    if with_outliers:
        r_res = pd.read_csv(
            os.path.join(test_path, "data/continuous/r_test_res_outliers.csv"),
            index_col=0,
        )
    else:
        r_res = pd.read_csv(os.path.join(test_path, "data/continuous/r_test_res.csv"), index_col=0)

    if with_outliers:
        # Introduce outlier counts and a condition level with a single replicate
        counts_df.loc["sample1", "gene1"] = 2000
        counts_df.loc["sample11", "gene7"] = 1000
        metadata.loc["sample1", "condition"] = "C"

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~group + condition + measurement",
    )
    dds.deseq2()

    contrast_vector = np.zeros(dds.obsm["design_matrix"].shape[1])
    contrast_vector[-1] = 1

    ds = DeseqStats(dds, contrast=contrast_vector)
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


def test_continuous_lfc_shrinkage(tol=0.02):
    """Test that the outputs of the lfc_shrink function match those of the original R package (starting from the same inputs), up to a tolerance in relative error."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(os.path.join(test_path, "data/continuous/r_test_res.csv"), index_col=0)
    r_shrunk_res = pd.read_csv(
        os.path.join(test_path, "data/continuous/r_test_lfc_shrink_res.csv"),
        index_col=0,
    )

    counts_df = pd.read_csv(os.path.join(test_path, "data/continuous/test_counts.csv"), index_col=0).T

    metadata = pd.read_csv(os.path.join(test_path, "data/continuous/test_metadata.csv"), index_col=0)

    r_size_factors = pd.read_csv(
        os.path.join(test_path, "data/continuous/r_test_size_factors.csv"),
        index_col=0,
    ).squeeze()

    r_dispersions = pd.read_csv(
        os.path.join(test_path, "data/continuous/r_test_dispersions.csv"), index_col=0
    ).squeeze()

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~group + condition + measurement",
    )
    dds.deseq2()

    contrast_vector = np.zeros(dds.obsm["design_matrix"].shape[1])
    contrast_vector[-1] = 1

    dds.obs["size_factors"] = r_size_factors.values
    dds.var["dispersions"] = r_dispersions.values
    dds.varm["LFC"].iloc[:, 1] = r_res.log2FoldChange.values * np.log(2)

    res = DeseqStats(dds, contrast=contrast_vector)
    res.summary()
    res.SE = r_res.lfcSE * np.log(2)
    res.lfc_shrink(coeff="measurement")
    shrunk_res = res.results_df

    # Check that the same LFC found (up to tol)
    assert (abs(r_shrunk_res.log2FoldChange - shrunk_res.log2FoldChange) / abs(r_shrunk_res.log2FoldChange)).max() < tol


@pytest.mark.parametrize("low_memory", [True, False])
def test_wide_deseq(
    low_memory,
    tol=0.02,
):
    """Test that the outputs of the DESeq2 function match those of the original R package, up to a tolerance in relative error, on a dataset with more genes than samples."""

    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    counts_df = pd.read_csv(os.path.join(test_path, "data/wide/test_counts.csv"), index_col=0).T

    metadata = pd.read_csv(os.path.join(test_path, "data/wide/test_metadata.csv"), index_col=0)

    # Load R results
    r_res = pd.read_csv(os.path.join(test_path, "data/wide/r_test_res.csv"), index_col=0)

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~group + condition",
        low_memory=low_memory,
    )
    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


def test_contrast(counts_df, metadata):
    """
    Check that the contrasts ['condition', 'B', 'A'] and ['condition', 'A', 'B'] give coherent results (change of sign in LFCs and Wald stats, same (adjusted p-values).
    """

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~group + condition")
    dds.deseq2()

    res_B_vs_A = DeseqStats(dds, contrast=["condition", "B", "A"])
    res_A_vs_B = DeseqStats(dds, contrast=["condition", "A", "B"])
    res_B_vs_A.summary()
    res_A_vs_B.summary()

    # Check that all values correspond, up to signs
    for col in res_B_vs_A.results_df.columns:
        np.testing.assert_array_almost_equal(
            res_B_vs_A.results_df[col].abs().values,
            res_A_vs_B.results_df[col].abs().values,
            decimal=8,
        )

    # Check that the sign of LFCs and stats are inverted
    np.testing.assert_array_almost_equal(
        res_B_vs_A.results_df.log2FoldChange.values,
        -res_A_vs_B.results_df.log2FoldChange.values,
        decimal=8,
    )
    np.testing.assert_array_almost_equal(
        res_B_vs_A.results_df.stat.values, -res_A_vs_B.results_df.stat.values, decimal=8
    )


def test_anndata_init(counts_df, metadata, tol=0.02):
    """
    Test initializing dds with an AnnData object that already has filled in fields, including with the same names as those used by pydeseq2.
    """
    np.random.seed(42)

    # Make an anndata object
    adata = ad.AnnData(X=counts_df.astype(int), obs=metadata)

    # Put some dummy data in unused fields
    adata.obsm["dummy_metadata"] = np.random.choice(2, adata.n_obs)
    adata.var["dummy_param"] = np.random.randn(adata.n_vars)

    # Put values in the dispersions field
    adata.var["dispersions"] = np.random.randn(adata.n_vars) ** 2

    # Load R data
    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(os.path.join(test_path, "data/single_factor/r_test_res.csv"), index_col=0)

    # Initialize DeseqDataSet from anndata and test results
    dds = DeseqDataSet(adata=adata, design="~condition")
    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


def test_design_matrix_init(counts_df, metadata, tol=0.02):
    """
    Test initializing dds with design matrix.
    """
    np.random.seed(42)

    # Load R data
    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_res = pd.read_csv(os.path.join(test_path, "data/single_factor/r_test_res.csv"), index_col=0)

    # Create a design matrix
    design_matrix = pd.DataFrame(model_matrix("~condition", metadata))

    # Simulate the user picking a different column name
    design_matrix = design_matrix.rename(columns={"condition[T.B]": "condition_B"})

    # Initialize DeseqDataSet from design matrix and test results
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design_matrix)
    dds.deseq2()

    ds = DeseqStats(dds, contrast=np.array([0, 1]))
    ds.summary()

    # Check results
    assert_res_almost_equal(ds.results_df, r_res, tol)


def test_vst(counts_df, metadata, tol=0.02):
    """
    Test the output of VST compared with DESeq2.
    """
    # Load R data
    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_vst = pd.read_csv(os.path.join(test_path, "data/single_factor/r_vst.csv"), index_col=0).T

    r_vst_with_design = pd.read_csv(os.path.join(test_path, "data/single_factor/r_vst_with_design.csv"), index_col=0).T

    # Test blind design
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.vst(use_design=False)
    assert (np.abs(r_vst - dds.layers["vst_counts"]) / r_vst).max().max() < tol

    # Test full design
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.vst(use_design=True)
    assert (np.abs(r_vst_with_design - dds.layers["vst_counts"]) / r_vst_with_design).max().max() < tol


@pytest.mark.parametrize("fit_type", ["mean", "local"])
def test_curve_fit_vst(fit_type, counts_df, metadata, tol=0.02):
    """
    Test the output of VST with ``fitType="mean"`` or ``fitType="local"`` compared with DESeq2.
    """
    # Load R data
    test_path = str(Path(os.path.realpath(tests.__file__)).parent.resolve())

    r_vst = pd.read_csv(os.path.join(test_path, f"data/single_factor/r_{fit_type}_vst.csv"), index_col=0).T

    # Test blind design
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.vst(use_design=False, fit_type=fit_type)
    assert (np.abs(r_vst - dds.layers["vst_counts"]) / r_vst).max().max() < tol


def test_deseq2_norm(counts_df, metadata):
    """Test that deseq2_norm() called on a pandas dataframe outputs the same results as DeseqDataSet.fit_size_factors()"""
    # Fit size factors from DeseqDataSet
    dds = DeseqDataSet(counts=counts_df, metadata=metadata)
    dds.fit_size_factors()
    s1 = dds.obs["size_factors"]

    # Fit size factors from counts directly
    s2 = deseq2_norm(counts_df)[1]

    np.testing.assert_array_almost_equal(
        s1,
        s2,
        decimal=8,
    )


@pytest.fixture
def train_counts(counts_df):
    return counts_df[25:75]


@pytest.fixture
def test_counts(counts_df):
    return counts_df[0:25]


@pytest.fixture
def train_metadata(metadata):
    return metadata[25:75]


@pytest.fixture
def train_dds(train_counts, train_metadata):
    return DeseqDataSet(counts=train_counts, metadata=train_metadata, design="~condition")


def test_deseq2_norm_fit(train_counts):
    # patient from 25 to 75
    logmeans, filtered_genes = deseq2_norm_fit(train_counts)

    # 10 genes
    assert logmeans.shape == (10,)
    assert filtered_genes.shape == (10,)


def test_deseq2_norm_transform(train_counts, test_counts):
    # First fit with some indices
    logmeans, filtered_genes = deseq2_norm_fit(train_counts)

    normed_counts, size_factors = deseq2_norm_transform(test_counts, logmeans, filtered_genes)
    assert isinstance(normed_counts, pd.DataFrame)
    # 25 samples, 10 genes
    assert normed_counts.shape == (25, 10)
    assert size_factors.shape == (25,)


def test_deseq2_norm_transform_zero_counts():
    train = np.array([[10, 20, 30, 40, 50], [12, 18, 33, 41, 45], [9, 25, 28, 39, 55]])
    new = np.array(
        [[11, 21, 29, 42, 48], [0, 0, 0, 40, 50], [0, 20, 30, 40, 50], [0, 0, 0, 0, 0], [np.nan, 20, 30, 40, 50]]
    )
    logmeans, filtered_genes = deseq2_norm_fit(train)
    normed_counts, size_factors = deseq2_norm_transform(new, logmeans, filtered_genes)

    np.testing.assert_allclose(size_factors, [1.0096, 1.0018, 0.9957, np.nan, np.nan], atol=1e-4)
    assert np.isfinite(normed_counts[:3]).all()


def test_vst_fit(train_dds):
    # patient from 25 to 75
    train_dds.vst_fit()

    # the correct attributes are fit
    assert "vst_trend_coeffs" in train_dds.uns
    assert "normed_counts" in train_dds.layers
    assert "size_factors" in train_dds.obs


def test_vst_transform(train_dds, test_counts):
    # First fit with some indices
    train_dds.vst_fit()

    result = train_dds.vst_transform(test_counts.to_numpy())
    assert isinstance(result, np.ndarray)
    # 25 samples, 10 genes
    assert result.shape == (25, 10)


@pytest.mark.parametrize(
    ("dea_fit_type", "vst_fit_type"),
    [
        ("mean", "parametric"),
        ("parametric", "mean"),
        ("parametric", "parametric"),
        ("mean", "mean"),
        ("local", "parametric"),
        ("parametric", "local"),
        ("local", "local"),
    ],
)
def test_vst_blind(train_counts, train_metadata, dea_fit_type, vst_fit_type):
    """Test vst with combinatory dea dea_fit_type and fit_type"""
    train_dds = DeseqDataSet(
        counts=train_counts,
        metadata=train_metadata,
        design="~condition",
        fit_type=dea_fit_type,
    )
    train_dds.deseq2()
    assert {"parametric": "trend_coeffs", "mean": "mean_disp", "local": "local_trend"}[dea_fit_type] in train_dds.uns
    assert "normed_counts" in train_dds.layers
    assert "size_factors" in train_dds.obs
    assert train_dds.fit_type == dea_fit_type

    train_dds.vst(use_design=False, fit_type=vst_fit_type)
    # Check that the dea fit type hasn't changed
    assert train_dds.fit_type == dea_fit_type


def test_vst_transform_no_fit(train_counts, train_metadata, test_counts):
    """Test vst_transform without calling vst_fit()"""
    train_dds = DeseqDataSet(
        counts=train_counts,
        metadata=train_metadata,
        design="~condition",
        fit_type="parametric",
    )
    with pytest.raises(RuntimeError):
        train_dds.vst_transform(test_counts.to_numpy())


def test_write_h5ad(counts_df, metadata, tmp_path):
    """Test that a fitted DeseqDataSet can be written to and read from h5ad."""
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.deseq2()

    path = tmp_path / "dds.h5ad"
    dds.write_h5ad(path)

    dds.vst(use_design=False)
    dds.write_h5ad(path)
    adata = ad.read_h5ad(path)

    for key in ["trend_coeffs", "vst_trend_coeffs"]:
        assert adata.uns[key].keys() == {"a0", "a1"}
        for coeff in ["a0", "a1"]:
            assert adata.uns[key][coeff] == pytest.approx(dds.uns[key][coeff])


def test_stats_on_gene_subset(counts_df, metadata, tmp_path):
    """Test that a gene subset of a fitted dataset and a dataset read from h5ad keep the statistics of the fitted dataset, with a replaced outlier."""
    counts_df = counts_df.copy()
    counts_df.iloc[3, 1] = 2000
    design, genes = "~group + condition", ["gene2", "gene3"]
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design=design, quiet=True)
    dds.deseq2()
    subset = dds[:, genes].copy()
    dds.write_h5ad(tmp_path / "dds.h5ad")

    def results(dds, reduced):
        ds = DeseqStats(dds, contrast=["condition", "B", "A"], reduced=reduced, quiet=True)
        ds.summary()
        ds.lfc_shrink(adapt=False)
        return ds.results_df.loc[genes, ["log2FoldChange", "lfcSE", "stat", "pvalue"]]

    for adata in (subset, ad.read_h5ad(tmp_path / "dds.h5ad")):
        rewrapped = DeseqDataSet(adata=adata, design=design, quiet=True)
        for reduced in (None, "~group"):
            pd.testing.assert_frame_equal(results(rewrapped, reduced), results(dds, reduced))


def assert_res_almost_equal(py_res, r_res, tol=0.02):
    # check that the same p-values are NaN
    assert (py_res.pvalue.isna() == r_res.pvalue.isna()).all()
    assert (py_res.padj.isna() == r_res.padj.isna()).all()

    # Check that the same LFC, p-values and adjusted p-values are found (up to tol)
    assert (abs(r_res.log2FoldChange - py_res.log2FoldChange) / abs(r_res.log2FoldChange)).max() < tol
    assert (abs(r_res.pvalue - py_res.pvalue) / r_res.pvalue).max() < tol
    assert (abs(r_res.padj - py_res.padj) / r_res.padj).max() < tol
