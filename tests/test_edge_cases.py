import anndata as ad
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from pydeseq2.datasets import load_example_data
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from pydeseq2.glm import irls_solver


def test_zero_genes():
    """Test that genes with only 0 counts are handled by DeseqDataSet et DeseqStats, and that NaNs are returned."""

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    n, m = counts_df.shape

    # Introduce a few genes with fully 0 counts
    np.random.seed(42)
    zero_genes = counts_df.columns[np.random.choice(m, size=m // 3, replace=False)]
    counts_df[zero_genes] = 0

    # Run analysis
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.deseq2()

    # check that the corresponding parameters are NaN
    assert np.isnan(dds.var.loc[zero_genes, "dispersions"]).all()
    assert np.isnan(dds[:, zero_genes].varm["LFC"]).all().all()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()
    results_df = ds.results_df

    # check that the corresponding stats are NaN
    assert (results_df.loc[zero_genes].baseMean == 0).all()
    assert results_df.loc[zero_genes].log2FoldChange.isna().all()
    assert results_df.loc[zero_genes].lfcSE.isna().all()
    assert results_df.loc[zero_genes].stat.isna().all()
    assert results_df.loc[zero_genes].pvalue.isna().all()
    assert results_df.loc[zero_genes].padj.isna().all()


# Tests on the count matrix
@pytest.mark.parametrize("from_adata", [False, True])
@pytest.mark.parametrize("size_factors_fit_type", ["ratio", "poscounts", "iterative"])
def test_nan_counts(size_factors_fit_type, from_adata):
    """Test that genes with NaN counts are ignored, and that NaNs are returned."""
    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    ).astype(float)

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Subset samples for speed
    metadata = metadata.loc[[f"sample{i}" for i in [*range(1, 11), *range(91, 101)]]]
    counts_df = counts_df.loc[metadata.index]

    # Introduce NaNs in a few genes
    nan_genes = counts_df.columns[[1, 5]]
    counts_df.loc["sample1", nan_genes[0]] = np.nan
    counts_df[nan_genes[1]] = np.nan

    def run_analysis(counts):
        kwargs = (
            {"adata": ad.AnnData(X=counts, obs=metadata)} if from_adata else {"counts": counts, "metadata": metadata}
        )
        dds = DeseqDataSet(**kwargs, design="~condition", size_factors_fit_type=size_factors_fit_type)
        dds.deseq2()
        ds = DeseqStats(dds, contrast=["condition", "B", "A"])
        ds.summary()
        return dds, ds.results_df

    with pytest.warns(UserWarning, match="The count matrix contains NaNs"):
        dds, results_df = run_analysis(counts_df)

    # check that the corresponding parameters and stats are NaN
    assert np.isnan(dds.var.loc[nan_genes, "dispersions"]).all()
    assert np.isnan(dds[:, nan_genes].varm["LFC"]).all().all()
    assert results_df.loc[nan_genes].isna().all().all()

    # check that the other genes are fitted as if the NaN genes were not there
    _, expected_results_df = run_analysis(counts_df.drop(columns=nan_genes))
    pd.testing.assert_frame_equal(results_df.drop(index=nan_genes), expected_results_df)


def test_nan_counts_zero_inflated():
    """Test that size factors are fitted iteratively when each gene has a zero or a NaN."""
    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    ).astype(float)

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Subset samples for speed
    metadata = metadata.loc[[f"sample{i}" for i in [*range(1, 11), *range(91, 101)]]]
    counts_df = counts_df.loc[metadata.index]

    # Each gene has a zero, except the first one which only has NaNs
    counts_df.loc["sample1"] = 0
    counts_df[counts_df.columns[0]] = np.nan

    with pytest.warns(UserWarning, match="The count matrix contains NaNs"):
        dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    with pytest.warns(UserWarning, match="Every gene contains at least one zero"):
        dds.fit_size_factors()

    assert np.isfinite(dds.obs["size_factors"]).all()


@pytest.mark.parametrize(("n_samples", "n_genes"), [(0, 2), (2, 0)])
def test_empty_counts(n_samples, n_genes):
    """Test that a ValueError is thrown when the count matrix has no samples or genes."""
    counts_df = pd.DataFrame(np.ones((n_samples, n_genes), dtype=int))
    metadata = pd.DataFrame({"condition": np.arange(n_samples)})

    with pytest.raises(ValueError, match="The count matrix is empty"):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


def test_duplicated_gene_names():
    """Test that a ValueError is thrown when gene names are duplicated."""
    counts_df = pd.DataFrame([[0, 4], [1, 12]], index=["sample1", "sample2"], columns=["gene1", "gene1"])
    metadata = pd.DataFrame({"condition": [0, 1]}, index=["sample1", "sample2"])

    with pytest.warns(UserWarning, match="Variable names are not unique"):
        with pytest.raises(ValueError, match="Gene names must be unique"):
            DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


def test_numeric_counts():
    """Test that a ValueError is thrown when the count matrix contains non-numeric values."""
    counts_df = pd.DataFrame({"gene1": [0, "a"], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, 1]}, index=["sample1", "sample2"])

    with pytest.raises(ValueError):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


def test_integer_counts():
    """Test that a ValueError is thrown when the count matrix contains non-integer values."""
    counts_df = pd.DataFrame({"gene1": [0, 1.5], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, 1]}, index=["sample1", "sample2"])

    with pytest.raises(ValueError):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


def test_non_negative_counts():
    """Test that a ValueError is thrown when the count matrix contains negative values."""
    counts_df = pd.DataFrame({"gene1": [0, -1], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, 1]}, index=["sample1", "sample2"])

    with pytest.raises(ValueError):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


# Tests on the metadata data (design factors)
def test_nan_factors():
    """Test that a warning is thrown when the design factor contains NaNs."""
    counts_df = pd.DataFrame({"gene1": [0, 1], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, np.nan]}, index=["sample1", "sample2"])

    with pytest.raises(ValueError):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


def test_large_covariate():
    """Test that a warning is thrown when a continuous covariate takes large values."""
    counts_df = pd.DataFrame({"gene1": [0, 1, 55, 3], "gene2": [4, 12, 60, 4]}, index=[f"sample{i}" for i in range(4)])
    metadata = pd.DataFrame({"age": [30.0, 45.0, 52.0, 68.0]}, index=counts_df.index)

    with pytest.warns(UserWarning, match=r"The columns \['age'\] of the design matrix"):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~age")


def test_one_factor():
    """Test that a ValueError is thrown when the design factor takes only one value."""
    counts_df = pd.DataFrame({"gene1": [0, 1], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, 0]}, index=["sample1", "sample2"])

    with pytest.warns(UserWarning):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")


def test_rank_deficient_design():
    """Test that a UserWarning is thrown when the design matrix does not have full column rank."""
    counts_df = pd.DataFrame({"gene1": [0, 1], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, 1], "batch": ["A", "B"]}, index=["sample1", "sample2"])

    with pytest.warns(UserWarning):
        DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition + batch")


def test_equal_num_vars_num_samples_design():
    """Test that a ValueError is thrown when fitting dispersions if the design matrix has equal numbers of rows and columns."""
    counts_df = pd.DataFrame(
        {"gene1": [0, 1, 55], "gene2": [4, 12, 60]},
        index=["sample1", "sample2", "sample3"],
    )
    metadata = pd.DataFrame(
        {"condition": [0, 1, 0], "batch": ["A", "B", "B"]},
        index=["sample1", "sample2", "sample3"],
    )

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition + batch")

    dds.fit_size_factors()

    with pytest.raises(ValueError):
        dds.fit_genewise_dispersions()


### Tests when a design matrix is passed directly


def test_matching_samples():
    """Test that a ValueError is thrown when the Index of the design matrix does not match obs."""
    counts_df = pd.DataFrame(
        {"gene1": [0, 1, 55], "gene2": [4, 12, 60]},
        index=["sample1", "sample2", "sample3"],
    )
    metadata = pd.DataFrame(
        {"condition": [0, 1, 0]},
        index=["sample1", "sample2", "sample3"],
    )

    with pytest.raises(ValueError, match="index of the design matrix"):
        design_matrix = pd.DataFrame(
            {"intercept": [1.0, 1.0, 1.0], "condition": [0, 1, 0]},
            index=["sample1", "sample2", "sample5"],
        )
        DeseqDataSet(counts=counts_df, metadata=metadata, design=design_matrix)

    with pytest.raises(ValueError, match="index of the design matrix"):
        design_matrix = pd.DataFrame(
            {"intercept": [1.0, 1.0], "condition": [0, 1]},
            index=["sample1", "sample2"],
        )
        DeseqDataSet(counts=counts_df, metadata=metadata, design=design_matrix)

    with pytest.raises(ValueError, match="index of the design matrix"):
        design_matrix = pd.DataFrame(
            {"intercept": [1.0, 1.0, 1.0, 1.0], "condition": [0, 1, 0, 0]},
            index=["sample1", "sample2", "sample3", "sample4"],
        )
        DeseqDataSet(counts=counts_df, metadata=metadata, design=design_matrix)


def test_lfc_shrinkage_coeff():
    """Test that a KeyError is thrown when attempting to shrink an unexisting LFC coefficient."""

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition")
    dds.deseq2()

    # Check that coeff=None gives the same results as the default
    # coefficient condition_B_vs_A
    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    with pytest.raises(KeyError):
        ds.lfc_shrink(coeff="this_coeff_does_not_exist")


def test_indexes():
    """Test that a ValueError is thrown when the count matrix and the metadata data don't have the same index."""
    counts_df = pd.DataFrame({"gene1": [0, 1], "gene2": [4, 12]}, index=["sample1", "sample2"])
    metadata = pd.DataFrame({"condition": [0, 1]}, index=["sample01", "sample02"])

    with pytest.raises(ValueError):  # Should be raised by AnnData
        DeseqDataSet(
            counts=counts_df,
            metadata=metadata,
            design="~condition",
        )


def test_contrast():
    """Test that KeyErrors/ValueErrors are thrown when invalid contrasts are passed to a DeseqStats."""

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Run analysis
    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition + group",
    )
    dds.deseq2()

    # Too short
    with pytest.raises(IndexError):
        DeseqStats(dds, contrast=["condition", "B"])

    # Unexisting factor
    with pytest.raises(ValueError):
        DeseqStats(dds, contrast=["batch", "Y", "X"])

    # Unexisting factor reference level
    with pytest.raises(ValueError):
        DeseqStats(dds, contrast=["condition", "B", "C"])

    # Unexisting tested level
    with pytest.raises(ValueError):
        DeseqStats(dds, contrast=["condition", "C", "B"])

    # Numerical contrast with the wrong number of elements
    with pytest.raises(ValueError):
        DeseqStats(dds, contrast=np.array([0, 0, 0, 1]))


def test_few_samples():
    """Test that PyDESeq2 runs bug-free on cohorts with less than 3 samples.
    (Check in particular that DeseqDataSet.calculate_cooks() runs).
    TODO: refine this test to check the correctness of the output?
    """

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Subsample two samples for each condition
    samples_to_keep = ["sample1", "sample2", "sample99", "sample100"]
    counts_df = counts_df.loc[samples_to_keep]
    metadata = metadata.loc[samples_to_keep]

    # Introduce an outlier
    counts_df.iloc[0, 0] = 1000

    # Run analysis. Should not throw degrees of freedom warning.
    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
    )

    with pytest.warns(UserWarning):
        dds.deseq2()

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()

    # No sample has 3 or more replicates, so no gene is flagged as an outlier.
    assert not dds.cooks_outlier().any()


def test_few_samples_and_outlier():
    """Test that PyDESeq2 runs bug-free with outliers and a cohort with less than 3 samples.
    TODO: refine this test to check the correctness of the output?
    """

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Subsample two samples for each condition
    samples_to_keep = [
        "sample1",
        "sample2",
        "sample92",
        "sample93",
        "sample94",
        "sample95",
        "sample96",
        "sample97",
        "sample98",
        "sample99",
        "sample100",
    ]

    counts_df = counts_df.loc[samples_to_keep]
    metadata = metadata.loc[samples_to_keep]

    # Introduce outliers
    counts_df.iloc[0, 0] = 1000
    counts_df.iloc[-1, -1] = 1000

    # Run analysis. Should not throw an error.
    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
    )
    dds.deseq2()

    res = DeseqStats(dds, contrast=["condition", "B", "A"])
    res.summary()


def test_single_nonzero_count_gene():
    """Test that a gene with a single non-zero count is not flagged as an outlier, as in DESeq2 (>= 1.55.17).

    The dispersion of its Cook's distance is shrunk toward the trend at its robust mean, of at least 5 normalized counts.
    """
    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Subset samples for speed
    metadata = metadata.loc[[f"sample{i}" for i in [*range(1, 11), *range(91, 101)]]]
    counts_df = counts_df.loc[metadata.index]

    # Add a gene with a single outlier value and zeros elsewhere
    counts_df["geneX"] = 0
    counts_df.loc["sample100", "geneX"] = 100

    dds = DeseqDataSet(
        counts=counts_df,
        metadata=metadata,
        design="~condition",
    )

    dds.deseq2()

    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    assert not dds.cooks_outlier()["geneX"]
    assert not np.isnan(ds.results_df.loc["geneX", "pvalue"])


@pytest.mark.parametrize("kwargs", [{"refit_cooks": True}, {"refit_cooks": False}, {"min_replicates": 7}])
def test_refit_cooks_deprecated(kwargs):
    """Test that refit_cooks, min_replicates and refit() give a DeprecationWarning and have no effect."""
    counts_df = load_example_data(modality="raw_counts", dataset="synthetic", debug=False)
    metadata = load_example_data(modality="metadata", dataset="synthetic", debug=False)
    counts_df = counts_df.copy()
    counts_df.iloc[3, 1] = 2000

    def results(dds):
        dds.deseq2()
        ds = DeseqStats(dds, contrast=["condition", "B", "A"], quiet=True)
        ds.summary()
        return ds.results_df

    with pytest.warns(DeprecationWarning, match="no longer"):
        dds = DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", quiet=True, **kwargs)
    res = results(dds)
    with pytest.warns(DeprecationWarning, match="no longer"):
        dds.refit()

    expected = results(DeseqDataSet(counts=counts_df, metadata=metadata, design="~condition", quiet=True))
    pd.testing.assert_frame_equal(res, expected)
    assert np.isnan(res.loc["gene2", "pvalue"])


def test_zero_inflated():
    """
    Test the pydeseq2 throws a RuntimeWarning when there is at least one zero per gene.
    """

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    # Artificially zero-inflate the data
    # Each gene will have at least one sample with zero counts
    np.random.seed(42)
    idx = np.random.choice(len(counts_df), counts_df.shape[-1])
    counts_df.iloc[idx, :] = 0

    dds = DeseqDataSet(counts=counts_df, metadata=metadata)
    # Will warn that each gene contains a zero
    # and that the parametric curve is not a good fit
    with pytest.warns(UserWarning):
        dds.deseq2()


def test_plot_MA():
    """
    Test that a KeyError is thrown when attempting to run plot_MA without running the statistical analysis first.
    """

    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    dds = DeseqDataSet(counts=counts_df, metadata=metadata)
    dds.deseq2()

    # Initialize a DeseqStats object without runnning the analysis
    ds = DeseqStats(dds, contrast=["condition", "B", "A"])

    with pytest.raises(AttributeError):
        ds.plot_MA()

    # Run the analysis
    ds.summary()
    # Now this shouldn't throw an error
    ds.plot_MA()


def test_plot_ax():
    """Test that plots are drawn on the provided axes, without creating a new figure."""
    counts_df = load_example_data(
        modality="raw_counts",
        dataset="synthetic",
        debug=False,
    )

    metadata = load_example_data(
        modality="metadata",
        dataset="synthetic",
        debug=False,
    )

    dds = DeseqDataSet(counts=counts_df, metadata=metadata)
    dds.deseq2()
    ds = DeseqStats(dds, contrast=["condition", "B", "A"])
    ds.summary()

    _, axes = plt.subplots(ncols=2)
    fignums = plt.get_fignums()
    dds.plot_dispersions(ax=axes[0])
    ds.plot_MA(ax=axes[1])

    assert plt.get_fignums() == fignums
    assert all(ax.collections for ax in axes)


def test_plot_rle():
    """Test that the RLE plot is flat for samples that only differ by their sequencing depth once normalized."""
    counts = np.random.default_rng(42).poisson(100, size=(1, 50)) * np.array([[1], [2], [4]])
    counts_df = pd.DataFrame(counts, index=["a", "b", "c"], columns=[f"gene{i}" for i in range(50)])
    metadata = pd.DataFrame({"condition": ["A", "A", "B"]}, index=counts_df.index)
    dds = DeseqDataSet(counts=counts_df, metadata=metadata, quiet=True)

    _, axes = plt.subplots(ncols=2)
    dds.plot_rle(ax=axes[0])
    dds.plot_rle(normalize=False, ax=axes[1])

    assert [label.get_text() for label in axes[0].get_xticklabels()] == ["a", "b", "c"]
    assert all(np.allclose(line.get_ydata(), 0) for line in axes[0].lines)
    assert not all(np.allclose(line.get_ydata(), 0) for line in axes[1].lines)


def test_irls_fallback_bounds():
    """Test that the optimizer fallback of the IRLS bounds coefficients on the log2 scale."""
    design_matrix = np.column_stack([np.ones(20), np.repeat([0, 1], 10)])
    counts = np.repeat([0.0, 50.0], 10)

    beta, _, _, _ = irls_solver(counts, np.ones(20), design_matrix, disp=0.1, min_beta=-5, max_beta=5, maxiter=1)

    assert beta[1] / np.log(2) == pytest.approx(5)


def test_irls_fallback_zero_counts():
    """Test that the optimizer fallback of the IRLS fits the means of a group of zero counts below min_mu."""
    design_matrix = np.column_stack([np.ones(20), np.repeat([0, 1], 10)])
    counts = np.repeat([0.0, 50.0], 10)

    _, mu, _, _ = irls_solver(counts, np.ones(20), design_matrix, disp=0.1, maxiter=1)

    assert (mu[:10] < 1e-3).all()
