import numpy as np
import pytest

from pydeseq2.datasets import make_example_dataset


def test_make_example_dataset():
    """Test the default simulated dataset: shapes, names, conditions, true values, and no fold changes."""
    dds = make_example_dataset(n=200, m=7, seed=0, quiet=True)
    assert dds.shape == (7, 200)
    assert list(dds.obs_names[:2]) == ["sample1", "sample2"] and dds.var_names[-1] == "gene200"
    assert list(dds.obs["condition"]) == ["A"] * 4 + ["B"] * 3
    assert (dds.var["true_beta"] == 0).all()
    np.testing.assert_allclose(dds.var["true_disp"], 4 / 2 ** dds.var["true_intercept"] + 0.1)
    assert np.issubdtype(np.asarray(dds.X).dtype, np.integer) and (dds.X >= 0).all()
    assert "batch" not in dds.obs and "original_counts" not in dds.layers


def test_make_example_dataset_reproducible():
    """Test that a seed gives the same counts."""
    a = make_example_dataset(n=50, seed=3, outliers=True, quiet=True)
    b = make_example_dataset(n=50, seed=3, outliers=True, quiet=True)
    np.testing.assert_array_equal(a.X, b.X)


def test_make_example_dataset_de_frac():
    """Test that exactly round(de_frac * n) genes have a non-zero fold change."""
    dds = make_example_dataset(n=200, beta_sd=1, de_frac=0.1, seed=0, quiet=True)
    assert (dds.var["true_beta"] != 0).sum() == 20


def test_make_example_dataset_outliers():
    """Test that outliers change only the counts of the outliers, in the direction of the type of their sample."""
    dds = make_example_dataset(n=500, m=12, outliers={"gene_frac": 0.1, "size_log2": 6}, seed=1, quiet=True)
    log2fc = dds.layers["true_outlier_log2fc"]
    is_outlier = log2fc != 0
    assert (is_outlier.any(axis=0)).sum() == 50
    assert (dds.X[~is_outlier] == dds.layers["original_counts"][~is_outlier]).all()
    positive = (dds.obs["outlier_type"] == "positive").to_numpy()
    assert (log2fc[positive] >= 0).all() and (log2fc[~positive] <= 0).all()
    np.testing.assert_allclose(dds.obs["outlier_rate"].sum(), 0.1 * 2)
    # outliers are mostly found by the robust residuals, where there is one (the fitted count is at least 5)
    dds.deseq2()
    dds.add_robust_residuals()
    r = dds.layers["robust_pearson"][is_outlier]
    assert (np.abs(r[~np.isnan(r)]) > 3).mean() > 0.7


def test_make_example_dataset_batch():
    """Test the batch variable: shifted between conditions, and affecting exactly round(gene_frac * n) genes."""
    dds = make_example_dataset(n=300, m=200, batch_effect={"shift": 2}, seed=2, quiet=True)
    batch = dds.obs["batch"].groupby(dds.obs["condition"], observed=True).mean()
    assert batch["B"] - batch["A"] == pytest.approx(2, abs=0.4)
    assert (dds.var["true_batch_beta"] != 0).sum() == 240


def test_make_example_dataset_design_and_errors():
    """Test that keyword arguments go to DeseqDataSet, and that unknown parameters raise an error."""
    dds = make_example_dataset(n=20, batch_effect=True, design="~batch + condition", seed=0, quiet=True)
    assert dds.obsm["design_matrix"].shape[1] == 3
    with pytest.raises(ValueError, match="Unknown parameters of outliers"):
        make_example_dataset(outliers={"geneFrac": 0.1})
    with pytest.raises(ValueError, match="de_frac"):
        make_example_dataset(de_frac=2)
