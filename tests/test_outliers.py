import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

from pydeseq2.dds import DeseqDataSet
from pydeseq2.outliers import OutlierSummary
from pydeseq2.outliers import outlier_tail_quantiles
from pydeseq2.outliers import robust_gene_fit
from pydeseq2.outliers import sample_groups


def simulate_outliers(n_genes=500, n_per_cell=6, seed=1):
    """Negative binomial counts in a 2 x 2 design, with large counts in sample3 and drop-outs in sample16."""
    rng = np.random.default_rng(seed)
    n_samples = 4 * n_per_cell
    metadata = pd.DataFrame(
        {
            "condition": np.repeat(["A", "B"], 2 * n_per_cell),
            "batch": np.tile(np.repeat(["b1", "b2"], n_per_cell), 2),
        },
        index=[f"sample{i + 1}" for i in range(n_samples)],
    )
    mean = 2 ** rng.normal(7, 2, n_genes)
    mu = mean * 2 ** np.outer(metadata["condition"] == "B", rng.normal(0, 0.5, n_genes))
    disp = 4 / mean + 0.1
    counts = rng.negative_binomial(1 / disp, 1 / (1 + mu * disp))
    if n_samples >= 16:
        counts[2, :25] *= 20
        counts[15, 25:45] = 0
    genes = [f"gene{j + 1}" for j in range(n_genes)]
    return pd.DataFrame(counts, index=metadata.index, columns=genes), metadata


@pytest.fixture(scope="module")
def dds():
    counts, metadata = simulate_outliers()
    counts["zero_gene"] = 0
    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~batch + condition", quiet=True)
    dds.deseq2()
    dds.add_robust_residuals()
    return dds


def test_add_robust_residuals(dds):
    """Test that the robust residuals find the large counts and the drop-outs, and are NaN for an all-zero gene."""
    for layer in ("log2_counts", "log2_robust_fit", "robust_pearson"):
        assert dds.layers[layer].shape == dds.shape
        assert np.isnan(dds.layers[layer][:, -1]).all()
    r = dds.layers["robust_pearson"]
    assert (r[2, :25] > 3).mean() > 0.8
    assert (r[15, 25:45] < -3).mean() > 0.8
    # where the fit is below min_count, the residuals are NaN
    low = 2 ** dds.layers["log2_robust_fit"] - 1 < 5
    assert np.isnan(r[low]).all() and not np.isnan(r[~low & ~np.isnan(dds.layers["log2_robust_fit"])]).any()


def test_add_robust_residuals_needs_dispersions():
    """Test that robust residuals need the gene-wise dispersions."""
    counts, metadata = simulate_outliers(n_genes=50)
    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~condition", quiet=True)
    with pytest.raises(KeyError, match="Gene-wise dispersions"):
        dds.add_robust_residuals()


def test_detect_outliers(dds):
    """Test the summary of the outliers: sample3 by Cook's distance and sample16 by drop-outs."""
    summary = dds.detect_outliers()
    assert isinstance(summary, OutlierSummary)
    ps = summary.per_sample
    assert list(ps.columns[:2]) == ["batch", "condition"]
    assert ps["eligible"].all()
    assert summary.n_tested_rows == 500
    assert summary.n_outlier_rows == ps["cooks_total"].max() == ps.loc["sample3", "cooks_total"]
    assert ps.loc["sample3", "cooks_large"] == ps.loc["sample3", "cooks_total"]
    assert ps["robust_dropout"].idxmax() == "sample16"
    assert ps["robust_large"].idxmax() == "sample3"
    assert (ps["robust_total"] == ps["robust_large"] + ps["robust_dropout"]).all()
    assert list(summary.top_samples(1).index) == ["sample3"]
    assert summary.top_samples().shape[0] == 24
    assert list(dds.top_outlier_samples(1).index) == ["sample3"]

    text = str(summary)
    assert "Cook's distance cutoff" in text and "Robust residuals beyond +/-3" in text
    assert "sample3" in text and "b1" in text


@pytest.mark.filterwarnings("ignore:As the residual degrees of freedom is less than 3")
def test_detect_outliers_not_eligible():
    """Test the summary when no sample can be flagged, with 2 replicates per group."""
    counts, metadata = simulate_outliers(n_genes=100, n_per_cell=1)
    counts, metadata = counts.iloc[:4], metadata.iloc[:4].assign(condition=["A", "A", "B", "B"])
    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~condition", quiet=True)
    dds.deseq2()
    summary = dds.detect_outliers()
    assert summary.n_outlier_rows == 0
    assert not summary.per_sample["eligible"].any()
    assert summary.per_sample["cooks_total"].isna().all()
    assert "no sample can be flagged" in str(summary)


def test_pca_robust_residuals(dds):
    """Test that sample3, with many large counts, stands out on the first principal component."""
    pcs, fraction = dds.pca_robust_residuals(n=3)
    assert list(pcs.columns) == ["PC1", "PC2", "PC3"] and pcs.shape == (24, 3)
    assert (np.diff(fraction) <= 0).all() and fraction.sum() < 1
    assert pcs["PC1"].abs().idxmax() == "sample3"


def test_sample_groups():
    """Test that groups are combinations of levels, in the order of the levels."""
    obs = pd.DataFrame({"a": ["y", "x", "y", "x"], "b": pd.Categorical(["2", "1", "1", "2"], categories=["2", "1"])})
    groups = sample_groups(obs, ["a", "b"])
    assert list(groups.categories) == ["x : 2", "x : 1", "y : 2", "y : 1"]
    assert list(groups) == ["y : 2", "x : 1", "y : 1", "x : 2"]


def test_outlier_tail_quantiles(dds):
    """Test that the samples with outliers are labeled, by Cook's distance and by the robust residuals."""
    for kind in ("cooks", "robust"):
        info = outlier_tail_quantiles(dds, kind)
        assert "sample3" in info.index[info["labeled"]]
    info = outlier_tail_quantiles(dds, "robust", n_label=5)
    assert info["labeled"].sum() == 5


def test_robust_gene_fit(dds):
    """Test that the large count of sample3 in gene1 is an outlier, and that the center is robust to it."""
    fit = robust_gene_fit(dds, "gene1")
    assert list(fit.index[fit["outlier"]]) == ["sample3"]
    assert list(fit["group"].unique()) == ["b1 : A", "b1 : B", "b2 : A", "b2 : B"]
    np.testing.assert_allclose(fit["deviation"], fit["y"] - fit["center"])
    group = fit[fit["group"] == "b1 : A"]
    assert group.loc["sample3", "y"] > group["center"].iloc[0] + 3 * group["scale"].iloc[0]


def test_plots(dds):
    """Test that the plots are drawn on the given axes."""
    _, axes = plt.subplots(2, 3)
    assert dds.plot_counts("gene1", ax=axes[0, 0]) is axes[0, 0]
    dds.plot_counts(0, intgroup="condition", normalized=False, log=False, ax=axes[0, 1])
    dds.plot_outlier_ecdf(ax=axes[0, 2])
    dds.plot_outlier_ecdf(kind="robust", labels=False, ax=axes[1, 0])
    dds.plot_outlier_gene("gene1", ax=axes[1, 1])
    assert axes[1, 1].texts[0].get_text().startswith("sample3")
    plt.close("all")


def test_plot_outlier_gene_facets():
    """Test that facet_by gives one panel per quantile bin of a numeric variable."""
    counts, metadata = simulate_outliers(n_genes=100)
    metadata = metadata.assign(depth=np.linspace(0, 1, 24))
    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~condition + depth", quiet=True)
    dds.deseq2()
    axes = dds.plot_outlier_gene("gene1", intgroup="condition", facet_by="depth", nbins=3)
    assert len(axes) == 3
    assert "bin" in robust_gene_fit(dds, "gene1", "condition", facet_by="depth", nbins=3)
    with pytest.raises(ValueError, match="numeric"):
        dds.plot_outlier_gene("gene1", facet_by="condition")
    with pytest.raises(ValueError, match="ax"):
        dds.plot_outlier_gene("gene1", facet_by="depth", ax=axes[0])
    plt.close("all")


def test_plot_counts_numeric():
    """Test that a numeric variable is plotted on the x axis."""
    counts, metadata = simulate_outliers(n_genes=20)
    metadata = metadata.assign(depth=np.linspace(0, 1, 24))
    dds = DeseqDataSet(counts=counts, metadata=metadata, design="~condition", quiet=True)
    ax = dds.plot_counts("gene2", intgroup="depth")
    assert ax.get_xlabel() == "depth"
    plt.close("all")
