import numpy as np
import pytest

from pydeseq2 import cooks


@pytest.mark.parametrize(("group_sizes", "expected"), [([3, 3], True), ([2, 4], False), ([3, 5], True)])
def test_cooks_eligible_groups(group_sizes, expected):
    """Test that, with groups only, the samples in groups of 3 or more are eligible for flagging."""
    design = np.column_stack([np.ones(sum(group_sizes)), np.repeat([0, 1], group_sizes)])

    eligible = cooks.cooks_eligible(design)

    assert eligible[group_sizes[0] :].all()
    assert eligible[: group_sizes[0]].all() == expected


def test_cooks_eligible_covariate():
    """Test that, with a numeric covariate, the samples with a small leverage are eligible for flagging."""
    x = np.arange(20.0)
    design = np.column_stack([np.ones(20), x])

    leverage = cooks.design_leverage(design)
    eligible = cooks.cooks_eligible(design)

    np.testing.assert_allclose(leverage, 1 / 20 + (x - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    assert eligible.all()
    assert not cooks.cooks_eligible(design[:4]).all()


def test_huber_regression_outlier():
    """Test that the Huber regression of a gene with an outlier stays close to the other counts."""
    y = np.log2(np.array([[100.0], [110.0], [90.0], [105.0], [95.0], [5000.0]]) + 1)
    design = np.ones((6, 1))

    fitted, scale = cooks.huber_regression(y, design, alpha0=0.01)

    assert abs(2 ** fitted[0, 0] - 1 - 100) < 20
    assert scale.shape == y.shape


def test_cooks_dispersion_not_inflated():
    """Test that the Cook's dispersion of a gene is hardly changed by an outlier count, which is left out."""
    rng = np.random.default_rng(0)
    size_factors = np.ones(10)
    design = np.column_stack([np.ones(10), np.repeat([0, 1], 5)])
    normed_counts = rng.negative_binomial(10, 10 / (10 + 200), size=(10, 50)).astype(float)
    with_outlier = normed_counts.copy()
    with_outlier[0, 0] = 5000

    alpha, keep = cooks.cooks_dispersion(normed_counts, size_factors, design, alpha0=0.1)
    alpha_outlier, keep_outlier = cooks.cooks_dispersion(with_outlier, size_factors, design, alpha0=0.1)

    assert not keep_outlier[0, 0]
    assert alpha_outlier[0] == pytest.approx(alpha[0], rel=0.5)
    np.testing.assert_allclose(alpha_outlier[1:], alpha[1:])
    assert (alpha >= 0.04).all()


def test_masked_cooks_flags_large_count():
    """Test that a count far above the other samples of its group has a large Cook's distance against their fit."""
    counts = np.array([[20, 20], [25, 25], [18, 18], [22, 400], [30, 30], [28, 28], [35, 35], [32, 32]], dtype=float)
    design = np.column_stack([np.ones(8), np.repeat([0, 1], 4)])
    keep = np.ones_like(counts, dtype=bool)
    keep[3, 1] = False
    hat_diagonals = np.full_like(counts, 0.25)

    genes, masked = cooks.masked_cooks(counts, np.ones(8), design, hat_diagonals, keep, np.array([0.5, 0.5]))

    np.testing.assert_array_equal(genes, [1])
    assert masked[3, 0] > 1
    assert (np.delete(masked[:, 0], 3) == 0).all()
