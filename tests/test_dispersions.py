import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

from pydeseq2 import dispersions


@pytest.mark.parametrize("optimizer", ["BFGS", "L-BFGS-B"])
@pytest.mark.parametrize("cr_reg", [False, True])
@pytest.mark.parametrize("prior_reg", [False, True])
def test_dispersion_fallback_preserves_objective(monkeypatch, optimizer, cr_reg, prior_reg):
    counts = np.array([1, 2, 4, 8, 2, 10, 15, 30])
    design = np.column_stack([np.ones(8), np.repeat([0, 1], 4)])
    mu = np.repeat([5.0, 15.0], 4)
    alpha_hat, prior_var = 0.05, 0.03
    bounds = np.log([1e-4, 10.0])
    monkeypatch.setattr(dispersions, "minimize", lambda *args, **kwargs: OptimizeResult(success=False))

    def objective(log_alpha):
        alpha = np.exp(log_alpha)
        loss = -nbinom.logpmf(counts, 1 / alpha, 1 / (1 + mu * alpha)).sum()
        if cr_reg:
            weights = mu / (1 + mu * alpha)
            loss += 0.5 * np.linalg.slogdet((design.T * weights) @ design)[1]
        if prior_reg:
            loss += (log_alpha - np.log(alpha_hat)) ** 2 / (2 * prior_var)
        return loss

    expected = minimize_scalar(objective, bounds=bounds, method="bounded")
    actual, converged = dispersions.fit_alpha_mle(
        counts,
        design,
        mu,
        alpha_hat,
        1e-4,
        10.0,
        prior_disp_var=prior_var,
        cr_reg=cr_reg,
        prior_reg=prior_reg,
        optimizer=optimizer,
    )

    assert expected.success and not converged
    assert np.log(actual) == pytest.approx(expected.x, abs=0.002)
    assert objective(np.log(actual)) <= expected.fun + 1e-4


def test_fit_alpha_mle_lower_bound():
    """Test that the dispersion of counts with no overdispersion is fitted at its lower bound."""
    counts = np.array([10, 11, 9, 10, 20, 21, 19, 20])
    design = np.column_stack([np.ones(8), np.repeat([0, 1], 4)])

    alpha, _ = dispersions.fit_alpha_mle(counts, design, np.repeat([10.0, 20.0], 4), 0.05, 1e-8, 10.0)

    assert alpha == 1e-8


def test_fit_alpha_mle_start_at_lower_bound():
    """Test that a dispersion fit starting at its lower bound, where the gradient wrt log(alpha) is ~0, is refit with the grid search, as in DESeq2 (>= 1.55.18)."""
    counts = np.array([19, 26, 14, 18, 14, 23])
    design = np.column_stack([np.ones(6), np.repeat([0, 1], 3)])
    mu = np.repeat([counts[:3].mean(), counts[3:].mean()], 3)

    alpha, converged = dispersions.fit_alpha_mle(counts, design, mu, 1e-8, 1e-8, 10.0)
    alpha_from_above, _ = dispersions.fit_alpha_mle(counts, design, mu, 1e-3, 1e-8, 10.0)

    assert not converged
    assert alpha == pytest.approx(alpha_from_above, rel=0.01)


def test_trimmed_variance_axis_1():
    x = np.array([[1.0, 2, 30], [4, 5, 6], [70, 8, 9]])
    np.testing.assert_allclose(dispersions.trimmed_variance(x, trim=0, axis=1), 1.51 * np.var(x, axis=1))
