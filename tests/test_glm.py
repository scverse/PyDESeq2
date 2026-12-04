"""Unit tests for generalized linear-model helpers."""

import numpy as np
import pytest
from scipy.stats import norm

from pydeseq2.glm import wald_test


@pytest.mark.parametrize("lfc", [-0.5, 0.5])
def test_less_abs_statistic_is_nonnegative(lfc: float) -> None:
    """The equivalence statistic is an inward distance, not a signed effect."""
    pvalue, statistic, standard_error = wald_test(
        design_matrix=np.ones((2, 1)),
        disp=1.0,
        lfc=np.array([lfc]),
        mu=np.ones(2),
        ridge_factor=np.zeros((1, 1)),
        contrast=np.ones(1),
        lfc_null=1.0,
        alt_hypothesis="lessAbs",
    )

    assert standard_error == pytest.approx(1.0)
    assert statistic == pytest.approx(0.5)
    assert pvalue == pytest.approx(norm.sf(0.5))
