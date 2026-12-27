"""Cook's distances for the detection of count outliers, as in DESeq2 (>= 1.55.17).

Arrays are samples x genes, as the counts of a :class:`DeseqDataSet <pydeseq2.dds.DeseqDataSet>`.
"""

from collections.abc import Callable

import numpy as np
from scipy.special import gammaln  # type: ignore
from scipy.special import polygamma  # type: ignore


def design_leverage(design_matrix: np.ndarray) -> np.ndarray:
    """Leverage of each sample in the design.

    The diagonal of the hat matrix :math:`X (X^t X)^{-1} X^t` of the design matrix (without the GLM weights).

    Parameters
    ----------
    design_matrix
        Design matrix (samples x coefficients), of full rank.

    Returns
    -------
    The leverage of each sample.
    """
    q, _ = np.linalg.qr(np.asarray(design_matrix, dtype=float))
    return (q**2).sum(axis=1)


def cooks_eligible(design_matrix: np.ndarray, max_leverage: float = 1 / 3) -> np.ndarray:
    """Return the samples whose counts can be flagged as outliers by Cook's distance.

    These are the samples with a leverage in the design of at most ``max_leverage``, so that the fitted value of the
    sample does not depend too much on the sample itself.
    For a sample in a cell of :math:`n` samples with the same row of the design matrix, in a design with only factors
    and all their interactions, the leverage is :math:`1/n`, so these are the samples in a cell of 3 or more.

    Parameters
    ----------
    design_matrix
        Design matrix (samples x coefficients), of full rank.
    max_leverage
        Maximum leverage of an eligible sample.

    Returns
    -------
    A boolean array, whether each sample is eligible.
    """
    # The tolerance allows for floating point error.
    return design_leverage(design_matrix) <= max_leverage + 1e-8


def asymptotic_dispersion(genewise_dispersions: np.ndarray, base_mean: np.ndarray) -> float:
    """Dispersion of a typical gene at high counts, for the scale of robust residuals.

    The median of the gene-wise dispersions over the genes with a mean of normalized counts above the median.
    The fitted trend is not used, as it is a mean over genes and so is inflated by genes with outliers.

    Parameters
    ----------
    genewise_dispersions
        Gene-wise dispersion estimates of the non-zero genes.
    base_mean
        Means of normalized counts of the non-zero genes.

    Returns
    -------
    The dispersion, or zero if there is no gene-wise dispersion estimate.
    """
    ok = ~np.isnan(genewise_dispersions) & ~np.isnan(base_mean) & (base_mean > 0)
    if not ok.any():
        return 0.0
    ok &= base_mean >= np.median(base_mean[ok])
    return float(np.median(genewise_dispersions[ok]))


def _weighted_least_squares(
    design_matrix: np.ndarray, weights: np.ndarray, y: np.ndarray, ridge: float = 0.0, chunk_size: int = 2**22
) -> np.ndarray:
    """Solve the weighted least squares problem of each gene, with an optional ridge penalty.

    The matrices :math:`X^t W X` of all genes are obtained with one matrix product, of the weights with the products of
    pairs of columns of the design matrix (much faster than computing them one gene at a time). Genes are processed in
    chunks, so that each temporary array has at most about ``chunk_size`` elements.

    Parameters
    ----------
    design_matrix
        Design matrix (samples x coefficients).
    weights
        Weights (samples x genes).
    y
        Responses (samples x genes).
    ridge
        Ridge penalty added to the diagonal of :math:`X^t W X`.
    chunk_size
        Approximate maximum number of elements of a temporary array.

    Returns
    -------
    Coefficients (coefficients x genes).
    """
    X = design_matrix
    m, p = X.shape
    pairs = (X[:, :, None] * X[:, None, :]).reshape(m, p * p)
    beta = np.empty((p, y.shape[1]))
    step = max(1, chunk_size // (p * p))
    for start in range(0, y.shape[1], step):
        genes = slice(start, start + step)
        lhs = (weights[:, genes].T @ pairs).reshape(-1, p, p)
        if ridge:
            lhs += ridge * np.eye(p)
        rhs = (weights[:, genes] * y[:, genes]).T @ X
        beta[:, genes] = np.linalg.solve(lhs, rhs[..., None])[..., 0].T
    return beta


def huber_regression(
    y: np.ndarray,
    design_matrix: np.ndarray,
    alpha0: float,
    k: float = 1.345,
    maxiter: int = 50,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Huber M-estimator regression of each gene on the design matrix.

    Fitted by iteratively reweighted least squares, starting at the least squares fit.
    The scale of each count is model-based, on the log2 scale: :math:`\sqrt{1/\mu + \alpha_0} / \log 2`, with
    :math:`\mu` the back-transformed fitted value (so it is updated during the iterations).

    Parameters
    ----------
    y
        Log2 normalized counts plus one (samples x genes).
    design_matrix
        Design matrix (samples x coefficients).
    alpha0
        Dispersion in the scale, see :func:`asymptotic_dispersion`.
    k
        Tuning constant of the Huber weights.
    maxiter
        Maximum number of iterations.
    tol
        Convergence tolerance on the coefficients.

    Returns
    -------
    fitted
        Fitted values (samples x genes).
    scale
        Scale of each count (samples x genes).
    """
    X = np.asarray(design_matrix, dtype=float)

    def scale_of(fit: np.ndarray) -> np.ndarray:
        return np.sqrt(1 / np.maximum(2**fit - 1, 1e-8) + alpha0) / np.log(2)

    beta = np.linalg.solve(X.T @ X, X.T @ y)  # coefficients x genes
    fit = X @ beta
    active = np.arange(y.shape[1])
    for _ in range(maxiter):
        if len(active) == 0:
            break
        ya, fa = y[:, active], fit[:, active]
        w = np.minimum(1, k / np.maximum(np.abs(ya - fa) / scale_of(fa), 1e-8))
        new_beta = _weighted_least_squares(X, w, ya)
        done = np.abs(new_beta - beta[:, active]).max(axis=0) < tol
        beta[:, active] = new_beta
        fit[:, active] = X @ new_beta
        active = active[~done]
    return fit, scale_of(fit)


def cooks_dispersion(
    normed_counts: np.ndarray,
    size_factors: np.ndarray,
    design_matrix: np.ndarray,
    alpha0: float,
    fitted_dispersions: np.ndarray | None = None,
    disp_function: Callable[[np.ndarray], np.ndarray] | None = None,
    prior_disp_var: float | None = None,
    residual_cutoff: float = 3.0,
    min_disp: float = 0.04,
    min_count: float = 5.0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Dispersion used for Cook's distance, which is not inflated by the outlier counts it is used to detect.

    1. A Huber M-estimator regression of :math:`y = \log_2(\textrm{normalized count} + 1)` on the design matrix, see
       :func:`huber_regression`, with back-transformed fit :math:`\mu`.
    2. A robust mean of the gene, at which the fitted dispersion trend is evaluated (not the mean of normalized counts,
       which an outlier can push to the sparse high end of the mean range): the mean over samples of :math:`\mu`, times
       the ratio of the sum of normalized counts to the sum of :math:`\mu` over the counts kept by the scale of the
       Huber regression. It is bounded below by ``min_count``.
    3. A method of moments dispersion around :math:`\mu`, leaving out counts far from the fit: more than
       ``residual_cutoff`` times the standard deviation of :math:`y` expected for a gene with the dispersion of the
       fitted trend at its robust mean (or of the Huber regression if there is no trend).
    4. A lower bound of ``min_disp``: a dispersion near zero would give a large Cook's distance to any count that
       differs from the fit.
    5. Empirical Bayes shrinkage on the log scale toward the fitted trend at the robust mean, with weight on the
       estimate of :math:`\sigma^2_d / (\sigma^2_d + \psi_1((m - p) / 2))`, :math:`\sigma^2_d` being the prior
       variance of the log dispersions. Skipped if there is no fitted trend or prior variance.

    Parameters
    ----------
    normed_counts
        Normalized counts of the non-zero genes (samples x genes).
    size_factors
        Size factors of the samples.
    design_matrix
        Design matrix (samples x coefficients).
    alpha0
        Dispersion in the scale of the Huber regression, see :func:`asymptotic_dispersion`.
    fitted_dispersions
        Fitted dispersion trend of the genes, used where ``disp_function`` cannot be evaluated.
        If ``None``, the trend is not used.
    disp_function
        Dispersion trend function, evaluated at the robust means.
    prior_disp_var
        Prior variance of the log dispersions.
    residual_cutoff
        Counts farther from the fit (in standard deviations of :math:`y`) are left out of the dispersion estimate.
    min_disp
        Lower bound of the dispersion.
    min_count
        Lower bound of the robust mean.

    Returns
    -------
    dispersions
        Dispersion of each gene.
    keep
        Whether each count was kept in the dispersion estimate (samples x genes).
    """
    m, p = design_matrix.shape
    nf = np.asarray(size_factors, dtype=float)[:, None]
    y = np.log2(normed_counts + 1)
    fit, fit_scale = huber_regression(y, design_matrix, alpha0)
    mu = np.maximum(2**fit - 1, 0)

    trend = None
    if fitted_dispersions is not None:
        # fitted trend at the robust mean of each gene
        kept = np.abs(y - fit) / fit_scale <= residual_cutoff
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = (normed_counts * kept).sum(axis=0) / (mu * kept).sum(axis=0)
        ratio[~np.isfinite(ratio)] = 1
        robust_mean = np.maximum(mu.mean(axis=0) * ratio, min_count)
        trend = np.asarray(fitted_dispersions, dtype=float).copy()
        if disp_function is not None:
            try:
                at_robust_mean = np.broadcast_to(np.asarray(disp_function(robust_mean), dtype=float), trend.shape)
            except (ValueError, TypeError, KeyError):
                at_robust_mean = trend
            good = np.isfinite(at_robust_mean) & (at_robust_mean > 0)
            trend[good] = at_robust_mean[good]

    s = np.sqrt(1 / np.maximum(mu, 1e-8) + trend) / np.log(2) if trend is not None else fit_scale
    keep = np.abs(y - fit) / s <= residual_cutoff
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = (((normed_counts - mu) ** 2 - mu / nf) * keep).sum(axis=0) / (mu**2 * keep).sum(axis=0)
    alpha[~np.isfinite(alpha)] = min_disp
    alpha = np.maximum(alpha, min_disp)
    if trend is not None and prior_disp_var is not None:
        w = prior_disp_var / (prior_disp_var + polygamma(1, (m - p) / 2)) if m > p else 0.0
        alpha = np.exp(w * np.log(alpha) + (1 - w) * np.log(trend))
    return alpha, keep


def _weighted_nb_irls(
    counts: np.ndarray,
    size_factors: np.ndarray,
    design_matrix: np.ndarray,
    disp: np.ndarray,
    weights: np.ndarray,
    ridge: float = 1e-6,
    tol: float = 1e-8,
    maxiter: int = 100,
    min_mu: float = 0.5,
    large: float = 30.0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Fit negative binomial GLMs with observation weights, by IRLS, for several genes at once.

    As ``fitBeta`` in DESeq2, used by :func:`masked_cooks` with weight zero for the counts to leave out.
    Starts at the least squares fit of :math:`\log(K/s + 0.1)`. A gene fails if a coefficient exceeds ``large`` in
    absolute value or if it does not converge within ``maxiter`` iterations. Converged genes are dropped from the
    iterations.

    Parameters
    ----------
    counts
        Raw counts (samples x genes).
    size_factors
        Size factors of the samples (samples x 1).
    design_matrix
        Design matrix (samples x coefficients).
    disp
        Dispersion of each gene, held fixed.
    weights
        Observation weights (samples x genes).
    ridge
        Ridge penalty on the coefficients, for numerical stability.
    tol
        Convergence tolerance on the relative change of the deviance.
    maxiter
        Maximum number of iterations.
    min_mu
        Lower bound of the fitted means.
    large
        A gene fails if a coefficient exceeds this value in absolute value (natural log scale).

    Returns
    -------
    beta
        Coefficients (coefficients x genes).
    ok
        Whether the fit of each gene converged.
    """
    X = design_matrix
    n_genes = counts.shape[1]
    beta = np.linalg.lstsq(X, np.log(counts / size_factors + 0.1), rcond=None)[0]
    ok = np.zeros(n_genes, dtype=bool)
    failed = np.zeros(n_genes, dtype=bool)
    dev_old = np.zeros(n_genes)
    active = np.arange(n_genes)
    size = 1 / disp
    mu = np.maximum(size_factors * np.exp(X @ beta), min_mu)
    for t in range(maxiter):
        if len(active) == 0:
            break
        ka, mua, wa = counts[:, active], mu[:, active], weights[:, active]
        w = wa * mua / (1 + disp[active] * mua)
        z = np.log(mua / size_factors) + (ka - mua) / mua
        new_beta = _weighted_least_squares(X, w, z, ridge=ridge)
        too_large = (np.abs(new_beta) > large).any(axis=0)
        beta[:, active] = new_beta
        new_mu = np.maximum(size_factors * np.exp(X @ new_beta), min_mu)
        mu[:, active] = new_mu
        sa = size[active]
        logpmf = (
            gammaln(ka + sa)
            - gammaln(sa)
            - gammaln(ka + 1)
            + sa * np.log(sa / (sa + new_mu))
            + ka * np.log(new_mu / (sa + new_mu))
        )
        dev = -2 * (wa * logpmf).sum(axis=0)
        conv_test = np.abs(dev - dev_old[active]) / (np.abs(dev) + 0.1)
        bad = too_large | np.isnan(conv_test)
        conv = ~bad & (t > 0) & (conv_test < tol) & (t + 1 < maxiter)
        failed[active[bad]] = True
        ok[active[conv]] = True
        dev_old[active] = dev
        active = active[~(bad | conv)]
    ok &= ~failed
    return beta, ok


def masked_cooks(
    counts: np.ndarray,
    size_factors: np.ndarray,
    design_matrix: np.ndarray,
    hat_diagonals: np.ndarray,
    keep: np.ndarray,
    dispersions: np.ndarray,
    z: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Cook's distance against a fit to the other samples, for the counts left out of the Cook's dispersion estimate.

    1. For each gene with such counts, the negative binomial GLM is fit with weight 0 for those counts (and the
       dispersion held fixed). This gives the expected count :math:`\mu_0` of each sample from the other samples, of at
       least one normalized count.
    2. The standard error of :math:`\log \mu_0`, from the same fit: :math:`se^2 = x^t (X^t W X)^{-1} x` with
       :math:`W = \mu_0 / (1 + \alpha \mu_0)` over the kept counts.
    3. A count above :math:`\mu_0` is compared with the upper bound :math:`\mu_0 e^{z \cdot se}`, a count below with the
       lower bound :math:`\mu_0 e^{-z \cdot se}`, so that the uncertainty of :math:`\mu_0` does not by itself flag a
       count.
    4. Cook's distance with the count's distance from that bound:
       :math:`(K - b)^2 / (b + \alpha b^2) / p \cdot H`, where :math:`H` replaces :math:`H / (1 - H)^2` as the distance
       is from a fit without the count.

    Parameters
    ----------
    counts
        Raw counts of the non-zero genes (samples x genes).
    size_factors
        Size factors of the samples.
    design_matrix
        Design matrix (samples x coefficients).
    hat_diagonals
        Hat matrix diagonals of the GLM fit (samples x genes).
    keep
        Whether each count was kept in the Cook's dispersion estimate (samples x genes).
    dispersions
        Dispersions of the GLM fit of the genes.
    z
        Number of standard errors of the bounds.

    Returns
    -------
    genes
        Indices of the genes with left-out counts.
    cooks
        Cook's distances of these genes (samples x genes), zero for the counts that were kept, for failed fits and for
        counts within the bound.
    """
    genes = np.flatnonzero((~keep).any(axis=0) & np.isfinite(dispersions) & (dispersions > 0))
    if len(genes) == 0:
        return genes, np.zeros((counts.shape[0], 0))
    X = np.asarray(design_matrix, dtype=float)
    p = X.shape[1]
    K = counts[:, genes].astype(float)
    nf = np.asarray(size_factors, dtype=float)[:, None]
    H = hat_diagonals[:, genes]
    alpha = dispersions[genes]
    w = keep[:, genes].astype(float)

    beta, ok = _weighted_nb_irls(K, nf, X, alpha, w)
    with np.errstate(over="ignore"):
        mu0 = np.maximum(nf * np.exp(X @ beta), nf)
    W = w * mu0 / (1 + alpha * mu0)
    se = np.full(K.shape, np.nan)
    for i in np.flatnonzero(ok):
        try:
            V = np.linalg.inv((X.T * W[:, i]) @ X)
        except np.linalg.LinAlgError:
            continue
        se[:, i] = np.sqrt(np.maximum(((X @ V) * X).sum(axis=1), 0))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        bound = np.where(K > mu0, mu0 * np.exp(z * se), mu0 * np.exp(-z * se))
        cooks = (K - bound) ** 2 / (bound + alpha * bound**2) / p * H
    cooks[keep[:, genes] | ((K > mu0) != (K > bound)) | ~np.isfinite(cooks)] = 0
    return genes, cooks
