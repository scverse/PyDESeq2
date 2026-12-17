import time
import warnings
from typing import Literal

# import anndata as ad
import numpy as np
import pandas as pd
from formulaic_contrasts import FormulaicContrasts  # type: ignore[import-untyped]
from matplotlib.axes import Axes
from scipy.optimize import root_scalar  # type: ignore
from scipy.stats import chi2  # type: ignore
from scipy.stats import false_discovery_control  # type: ignore

from pydeseq2._logging import logger
from pydeseq2.dds import DeseqDataSet
from pydeseq2.default_inference import DefaultInference
from pydeseq2.distributions import nb_nll
from pydeseq2.inference import Inference
from pydeseq2.plotting import make_MA_plot
from pydeseq2.stats import lowess


class DeseqStats:
    """PyDESeq2 statistical tests for differential expression.

    Implements p-value estimation for differential gene expression according to the DESeq2 pipeline :cite:p:`DeseqStats-love2014moderated`.

    Also supports apeGLM log-fold change shrinkage :cite:p:`DeseqStats-zhu2019heavy`.

    P-values come from a Wald test of the contrast, or from a likelihood ratio test against a reduced design when ``reduced`` is given.

    Parameters
    ----------
    dds
        DeseqDataSet for which dispersion and LFCs were already estimated.
    contrast
        Either a list of three strings or a numpy array.
        If a list of three strings, it must be in the following format: ``['variable_of_interest', 'tested_level', 'ref_level']``.
        Names must correspond to the metadata data passed to the DeseqDataSet.
        E.g., ``['condition', 'B', 'A']`` will measure the LFC of 'condition B' compared to 'condition A'.
        If a numpy array, it must be a contrast vector of the same length as the design matrix.
    alpha
        P-value and adjusted p-value significance threshold (usually 0.05).
    cooks_filter
        Whether to filter p-values based on cooks outliers.
    independent_filter
        Whether to perform independent filtering to correct p-value trends.
    prior_LFC_var
        Prior variance for LFCs, used for ridge regularization.
    lfc_null
        The (log2) log fold change under the null hypothesis.
    alt_hypothesis
        The alternative hypothesis for computing wald p-values.
        By default, the normal Wald test assesses deviation of the estimated log fold change from the null hypothesis, as given by ``lfc_null``.
        One of ``["greaterAbs", "lessAbs", "greater", "less"]`` or ``None``.
        The alternative hypothesis corresponds to what the user wants to find rather than the null hypothesis.
    reduced
        Reduced design for a likelihood ratio test, nested in the design of ``dds``.
        Either a formula, e.g. ``"~group"`` to test all the coefficients that ``dds`` adds to it, or a design matrix if ``dds`` was built from one.
        LFCs and their standard errors still refer to ``contrast``.
        If None, p-values come from a Wald test.
    inference
        Implementation of inference routines object instance.
        If None, a :class:`DefaultInference <pydeseq2.default_inference.DefaultInference>` is used.
    quiet
        Suppress the printed results, and the status updates that are otherwise logged at the info level.

    Attributes
    ----------
    base_mean
        Genewise means of normalized counts.
    lfc_null
        The (log2) log fold change under the null hypothesis.
    alt_hypothesis
        The alternative hypothesis for computing wald p-values.
    contrast_vector
        Vector encoding the contrast (variable being tested).
    contrast_idx
        Index of the LFC column corresponding to the variable being tested.
    design_matrix
        A DataFrame with experiment design information (to split cohorts).
        Indexed by sample barcodes.
        Depending on the contrast that is provided to the DeseqStats object, it may differ from the DeseqDataSet design matrix, as the reference level may need to be adapted.
    LFC
        Estimated log-fold change between conditions and intercept, in natural log scale.
    SE
        Standard LFC error.
    reduced_design_matrix
        Design matrix of the reduced model, if ``reduced`` is given.
    statistics
        Wald or likelihood ratio statistics.
    p_values
        P-values estimated from the statistics.
    padj
        P-values adjusted for multiple testing.
    results_df
        Summary of the statistical analysis.
    shrunk_LFCs
        Whether LFCs are shrunk.
    n_processes
        Number of threads to use for multiprocessing.
    quiet
        Suppress the printed results, and the status updates that are otherwise logged at the info level.

    References
    ----------
    .. bibliography::
        :keyprefix: DeseqStats-
    """

    def __init__(
        self,
        dds: DeseqDataSet,
        contrast: list[str] | np.ndarray,
        alpha: float = 0.05,
        cooks_filter: bool = True,
        independent_filter: bool = True,
        prior_LFC_var: np.ndarray | None = None,
        lfc_null: float = 0.0,
        alt_hypothesis: (Literal["greaterAbs", "lessAbs", "greater", "less"] | None) = None,
        reduced: str | pd.DataFrame | None = None,
        inference: Inference | None = None,
        quiet: bool = False,
        n_cpus: int | None = None,
    ) -> None:
        assert "LFC" in dds.varm, "Please provide a fitted DeseqDataSet by first running the `deseq2` method."

        self.dds = dds

        self.alpha = alpha
        self.cooks_filter = cooks_filter
        self.independent_filter = independent_filter
        self.base_mean = self.dds.var["_normed_means"].copy()
        self.prior_LFC_var = prior_LFC_var

        if lfc_null < 0 and alt_hypothesis in {"greaterAbs", "lessAbs"}:
            raise ValueError(
                f"The alternative hypothesis being {alt_hypothesis}, please provide a",
                f"positive lfc_null value (got {lfc_null}).",
            )
        self.lfc_null = lfc_null
        self.alt_hypothesis = alt_hypothesis

        # Initialize the design matrix and LFCs. If the chosen reference level are the
        # same as in dds, keep them unchanged. Otherwise, change reference level.
        self.design_matrix = self.dds.obsm["design_matrix"].copy()
        self.LFC = self.dds.varm["LFC"].copy()

        # Check the validity of the contrast (if provided) or build it.
        self.contrast: list[str] | np.ndarray
        if contrast is None:
            raise ValueError(
                """Default contrasts are no longer supported.
                The "contrast" argument must be provided."""
            )
        elif isinstance(contrast, np.ndarray):
            if contrast.shape[0] != self.dds.obsm["design_matrix"].shape[1]:
                raise ValueError("The contrast vector must have the same length as the design matrix.")
            self.contrast = contrast
            self.contrast_vector = contrast
        else:
            self.contrast = contrast
            self._build_contrast_vector()

        self.reduced = reduced
        if reduced is not None:
            self._build_reduced_design_matrix(reduced)

        # Set a flag to indicate that LFCs are unshrunk
        self.shrunk_LFCs = False
        self.quiet = quiet

        if inference:
            if n_cpus:
                if hasattr(inference, "n_cpus"):
                    inference.n_cpus = n_cpus
                else:
                    warnings.warn(
                        "The provided inference object does not have an n_cpus attribute, cannot override `n_cpus`.",
                        UserWarning,
                        stacklevel=2,
                    )

        # Initialize the inference object.
        self.inference = inference or DefaultInference(n_cpus=n_cpus)

        # If the `refit_cooks` attribute of the dds object is True, check that outliers
        # were actually refitted.
        if self.dds.refit_cooks and "replaced" not in self.dds.var:
            raise AttributeError(
                "dds has 'refit_cooks' set to True but Cooks outliers have not been "
                "refitted. Please run 'dds.refit()' first or set 'dds.refit_cooks' "
                "to False."
            )

    @property
    def variables(self):
        """Get the names of the variables used in the model definition."""
        return self.dds.variables

    def summary(
        self,
        **kwargs,
    ) -> None:
        """Run the statistical analysis.

        The results are stored in the ``results_df`` attribute.

        Parameters
        ----------
        **kwargs
            Keyword arguments: providing new values for ``lfc_null`` or ``alt_hypothesis`` will override the corresponding ``DeseqStat`` attributes.
        """
        new_lfc_null = kwargs.get("lfc_null", "default")
        new_alt_hypothesis = kwargs.get("alt_hypothesis", "default")

        rerun_summary = False
        if new_lfc_null == "default":
            lfc_null = self.lfc_null
        else:
            lfc_null = new_lfc_null
        if new_alt_hypothesis == "default":
            alt_hypothesis = self.alt_hypothesis
        else:
            alt_hypothesis = new_alt_hypothesis
        if lfc_null < 0 and alt_hypothesis in {"greaterAbs", "lessAbs"}:
            raise ValueError(
                f"The alternative hypothesis being {alt_hypothesis}, please provide a",
                f"positive lfc_null value (got {lfc_null}).",
            )
        if self.reduced is not None and (lfc_null != 0 or alt_hypothesis is not None):
            raise ValueError(
                "lfc_null and alt_hypothesis are only supported by the Wald test, not with a reduced design."
            )

        if not hasattr(self, "p_values") or self.lfc_null != lfc_null or self.alt_hypothesis != alt_hypothesis:
            # Estimate p-values with Wald test
            self.lfc_null = lfc_null
            self.alt_hypothesis = alt_hypothesis
            rerun_summary = True
            self.run_wald_test()
            if self.reduced is not None:
                self.run_likelihood_ratio_test()

        if self.cooks_filter:
            # Filter p-values based on Cooks outliers
            self._cooks_filtering()

        if not hasattr(self, "padj") or rerun_summary:
            if self.independent_filter:
                # Compute adjusted p-values and correct p-value trend
                self._independent_filtering()
            else:
                # Compute adjusted p-values using the Benjamini-Hochberg method, without
                # correcting the p-value trend.
                self._p_value_adjustment()

        # Store the results in a DataFrame, in log2 scale for LFCs.
        self.results_df = pd.DataFrame(index=self.dds.var_names)
        self.results_df["baseMean"] = self.base_mean
        self.results_df["log2FoldChange"] = self.LFC @ self.contrast_vector / np.log(2)
        self.results_df["lfcSE"] = self.SE / np.log(2)
        self.results_df["stat"] = self.statistics
        self.results_df["pvalue"] = self.p_values
        self.results_df["padj"] = self.padj

        if not self.quiet:
            test = "Wald test" if self.reduced is None else "LRT"
            if isinstance(self.contrast, np.ndarray):
                # The contrast vector was directly provided
                print(f"Log2 fold change & {test} p-value, contrast vector: {self.contrast}")
            else:
                # The factor is categorical
                print(f"Log2 fold change & {test} p-value: {self.contrast[0]} {self.contrast[1]} vs {self.contrast[2]}")
            print(self.results_df)

    def run_wald_test(self) -> None:
        """Perform a Wald test.

        Get gene-wise p-values for gene over/under-expression.
        """
        num_vars = self.design_matrix.shape[1]

        # Raise a warning if LFCs are shrunk.
        if self.shrunk_LFCs:
            if not self.quiet:
                logger.warning(
                    "Running Wald test on shrunk LFCs. "
                    "Some sequencing datasets show better performance with the testing "
                    "separated from the use of the LFC prior."
                )

        mu = np.maximum(
            np.exp(self.design_matrix @ self.LFC.T).multiply(self.dds.obs["size_factors"], 0).values, self.dds.min_mu
        )

        # Set regularization factors.
        if self.prior_LFC_var is not None:
            ridge_factor = np.diag(1 / self.prior_LFC_var**2)
        else:
            ridge_factor = np.diag(np.repeat(1e-6, num_vars))

        design_matrix = self.design_matrix.values
        LFCs = self.LFC.values

        if not self.quiet:
            logger.info("Running Wald tests...")
        start = time.time()
        pvals, stats, se = self.inference.wald_test(
            design_matrix=design_matrix,
            disp=self.dds.var["dispersions"].to_numpy(),
            lfc=LFCs,
            mu=mu,
            ridge_factor=ridge_factor,
            contrast=self.contrast_vector,
            lfc_null=np.log(2) * self.lfc_null,  # Convert log2 to natural log
            alt_hypothesis=self.alt_hypothesis,
        )
        end = time.time()
        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

        self.p_values: pd.Series = pd.Series(pvals, index=self.dds.var_names)
        self.statistics: pd.Series = pd.Series(stats, index=self.dds.var_names)
        self.SE: pd.Series = pd.Series(se, index=self.dds.var_names)

        # Account for possible all_zeroes due to outlier refitting in DESeqDataSet
        if self.dds.refit_cooks and self.dds.var["replaced"].sum() > 0:
            self.SE.loc[self.dds.new_all_zeroes_genes] = 0.0
            self.statistics.loc[self.dds.new_all_zeroes_genes] = 0.0
            self.p_values.loc[self.dds.new_all_zeroes_genes] = 1.0

    def run_likelihood_ratio_test(self) -> None:
        """Perform a likelihood ratio test of the design of ``dds`` against the reduced design.

        The reduced model is fitted with the dispersions of the full model, and the statistic, twice the difference of their log-likelihoods, is compared to a chi-squared distribution.
        """
        non_zero_idx = self.dds.non_zero_idx
        counts = self._counts_with_replaced_outliers()
        size_factors = self.dds.obs["size_factors"].to_numpy()
        disp = self.dds.var["dispersions"].to_numpy()[non_zero_idx]

        if not self.quiet:
            logger.info("Running likelihood ratio tests...")
        start = time.time()
        if (self.reduced_design_matrix.values == 1).all():
            mu_reduced = size_factors[:, None] * (counts / size_factors[:, None]).mean(axis=0)
        else:
            _, mu_reduced, _, _ = self.inference.irls(
                counts=counts,
                size_factors=size_factors,
                design_matrix=self.reduced_design_matrix.values,
                disp=disp,
                min_mu=self.dds.min_mu,
                beta_tol=self.dds.beta_tol,
            )
        end = time.time()
        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

        lfc = self.dds.varm["LFC"].to_numpy()[non_zero_idx]
        mu_full = size_factors[:, None] * np.exp(self.dds.obsm["design_matrix"].values @ lfc.T)
        stats = 2 * (nb_nll(counts, mu_reduced, disp) - nb_nll(counts, mu_full, disp))
        df = self.dds.obsm["design_matrix"].shape[1] - self.reduced_design_matrix.shape[1]

        self.statistics = pd.Series(np.nan, index=self.dds.var_names)
        self.p_values = pd.Series(np.nan, index=self.dds.var_names)
        self.statistics.iloc[non_zero_idx] = stats
        self.p_values.iloc[non_zero_idx] = chi2.sf(stats, df)

        if self.dds.refit_cooks and self.dds.var["replaced"].sum() > 0:
            self.statistics.loc[self.dds.new_all_zeroes_genes] = 0.0
            self.p_values.loc[self.dds.new_all_zeroes_genes] = 1.0

    def lfc_shrink(self, coeff: str | None = None, adapt: bool = True) -> None:
        """LFC shrinkage with an apeGLM prior :cite:p:`DeseqStats-zhu2019heavy`.

        Shrinks LFCs using a heavy-tailed Cauchy prior, leaving p-values unchanged.
        Genes that were refitted after outlier replacement are shrunk on their replaced counts, which DESeq2 only does with ``useReplaced=TRUE``.

        Parameters
        ----------
        coeff
            The LFC coefficient to shrink.
            Must be one of the columns of the LFC matrix, which are relative to the reference level of each factor.
            If None, the coefficient tested by ``contrast`` is shrunk, which requires ``contrast`` to be that coefficient alone, e.g. a level against the reference level of its factor.
        adapt
            Whether to use the MLE estimates of LFC to adapt the prior.
            If False, the prior scale is set to 1.
        """
        results_sign = 1
        if coeff is None:
            tested = np.flatnonzero(self.contrast_vector)
            if len(tested) != 1 or np.asarray(self.contrast_vector)[tested[0]] != 1:
                raise ValueError(
                    "The contrast is not a single LFC coefficient, please provide coeff "
                    "or set the reference level of the design, e.g. with '~C(condition, contr.treatment(base=\"B\"))'."
                )
            coeff = self.LFC.columns[tested[0]]
        if coeff not in self.LFC.columns:
            raise KeyError(
                f"The coeff argument '{coeff}' should be one of the LFC columns. "
                f"The available LFC coeffs are {self.LFC.columns[1:]}, "
                "relative to the reference level of the design, which can be set e.g. with "
                "'~C(condition, contr.treatment(base=\"B\"))'."
            )

        coeff_idx = self.LFC.columns.get_loc(coeff)
            # `results_df` holds the contrast tested in `summary()`, so
            # overwriting it with a different coefficient would silently
            # flip (or otherwise corrupt) its log2FoldChange signs. A
            # reversed contrast is fine as long as we negate on write;
            # anything else must be rejected. Before `summary()` there
            # is no results_df to corrupt, and summary() recomputes
            # log2FoldChange from the shrunk LFCs and the contrast.
            if hasattr(self, "results_df"):
                coeff_vector = np.zeros(len(self.LFC.columns))
                coeff_vector[coeff_idx] = 1
                if np.array_equal(self.contrast_vector, -coeff_vector):
                    results_sign = -1
                elif not np.array_equal(self.contrast_vector, coeff_vector):
                    raise ValueError(
                        f"coeff {coeff!r} does not match the contrast "
                        f"{self.contrast!r} tested in summary(), so shrinking "
                        "it would overwrite results_df with log2FoldChanges "
                        "for a different contrast. Re-run summary() with a "
                        "matching contrast, or call lfc_shrink() without "
                        "coeff."
                    )

        design_matrix = self.design_matrix.values
        size = 1.0 / self.dds.var["dispersions"].to_numpy()
        offset = np.log(self.dds.obs["size_factors"]).to_numpy()

        # Set priors
        prior_no_shrink_scale = 15
        prior_scale = 1
        if adapt:
            prior_var = self._fit_prior_var(coeff_idx=coeff_idx)
            prior_scale = np.minimum(np.sqrt(prior_var), 1)

        if not self.quiet:
            logger.info("Fitting MAP LFCs...")
        start = time.time()
        lfcs, inv_hessians, l_bfgs_b_converged_ = self.inference.lfc_shrink_nbinom_glm(
            design_matrix=design_matrix,
            counts=self._counts_with_replaced_outliers(),
            size=size[self.dds.non_zero_idx],
            offset=offset,
            prior_no_shrink_scale=prior_no_shrink_scale,
            prior_scale=prior_scale,
            optimizer="L-BFGS-B",
            shrink_index=coeff_idx,
        )
        end = time.time()
        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

        new_lfc_values = np.array(lfcs)[:, coeff_idx]
        new_se_values = np.array([np.sqrt(np.abs(inv_hess[coeff_idx, coeff_idx])) for inv_hess in inv_hessians])
        nan_mask = ~np.isfinite(new_lfc_values) | ~np.isfinite(new_se_values)

        if nan_mask.any():
            warnings.warn(
                f"{nan_mask.sum()} gene(s) had NaN/infinite values during LFC shrinkage,"
                " their LFCs and SEs were not updated.",
                UserWarning,
                stacklevel=2,
            )

        # Only update genes with valid (non-NaN) shrinkage results
        valid_genes = self.dds.non_zero_genes[~nan_mask]
        self.LFC.loc[valid_genes, coeff] = new_lfc_values[~nan_mask]
        self.SE.loc[valid_genes] = new_se_values[~nan_mask]
        if self.dds.refit_cooks and self.dds.var["replaced"].sum() > 0:
            self.LFC.loc[self.dds.new_all_zeroes_genes, coeff] = 0.0
            self.SE.loc[self.dds.new_all_zeroes_genes] = 0.0

        self._LFC_shrink_converged = pd.Series(
            pd.array([pd.NA] * len(self.dds.var_names), dtype="boolean"),
            index=self.dds.var_names,
        )
        self._LFC_shrink_converged.loc[self.dds.non_zero_genes] = l_bfgs_b_converged_

        # Set a flag to indicate that LFCs were shrunk
        self.shrunk_LFCs = True

        # Replace in results dataframe, if it exists
        if hasattr(self, "results_df"):
            self.results_df["log2FoldChange"] = (
                results_sign * self.LFC.iloc[:, coeff_idx] / np.log(2)
            )
            self.results_df["lfcSE"] = self.SE / np.log(2)
            if not self.quiet:
                print(f"Shrunk log2 fold change & Wald test p-value: {coeff}")
                print(self.results_df)

    def plot_MA(self, log: bool = True, save_path: str | None = None, ax: Axes | None = None, **kwargs):
        """
        Create an log ratio (M)-average (A) plot using matplotlib.

        Useful for looking at log fold-change versus mean expression between two groups/samples/etc.
        Uses matplotlib to emulate the ``make_MA()`` function in DESeq2 in R.

        Parameters
        ----------
        log
            Whether or not to log scale x and y axes.
        save_path
            The path where to save the plot.
            If left None, the plot won't be saved.
        ax
            The axes to plot on.
            If left None, a new figure is created.
        **kwargs
            Matplotlib keyword arguments for the scatter plot.
        """
        # Raise an error if results_df are missing
        if not hasattr(self, "results_df"):
            raise AttributeError(
                "Trying to make an MA plot but p-values were not computed yet. Please run the summary() method first."
            )

        make_MA_plot(
            self.results_df,
            padj_thresh=self.alpha,
            log=log,
            save_path=save_path,
            lfc_null=self.lfc_null,
            alt_hypothesis=self.alt_hypothesis,
            ax=ax,
            **kwargs,
        )

    def _independent_filtering(self) -> None:
        """Compute adjusted p-values using independent filtering.

        Corrects p-value trend (see :cite:p:`DeseqStats-love2014moderated`)
        """
        # Check that p-values are available. If not, compute them.
        if not hasattr(self, "p_values"):
            self.run_wald_test()

        base_mean = self.base_mean.dropna()
        lower_quantile = np.mean(base_mean == 0)

        if lower_quantile < 0.95:
            upper_quantile = 0.95
        else:
            upper_quantile = 1

        theta = np.linspace(lower_quantile, upper_quantile, 50)
        cutoffs = np.quantile(base_mean, theta)

        result = pd.DataFrame(np.nan, index=self.dds.var_names, columns=np.arange(len(theta)))

        for i, cutoff in enumerate(cutoffs):
            use = (self.base_mean >= cutoff) & (~self.p_values.isna())
            U2 = self.p_values[use]
            if not U2.empty:
                result.loc[use, i] = false_discovery_control(U2, method="bh")
        num_rej = (result < self.alpha).sum(axis=0).to_numpy().astype(int)
        lowess_res = lowess(theta, num_rej, frac=1 / 5)

        if num_rej.max() <= 10:
            j = 0
        else:
            residual = num_rej[num_rej > 0] - lowess_res[num_rej > 0]
            thresh = lowess_res.max() - np.sqrt(np.mean(residual**2))
            if np.any(num_rej > thresh):
                j = np.where(num_rej > thresh)[0][0]
            else:
                j = 0

        self.padj = result.loc[:, j]

    def _p_value_adjustment(self) -> None:
        """Compute adjusted p-values using the Benjamini-Hochberg method.

        Does not correct the p-value trend.
        This method and the `_independent_filtering` are mutually exclusive.
        """
        if not hasattr(self, "p_values"):
            # Estimate p-values with Wald test
            self.run_wald_test()

        self.padj = pd.Series(np.nan, index=self.dds.var_names)
        self.padj.loc[~self.p_values.isna()] = false_discovery_control(self.p_values.dropna(), method="bh")

    def _cooks_filtering(self) -> None:
        """Filter p-values based on Cooks outliers."""
        # Check that p-values are available. If not, compute them.
        if not hasattr(self, "p_values"):
            self.run_wald_test()

        self.p_values[self.dds.cooks_outlier() & (self.base_mean > 0)] = np.nan

    def _counts_with_replaced_outliers(self) -> np.ndarray:
        """Return the counts of the non-zero genes, with the replaced outliers of the genes that were refitted."""
        counts = np.array(self.dds.X[:, self.dds.non_zero_idx], dtype=float)
        if self.dds.refit_cooks and self.dds.var["replaced"].sum() > 0:
            refitted = self.dds.non_zero_genes.get_indexer(self.dds.counts_to_refit.var_names)
            counts[:, refitted] = self.dds.counts_to_refit.X
        return counts

    def _fit_prior_var(self, coeff_idx: str, min_var: float = 1e-6, max_var: float = 400.0) -> float:
        """Estimate the prior variance of the apeGLM model.

        Returns shrinkage factors.

        Parameters
        ----------
        coeff_idx
            Index of the coefficient to shrink.
        min_var
            Lower bound for prior variance.
        max_var
            Upper bound for prior variance.

        Returns
        -------
        Estimated prior variance.
        """
        keep = ~self.LFC.iloc[:, coeff_idx].isna() & (self.SE > 0)
        S = self.LFC[keep].iloc[:, coeff_idx] ** 2
        D = self.SE[keep] ** 2

        def objective(a: float) -> float:
            # Equation to solve
            coeff = 1 / (2 * (a + D) ** 2)
            return ((S - D) * coeff).sum() / coeff.sum() - a

        # The prior variance is the zero of the above function.
        if objective(min_var) < 0:
            return min_var
        else:
            return root_scalar(objective, bracket=(min_var, max_var)).root

    def _build_contrast_vector(self) -> None:
        """
        Build a vector corresponding to the desired contrast.

        Allows to test any pair of levels without refitting LFCs.
        """
        factor = self.contrast[0]
        alternative = self.contrast[1]
        ref = self.contrast[2]
        self.contrast_vector = self.dds.contrast(column=factor, baseline=ref, group_to_compare=alternative)

    def _build_reduced_design_matrix(self, reduced: str | pd.DataFrame) -> None:
        """Build the design matrix of the reduced model and check that it is nested in the full design."""
        full = self.dds.obsm["design_matrix"]
        if isinstance(reduced, str):
            if not isinstance(self.dds.design, str):
                raise ValueError("The reduced design must be a design matrix when dds was built from a design matrix.")
            reduced = FormulaicContrasts(self.dds.obs, reduced).design_matrix
        elif not reduced.index.equals(self.dds.obs_names):
            raise ValueError("The index of the reduced design matrix must match the sample names of dds.")
        self.reduced_design_matrix = pd.DataFrame(reduced, index=self.dds.obs_names).astype(float)

        if self.reduced_design_matrix.shape[1] >= full.shape[1]:
            raise ValueError("The reduced design must have fewer columns than the design of dds.")
        if np.linalg.matrix_rank(np.c_[full.values, self.reduced_design_matrix.values]) > np.linalg.matrix_rank(
            full.values
        ):
            raise ValueError("The reduced design must be nested in the design of dds.")
