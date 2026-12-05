import time
import warnings
from collections.abc import MutableMapping
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast

import anndata as ad  # type: ignore
import numpy as np
import pandas as pd
from formulaic_contrasts import FormulaicContrasts  # type: ignore[import-untyped]
from matplotlib.axes import Axes
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize
from scipy.special import polygamma  # type: ignore
from scipy.stats import f  # type: ignore
from scipy.stats import trim_mean  # type: ignore

from pydeseq2._logging import logger
from pydeseq2.default_inference import DefaultInference
from pydeseq2.dispersions import dispersion_trend
from pydeseq2.dispersions import robust_method_of_moments_disp
from pydeseq2.distributions import nb_nll
from pydeseq2.inference import Inference
from pydeseq2.misc import n_or_more_replicates
from pydeseq2.misc import test_valid_counts
from pydeseq2.plotting import make_rle_plot
from pydeseq2.plotting import make_scatter
from pydeseq2.preprocessing import deseq2_norm_fit
from pydeseq2.preprocessing import deseq2_norm_transform
from pydeseq2.stats import fit_local_regression
from pydeseq2.stats import mean_absolute_deviation
from pydeseq2.stats import predict_local_regression
from pydeseq2.stats import trimmed_mean

# Ignore AnnData's FutureWarning about implicit data conversion.
warnings.simplefilter("ignore", FutureWarning)


class DeseqDataSet(ad.AnnData):
    r"""A class to implement dispersion and log fold-change (LFC) estimation.

    The DeseqDataSet extends the `AnnData class <https://anndata.readthedocs.io/en/latest/generated/anndata.AnnData.html#anndata.AnnData>`_.
    As such, it implements the same methods and attributes, in addition to those that are specific to pydeseq2.
    Dispersions and LFCs are estimated following the DESeq2 pipeline :cite:p:`DeseqDataSet-love2014moderated`.
    Genes that only have zero counts or that have NaN counts are ignored: their dispersions, LFCs and p-values are set to NaN.

    Parameters
    ----------
    adata
        AnnData from which to initialize the DeseqDataSet.
        Must have counts ('X') and sample metadata ('obs') fields.
        If ``None``, both ``counts`` and ``metadata`` arguments must be provided.
    counts
        Raw counts.
        One column per gene, rows are indexed by sample barcodes.
        Gene names must be unique.
    metadata
        DataFrame containing sample metadata.
        Must be indexed by sample barcodes.
    design
        Model design.
        Can be either a pandas DataFrame representing a design matrix, or a formulaic formula in the format ``'x + z'`` or ``'~x+z'``.
        If a design matrix is provided, DeseqStats built from this DeseqDataSet will only support contrasts in the form of numeric vectors.
    design_factors
        Depecated.
        An optional list of factors to include in the design matrix.
        Will be removed in a future release.
    continuous_factors
        Deprecated.
        Continuous factors are now automatically detected from the design, or cast to categorical using the C() operator in the formula.
    ref_level
        Deprecated.
        Set the reference level in the design instead, e.g. with ``'~C(condition, contr.treatment(base="B"))'``.
    fit_type
        Either ``"parametric"``, ``"mean"`` or ``"local"`` for the type of fitting of dispersions to the mean intensity. ``"parametric"``: fit a dispersion-mean relation via a robust gamma-family GLM. ``"mean"``: use the mean of gene-wise dispersion estimates. ``"local"``: fit a local regression of log dispersions over log means.
        If the parametric fit does not converge, a local regression is fitted instead.
        Will set the fit type for the DEA and the vst transformation.
        If needed, it can be set separately for each method.
    size_factors_fit_type
        The normalization method to use: ``"ratio"``, ``"poscounts"`` or ``"iterative"``. ``"ratio"``: fit size factors using the median-of-ratios method. ``"poscounts"``: fit size factors using the method implemented in DESeq2 for the case where there may be few or no genes which have no zero values. ``"iterative"``: fit size factors iteratively.
    control_genes
        Genes to use as control genes for size factor fitting.
        If provided, size factors will be fit using only these genes.
        This is useful when certain genes are known to be invariant across conditions (e.g., housekeeping genes).
        Any valid AnnData indexer (bool array, integer positions, or gene name strings) can be used.
    min_mu
        Threshold for mean estimates.
    min_disp
        Lower threshold for dispersion parameters.
    max_disp
        Upper threshold for dispersion parameters.
        Note: The threshold that is actually enforced is max(max_disp, len(counts)).
    refit_cooks
        Whether to refit cooks outliers.
    min_replicates
        Minimum number of replicates a condition should have to allow refitting its samples.
    beta_tol
        Stopping criterion for IRWLS.

        .. math:: \vert dev_t - dev_{t+1}\vert / (\vert dev \vert + 0.1) < \beta_{tol}.
    n_cpus
        Number of cpus to use.
        If ``None`` and if ``inference`` is not provided, all available cpus will be used by the ``DefaultInference``.
        If both are specified (i.e., ``n_cpus`` and ``inference`` are not ``None``), it will try to override the ``n_cpus`` attribute of the ``inference`` object.
    inference
        Implementation of inference routines object instance.
        If None, a :class:`DefaultInference <pydeseq2.default_inference.DefaultInference>` is used.
    quiet
        Suppress deseq2 status updates during fit, which are otherwise logged at the info level.
    low_memory
        Remove intermediate data structures from .layers and from .obsm that are no longer necessary after they are used during deseq2 run, such as Cook's distances.

    Attributes
    ----------
    X
        A ‘number of samples’ x ‘number of genes’ count data matrix.
    obs
        Key-indexed one-dimensional observations annotation of length 'number of samples".
        Used to store design factors.
    var
        Key-indexed one-dimensional gene-level annotation of length ‘number of genes’.
    uns
        Key-indexed unstructured annotation.
    obsm
        Key-indexed multi-dimensional observations annotation of length ‘number of samples’.
        Stores "design_matrix" and "size_factors", among others.
    varm
        Key-indexed multi-dimensional gene annotation of length ‘number of genes’.
        Stores "dispersions" and "LFC", among others.
    layers
        Key-indexed multi-dimensional arrays aligned to dimensions of `X`, e.g. "cooks".
        If outliers were replaced, "replace_counts" stores the counts with the replaced outliers.
    n_processes
        Number of cpus to use for multiprocessing.
    quiet
        Suppress deseq2 status updates during fit, which are otherwise logged at the info level.
    logmeans
        Gene-wise mean log counts, computed in ``preprocessing.deseq2_norm_fit()``.
    filtered_genes
        Genes whose log means are finite, computed in preprocessing.deseq2_norm_fit().
    factor_storage
        A dictionary storing metadata for each factor processed by the custom materializer (only if ``design`` is input as a formula).
    variable_to_factors
        A dictionary mapping variable names to factor names (only if ``design`` is input as a formula).

    References
    ----------
    .. bibliography::
        :keyprefix: DeseqDataSet-

    """

    if TYPE_CHECKING:
        # anndata annotates these for every container it supports; a DeseqDataSet
        # only ever holds the in-memory subset. obsm and varm stay Any: they mix
        # DataFrames and ndarrays.
        X: np.ndarray  # type: ignore[assignment]
        obs: pd.DataFrame  # type: ignore[assignment]
        var: pd.DataFrame  # type: ignore[assignment]
        layers: MutableMapping[str, np.ndarray]  # type: ignore[assignment]
        obsm: MutableMapping[str, Any]  # type: ignore[assignment]
        varm: MutableMapping[str, Any]  # type: ignore[assignment]

    def __init__(
        self,
        *,
        adata: ad.AnnData | None = None,
        counts: pd.DataFrame | None = None,
        metadata: pd.DataFrame | None = None,
        design: str | pd.DataFrame = "~condition",
        design_factors: str | list[str] | None = None,
        continuous_factors: list[str] | None = None,
        ref_level: list[str] | None = None,
        fit_type: Literal["parametric", "mean", "local"] = "parametric",
        size_factors_fit_type: Literal["ratio", "poscounts", "iterative"] = "ratio",
        control_genes: np.ndarray | list[str] | list[int] | pd.Index | None = None,
        min_mu: float = 0.5,
        min_disp: float = 1e-8,
        max_disp: float = 10.0,
        refit_cooks: bool = True,
        min_replicates: int = 7,
        beta_tol: float = 1e-8,
        n_cpus: int | None = None,
        inference: Inference | None = None,
        quiet: bool = False,
        low_memory: bool = False,
    ) -> None:
        # Initialize the AnnData part
        if adata is not None:
            if counts is not None:
                warnings.warn("adata was provided; ignoring counts.", UserWarning, stacklevel=2)
            if metadata is not None:
                warnings.warn("adata was provided; ignoring metadata.", UserWarning, stacklevel=2)
            # Test counts before going further
            adata_counts = cast(np.ndarray, adata.X)
            test_valid_counts(adata_counts)
            # Copy fields from original AnnData
            self.__dict__.update(adata.__dict__)
            # Cast counts to ints (or floats if there are NaNs) to avoid any issue
            self.X = adata_counts.astype(float if np.isnan(adata_counts).any() else int)
        elif counts is not None and metadata is not None:
            # Test counts before going further
            test_valid_counts(counts)
            counts_dtype = float if np.isnan(counts).any(axis=None) else int
            super().__init__(X=counts.astype(counts_dtype), obs=metadata)
        else:
            raise ValueError("Either adata or both counts and metadata arguments must be provided.")

        if not self.var_names.is_unique:
            raise ValueError("Gene names must be unique. Rename or aggregate the duplicated genes.")

        self.fit_type = fit_type
        self.design = design

        if continuous_factors is not None:
            warnings.warn(
                "continuous_factors is deprecated and will soon be removed."
                "Continuous factors are now automatically detected from the design,"
                "or can be cast to categorical using the C() operator in the formula",
                DeprecationWarning,
                stacklevel=2,
            )

        if ref_level is not None:
            warnings.warn(
                "ref_level is deprecated and no longer has any effect. It will be removed in a future release. "
                "Set the reference level in the design instead, e.g. with '~C(condition, contr.treatment(base=\"B\"))'.",
                DeprecationWarning,
                stacklevel=2,
            )

        if design_factors is not None:
            warnings.warn(
                "design_factors is deprecated and will soon be removed."
                "Please consider providing a formulaic formula using the design argument"
                "instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            design_factors = design_factors if isinstance(design_factors, list) else [design_factors]
            self.design = "~" + " + ".join(design_factors)

        if not (isinstance(self.design, (str | pd.DataFrame)) or isinstance(self.design, str)):
            raise ValueError("design must be a string representing a formulaic formula,or a pandas DataFrame.")

        if isinstance(self.design, str):
            # Keep track of the categorical factors used in the model specification,
            # including variable and factor names, by generating a custom materializer.
            self.formulaic_contrasts = FormulaicContrasts(self.obs, self.design)
            self.obsm["design_matrix"] = pd.DataFrame(self.formulaic_contrasts.design_matrix)
        else:
            if not self.design.index.equals(self.obs_names):
                raise ValueError("The index of the design matrix must match the sample names of the counts.")
            self.obsm["design_matrix"] = self.design

        if self.obsm["design_matrix"].isna().any().any():
            raise ValueError("NaNs are not allowed in the design.")

        # Check that the design matrix has full rank
        self._check_full_rank_design()
        self._check_design_scale()

        self.min_mu = min_mu
        self.min_disp = min_disp
        self.max_disp = np.maximum(max_disp, self.n_obs)
        self.refit_cooks = refit_cooks
        self.min_replicates = min_replicates
        self.beta_tol = beta_tol
        self.quiet = quiet
        self.low_memory = low_memory
        self.size_factors_fit_type = size_factors_fit_type
        self.control_genes = control_genes
        self.logmeans: np.ndarray | None = None
        self.filtered_genes: np.ndarray | None = None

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

    @property
    def non_zero_idx(self) -> np.ndarray:
        """Indices of genes that have non-uniformly zero counts and no NaN counts."""
        return np.flatnonzero(self.var["non_zero"])

    @property
    def non_zero_genes(self) -> pd.Index:
        """Index of genes that have non-uniformly zero counts and no NaN counts."""
        return self.var_names[self.var["non_zero"]]

    @property
    def counts_to_refit(self) -> ad.AnnData:
        """Read counts after replacement, containing only genes for which dispersions and LFCs must be fitted again."""
        refitted = self.var["refitted"].to_numpy()
        return ad.AnnData(X=self.layers["replace_counts"][:, refitted], obs=self.obs, var=self.var[refitted])

    @property
    def new_all_zeroes_genes(self) -> pd.Index:
        """Genes which have only zero counts after outlier replacement."""
        return self.var_names[self.var["replaced"] & ~self.var["refitted"]]

    @property
    def variables(self):
        """Get the names of the variables used in the model definition."""
        try:
            return self.formulaic_contrasts.variables
        except AttributeError:
            raise ValueError(
                """Retrieving variables is only possible if the model was initialized
                using a formula."""
            ) from None

    def vst(
        self,
        use_design: bool = False,
        fit_type: Literal["parametric", "mean", "local"] | None = None,
    ) -> None:
        """Fit a variance stabilizing transformation, and apply it to normalized counts.

        Results are stored in ``dds.layers["vst_counts"]``.

        Parameters
        ----------
        use_design
            Whether to use the full design matrix to fit dispersions and the trend curve.
            If False, only an intercept is used.
        fit_type
            * ``None``: fit_type provided at initialization to fit
              the dispersions trend curve.
            * ``"parametric"``: fit a dispersion-mean relation via a robust
              gamma-family GLM.
            * ``"mean"``: use the mean of gene-wise dispersion estimates.
            * ``"local"``: fit a local regression of log dispersions over log means.
        """
        if fit_type is not None:
            self.vst_fit_type = fit_type
        else:
            self.vst_fit_type = self.fit_type

        if not self.quiet:
            logger.info("Fit type used for VST: %s", self.vst_fit_type)

        self.vst_fit(use_design=use_design)
        self.layers["vst_counts"] = self.vst_transform()

    def vst_fit(
        self,
        use_design: bool = False,
    ) -> None:
        """Fit a variance stabilizing transformation.

        This method should be called before `vst_transform`.

        Results are stored in ``dds.layers["vst_counts"]``.

        Parameters
        ----------
        use_design
            Whether to use the full design matrix to fit dispersions and the trend curve.
            If False, only an intercept is used.
            Only useful if ``fit_type`` is ``"parametric"`` or ``"local"``.
        """
        # Start by fitting median-of-ratio size factors if not already present,
        # or if they were computed iteratively
        if "size_factors" not in self.obsm or self.logmeans is None:
            self.fit_size_factors(fit_type=self.size_factors_fit_type)  # by default, fit_type != "iterative"

        if not hasattr(self, "vst_fit_type"):
            self.vst_fit_type = self.fit_type

        if use_design:
            if self.vst_fit_type == "parametric":
                self._fit_parametric_dispersion_trend(vst=True)
            elif self.vst_fit_type == "local":
                self._fit_local_dispersion_trend(vst=True)
            else:
                warnings.warn(
                    "use_design=True is only useful when fit_type is 'parametric' or 'local'. ",
                    UserWarning,
                    stacklevel=2,
                )
                self.fit_genewise_dispersions(vst=True)

        else:
            # Reduce the design matrix to an intercept and reconstruct at the end
            self.obsm["design_matrix_buffer"] = self.obsm["design_matrix"].copy()
            self.obsm["design_matrix"] = pd.DataFrame(1, index=self.obs_names, columns=["Intercept"])
            # Fit the trend curve with an intercept design
            self.fit_genewise_dispersions(vst=True)
            if self.vst_fit_type == "parametric":
                self._fit_parametric_dispersion_trend(vst=True)
            elif self.vst_fit_type == "local":
                self._fit_local_dispersion_trend(vst=True)

            # Restore the design matrix and free buffer
            self.obsm["design_matrix"] = self.obsm["design_matrix_buffer"].copy()
            del self.obsm["design_matrix_buffer"]

    def vst_transform(self, counts: np.ndarray | None = None) -> np.ndarray:
        """Apply the variance stabilizing transformation.

        Uses the results from the ``vst_fit`` method.

        Parameters
        ----------
        counts
            Counts to transform.
            If ``None``, use the counts from the current dataset.

        Returns
        -------
        Variance stabilized counts.

        Raises
        ------
        RuntimeError
            If the size factors were not fitted before calling this method.
        """
        if "size_factors" not in self.obs:
            raise RuntimeError("The vst_fit method should be called prior to vst_transform.")

        if counts is None:
            # the transformed counts will be the current ones
            normed_counts = self.layers["normed_counts"]
        else:
            if self.logmeans is None:
                # the size factors were still computed iteratively
                warnings.warn(
                    "The size factors were fitted iteratively. They will "
                    "be re-computed with the counts to be transformed. In a train/test "
                    "setting with a downstream task, this would result in a leak of "
                    "data from test to train set.",
                    UserWarning,
                    stacklevel=2,
                )
                logmeans, filtered_genes = deseq2_norm_fit(counts)
            elif self.filtered_genes is not None:
                logmeans, filtered_genes = self.logmeans, self.filtered_genes
            else:
                raise RuntimeError("Logmeans is set but filtered_genes is None. This should not happen.")

            normed_counts = cast(np.ndarray, deseq2_norm_transform(counts, logmeans, filtered_genes)[0])

        if self.vst_fit_type == "parametric":
            if "vst_trend_coeffs" not in self.uns:
                raise RuntimeError("Fit the dispersion curve prior to applying VST.")

            a0 = self.uns["vst_trend_coeffs"]["a0"]
            a1 = self.uns["vst_trend_coeffs"]["a1"]
            return np.log2(
                (1 + a1 + 2 * a0 * normed_counts + 2 * np.sqrt(a0 * normed_counts * (1 + a1 + a0 * normed_counts)))
                / (4 * a0)
            )
        elif self.vst_fit_type == "mean":
            gene_dispersions = self.var["vst_genewise_dispersions"]
            use_for_mean = gene_dispersions > 10 * self.min_disp
            mean_disp = trim_mean(gene_dispersions[use_for_mean], proportiontocut=0.001)
            return (2 * np.arcsinh(np.sqrt(mean_disp * normed_counts)) - np.log(mean_disp) - np.log(4)) / np.log(2)
        elif self.vst_fit_type == "local":
            return self._vst_transform_local(normed_counts)
        else:
            raise NotImplementedError(
                f"Found fit_type '{self.vst_fit_type}'. Expected 'parametric', 'mean' or 'local'."
            )

    def deseq2(self, fit_type: Literal["parametric", "mean", "local"] | None = None) -> None:
        """Perform dispersion and log fold-change (LFC) estimation.

        Wrapper for the first part of the PyDESeq2 pipeline.


        Parameters
        ----------
        fit_type
            Either None, ``"parametric"``, ``"mean"`` or ``"local"`` for the type of fitting of dispersions to the mean intensity.``"parametric"``: fit a dispersion-mean relation via a robust gamma-family GLM. ``"mean"``: use the mean of gene-wise dispersion estimates. ``"local"``: fit a local regression of log dispersions over log means.

            If None, the fit_type provided at class initialization is used.
        """
        if fit_type is not None:
            self.fit_type = fit_type
            if not self.quiet:
                logger.info("Using %s fit type.", self.fit_type)

        # Compute DESeq2 normalization factors using the Median-of-ratios method
        self.fit_size_factors(fit_type=self.size_factors_fit_type, control_genes=self.control_genes)
        # Fit an independent negative binomial model per gene
        self.fit_genewise_dispersions()
        # Fit a parameterized trend curve for dispersions, of the form
        # f(\mu) = \alpha_1/\mu + a_0
        self.fit_dispersion_trend()
        # Compute prior dispersion variance
        self.fit_dispersion_prior()
        # Refit genewise dispersions a posteriori (shrinks estimates towards trend curve)
        self.fit_MAP_dispersions()
        # Fit log-fold changes (in natural log scale)
        self.fit_LFC()
        # Compute Cooks distances to find outliers
        self.calculate_cooks()

        if self.refit_cooks:
            # Replace outlier counts, and refit dispersions and LFCs
            # for genes that had outliers replaced
            self.refit()

        # Compute gene mask for cooks outliers
        self.cooks_outlier()

    def cond(self, **kwargs):
        """
        Get a contrast vector representing a specific condition.

        Parameters
        ----------
        **kwargs
            Column/value pairs.

        Returns
        -------
        A contrast vector that aligns to the columns of the design matrix.
        """
        try:
            return self.formulaic_contrasts.cond(**kwargs)
        except AttributeError:
            raise AttributeError(
                "The cond() method requires a formula-based design. "
                "When using a precomputed design matrix (DataFrame), "
                "pass the contrast vector directly instead."
            ) from None

    def contrast(self, *args, **kwargs):
        """Get a contrast for a simple pairwise comparison."""
        try:
            return self.formulaic_contrasts.contrast(*args, **kwargs)
        except AttributeError:
            raise AttributeError(
                "The contrast() method requires a formula-based design. "
                "When using a precomputed design matrix (DataFrame), "
                "pass the contrast vector directly instead."
            ) from None

    def fit_size_factors(
        self,
        fit_type: Literal["ratio", "poscounts", "iterative"] | None = None,
        control_genes: np.ndarray | list[str] | list[int] | pd.Index | None = None,
    ) -> None:
        """Fit sample-wise deseq2 normalization (size) factors.

        Uses the median-of-ratios method: see :func:`pydeseq2.preprocessing.deseq2_norm`, unless each gene has at least one sample with zero read counts, in which case it switches to the ``iterative`` method.

        Also available is the 'poscounts' method implemented in DESeq2 for the single-cell or metagenomics use case where there may be few or no features which have no zero values.
        In this situation, size factors can depend on a very small number of features (or only one feature) leading to incorrect inference.
        This method for calculating size factors will only exclude genes which have all-0 values (and are not amenable to inference anyway).

        The "poscounts" method calculates the n-th root of the product of the non-zero (positive) counts.

        Control genes can be optionally provided; if so, size factors will be fit to only the genes in this argument.
        This is the same functionality as controlGenes in R DESeq2.
        Any valid AnnData indexer (bool, int position, var_name string) is accepted.

        Parameters
        ----------
        fit_type
            The normalization method to use: "ratio", "poscounts" or "iterative".
        control_genes
            Genes to use as control genes for size factor fitting.
            If None, all genes are used.
            Note that manually passing control genes here will override the `DeseqDataSet` `control_genes` attribute.
        """
        if fit_type is None:
            fit_type = self.size_factors_fit_type
        if not self.quiet:
            logger.info("Fitting size factors...")

        start = time.time()

        if control_genes is None:
            # Check whether control genes were specified at initialization
            if hasattr(self, "control_genes"):
                control_genes = self.control_genes
                if not self.quiet:
                    logger.info("Using %s as control genes, passed at DeseqDataSet initialization", control_genes)

        # If control genes are provided, set a mask where those genes are True
        # This will override self.control_genes
        if control_genes is not None:
            _control_mask = np.zeros(self.X.shape[1], dtype=bool)

            # Use AnnData internal indexing to get gene index array
            # Allows bool/int/var_name to be provided
            _control_mask[cast(np.ndarray, self._normalize_indices((slice(None), control_genes))[1])] = True

        # Otherwise mask all genes to be True
        else:
            _control_mask = np.ones(self.X.shape[1], dtype=bool)

        if fit_type == "iterative":
            self._fit_iterate_size_factors(control_mask=_control_mask)

        elif fit_type == "poscounts":
            # Calculate logcounts for x > 0 and take the mean for each gene
            log_counts = np.zeros_like(self.X, dtype=float)
            np.log(self.X, out=log_counts, where=self.X != 0)
            logmeans = log_counts.mean(axis=0)

            # Only exclude all-zero genes, as DESeq2's geoMeanNZ does. A gene whose
            # positive counts are all 1 has logmeans == 0 and must be kept.
            self.filtered_genes = np.asarray((self.X > 0).any(axis=0)).ravel()
            self.filtered_genes &= ~np.isnan(self.X).any(axis=0)
            _control_mask &= self.filtered_genes

            # Calculate size factor per sample
            def sizeFactor(x):
                _mask = np.logical_and(_control_mask, x > 0)
                return np.exp(np.median(np.log(x[_mask]) - logmeans[_mask]))

            sf = np.apply_along_axis(sizeFactor, 1, self.X)
            del log_counts

            # Normalize size factors to a geometric mean of 1 to match DESeq
            self.obs["size_factors"] = sf / (np.exp(np.mean(np.log(sf))))
            self.layers["normed_counts"] = self.X / self.obs["size_factors"].to_numpy()[:, None]
            self.logmeans = logmeans

        # Test whether it is possible to use median-of-ratios.
        elif not (self.X > 0).all(0).any():
            # There is at least a zero or a NaN for each gene
            warnings.warn(
                "Every gene contains at least one zero, "
                "cannot compute log geometric means. Switching to iterative mode.",
                UserWarning,
                stacklevel=2,
            )
            self._fit_iterate_size_factors(control_mask=_control_mask)

        elif self.X is not None:
            self.logmeans, self.filtered_genes = deseq2_norm_fit(
                self.X.toarray() if not isinstance(self.X, np.ndarray) else self.X
            )
            _control_mask &= self.filtered_genes

            (
                self.layers["normed_counts"],
                self.obs["size_factors"],
            ) = cast(
                "tuple[np.ndarray, np.ndarray]",
                deseq2_norm_transform(self.X, cast(np.ndarray, self.logmeans), _control_mask),
            )
        else:
            raise ValueError("Counts matrix 'X' is None, cannot fit size factors.")

        end = time.time()
        self.var["_normed_means"] = self.layers["normed_counts"].mean(axis=0)

        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

    def fit_genewise_dispersions(self, vst=False) -> None:
        """Fit gene-wise dispersion estimates.

        Fits a negative binomial per gene, independently.

        Parameters
        ----------
        vst
            Whether the dispersion estimates are being fitted as part of the VST pipeline.
        """
        # Check that size factors are available. If not, compute them.
        if "size_factors" not in self.obs:
            self.fit_size_factors(fit_type=self.size_factors_fit_type)

        # Exclude genes with all zeroes or with NaN counts
        self.var["non_zero"] = ~((self.X == 0).all(axis=0) | np.isnan(self.X).any(axis=0))

        if isinstance(self.non_zero_genes, pd.MultiIndex):
            raise ValueError("non_zero_genes should not be a MultiIndex")

        # Fit "method of moments" dispersion estimates
        self._fit_MoM_dispersions()

        # Convert design_matrix to numpy for speed
        design_matrix = self.obsm["design_matrix"].values
        size_factors = self.obs["size_factors"].to_numpy()

        # mu_hat is initialized differently depending on the number of different factor
        # groups. If there are as many different factor combinations as design factors
        # (intercept included), it is fitted with a linear model, otherwise it is fitted
        # with a GLM (using rough dispersion estimates).
        if len(self.obsm["design_matrix"].value_counts()) == self.obsm["design_matrix"].shape[-1]:
            mu_hat_ = self.inference.lin_reg_mu(
                counts=self.X[:, self.non_zero_idx],
                size_factors=size_factors,
                design_matrix=design_matrix,
                min_mu=self.min_mu,
            )
        else:
            _, mu_hat_, _, _ = self.inference.irls(
                counts=self.X[:, self.non_zero_idx],
                size_factors=size_factors,
                design_matrix=design_matrix,
                disp=self.var.loc[self.var["non_zero"], "_MoM_dispersions"].values,
                min_mu=self.min_mu,
                beta_tol=self.beta_tol,
            )
            mu_hat_ = np.maximum(mu_hat_, self.min_mu)

        mu_param_name = "_vst_mu_hat" if vst else "_mu_hat"
        disp_param_name = "vst_genewise_dispersions" if vst else "genewise_dispersions"

        self.layers[mu_param_name] = np.full((self.n_obs, self.n_vars), np.nan)
        self.layers[mu_param_name][:, self.var["non_zero"]] = mu_hat_

        del mu_hat_

        if not self.quiet:
            logger.info("Fitting dispersions...")
        start = time.time()
        dispersions_, l_bfgs_b_converged_ = self.inference.alpha_mle(
            counts=self.X[:, self.non_zero_idx],
            design_matrix=design_matrix,
            mu=self.layers[mu_param_name][:, self.non_zero_idx],
            alpha_hat=self.var.loc[self.var["non_zero"], "_MoM_dispersions"].values,
            min_disp=self.min_disp,
            max_disp=self.max_disp,
        )
        end = time.time()

        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

        self.var[disp_param_name] = np.full(self.n_vars, np.nan)
        self.var.loc[self.var["non_zero"], disp_param_name] = np.clip(dispersions_, self.min_disp, self.max_disp)

        self.var["_genewise_converged"] = pd.array([pd.NA] * self.n_vars, dtype="boolean")
        self.var.loc[self.var["non_zero"], "_genewise_converged"] = l_bfgs_b_converged_

    def fit_dispersion_trend(self, vst: bool = False) -> None:
        """Fit the dispersion trend curve.

        Parameters
        ----------
        vst
            Whether the dispersion trend curve is being fitted as part of the VST pipeline.
        """
        disp_param_name = "vst_genewise_dispersions" if vst else "genewise_dispersions"
        fit_type = self.vst_fit_type if vst else self.fit_type

        # Check that genewise dispersions are available. If not, compute them.
        if disp_param_name not in self.var:
            self.fit_genewise_dispersions(vst)

        if not self.quiet:
            logger.info("Fitting dispersion trend curve...")
        start = time.time()

        if fit_type == "parametric":
            self._fit_parametric_dispersion_trend(vst)
        elif fit_type == "mean":
            self._fit_mean_dispersion_trend(vst)
        elif fit_type == "local":
            self._fit_local_dispersion_trend(vst)
        else:
            raise NotImplementedError(
                f"Expected 'parametric', 'mean' or 'local' trend curve fit types, received {fit_type}"
            )
        end = time.time()

        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

    def disp_function(self, x):
        """Return the dispersion trend function at x."""
        if self.uns["disp_function_type"] == "parametric":
            return dispersion_trend(x, self.uns["trend_coeffs"])
        elif self.uns["disp_function_type"] == "mean":
            return np.full_like(x, self.uns["mean_disp"])
        elif self.uns["disp_function_type"] == "local":
            return np.exp(predict_local_regression(self.uns["local_trend"], np.log(np.asarray(x))))

    def fit_dispersion_prior(self) -> None:
        """Fit dispersion variance priors and standard deviation of log-residuals.

        The computation is based on genes whose dispersions are above 100 * min_disp.

        Note: when the design matrix has fewer than 3 degrees of freedom, the estimate of log dispersions is likely to be imprecise.
        """
        # Check that the dispersion trend curve was fitted. If not, fit it.
        if "fitted_dispersions" not in self.var:
            self.fit_dispersion_trend()

        # Exclude genes with all zeroes
        num_samples = self.n_obs
        num_vars = self.obsm["design_matrix"].shape[-1]

        # Check the degrees of freedom
        if (num_samples - num_vars) <= 3:
            warnings.warn(
                "As the residual degrees of freedom is less than 3, the distribution "
                "of log dispersions is especially asymmetric and likely to be poorly "
                "estimated by the MAD.",
                UserWarning,
                stacklevel=2,
            )

        # Fit dispersions to the curve, and compute log residuals
        disp_residuals = np.log(self[:, self.non_zero_genes].var["genewise_dispersions"]) - np.log(
            self[:, self.non_zero_genes].var["fitted_dispersions"]
        )

        # Compute squared log-residuals and prior variance based on genes whose
        # dispersions are above 100 * min_disp. This is to reproduce DESeq2's behaviour.
        above_min_disp = self[:, self.non_zero_genes].var["genewise_dispersions"] >= (100 * self.min_disp)

        self.uns["_squared_logres"] = mean_absolute_deviation(disp_residuals[above_min_disp]) ** 2

        self.uns["prior_disp_var"] = np.maximum(
            self.uns["_squared_logres"] - polygamma(1, (num_samples - num_vars) / 2),
            0.25,
        )

    def fit_MAP_dispersions(self) -> None:
        """Fit Maximum a Posteriori dispersion estimates.

        After MAP dispersions are fit, filter genes for which we don't apply shrinkage.
        """
        # Check that the dispersion prior variance is available. If not, compute it.
        if "prior_disp_var" not in self.uns:
            self.fit_dispersion_prior()

        # Convert design matrix to numpy for speed
        design_matrix = self.obsm["design_matrix"].values

        if not self.quiet:
            logger.info("Fitting MAP dispersions...")
        start = time.time()
        dispersions_, l_bfgs_b_converged_ = self.inference.alpha_mle(
            counts=self.X[:, self.non_zero_idx],
            design_matrix=design_matrix,
            mu=self.layers["_mu_hat"][:, self.non_zero_idx],
            alpha_hat=self.var.loc[self.var["non_zero"], "fitted_dispersions"].values,
            min_disp=self.min_disp,
            max_disp=self.max_disp,
            prior_disp_var=self.uns["prior_disp_var"].item(),
            cr_reg=True,
            prior_reg=True,
        )
        end = time.time()

        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

        self.var["MAP_dispersions"] = np.full(self.n_vars, np.nan)
        self.var.loc[self.var["non_zero"], "MAP_dispersions"] = np.clip(dispersions_, self.min_disp, self.max_disp)

        self.var["_MAP_converged"] = pd.array([pd.NA] * self.n_vars, dtype="boolean")
        self.var.loc[self.var["non_zero"], "_MAP_converged"] = l_bfgs_b_converged_

        # Filter outlier genes for which we won't apply shrinkage
        self.var["dispersions"] = self.var["MAP_dispersions"].copy()
        self.var["_outlier_genes"] = np.log(self.var["genewise_dispersions"]) > np.log(
            self.var["fitted_dispersions"]
        ) + 2 * np.sqrt(self.uns["_squared_logres"])
        self.var.loc[self.var["_outlier_genes"], "dispersions"] = self.var.loc[
            self.var["_outlier_genes"], "genewise_dispersions"
        ]

        if self.low_memory:
            del self.layers["_mu_hat"]

    def fit_LFC(self) -> None:
        """Fit log fold change (LFC) coefficients.

        In the 2-level setting, the intercept corresponds to the base mean, while the second is the actual LFC coefficient, in natural log scale.
        """
        # Check that MAP dispersions are available. If not, compute them.
        if "dispersions" not in self.var:
            self.fit_MAP_dispersions()

        # Convert design matrix to numpy for speed
        design_matrix = self.obsm["design_matrix"].values

        if not self.quiet:
            logger.info("Fitting LFCs...")
        start = time.time()
        mle_lfcs_, mu_, hat_diagonals_, converged_ = self.inference.irls(
            counts=self.X[:, self.non_zero_idx],
            size_factors=self.obs["size_factors"].to_numpy(),
            design_matrix=design_matrix,
            disp=self.var.loc[self.var["non_zero"], "dispersions"].values,
            min_mu=self.min_mu,
            beta_tol=self.beta_tol,
        )
        end = time.time()

        if not self.quiet:
            logger.info("... done in %.2f seconds.", end - start)

        self.varm["LFC"] = pd.DataFrame(
            np.nan,
            index=self.var_names,
            columns=self.obsm["design_matrix"].columns,
        )

        self.varm["LFC"].update(
            pd.DataFrame(
                mle_lfcs_,
                index=self.non_zero_genes,
                columns=self.obsm["design_matrix"].columns,
            )
        )

        self.obsm["_mu_LFC"] = mu_
        self.obsm["_hat_diagonals"] = hat_diagonals_

        self.var["_LFC_converged"] = pd.array([pd.NA] * self.n_vars, dtype="boolean")
        self.var.loc[self.var["non_zero"], "_LFC_converged"] = converged_

    def calculate_cooks(self) -> None:
        """Compute Cook's distance for outlier detection.

        Measures the contribution of a single entry to the output of LFC estimation.
        """
        # Check that MAP dispersions are available. If not, compute them.
        if "dispersions" not in self.var:
            self.fit_MAP_dispersions()

        if not self.quiet:
            logger.info("Calculating cook's distance...")

        start = time.time()
        num_vars = self.obsm["design_matrix"].shape[-1]

        # Calculate dispersion
        dispersions = robust_method_of_moments_disp(
            self.layers["normed_counts"][:, self.var["non_zero"]],
            self.obsm["design_matrix"],
        )

        # Calculate the squared pearson residuals for non-zero features
        squared_pearson_res = self.X[:, self.var["non_zero"]] - self.obsm["_mu_LFC"]
        squared_pearson_res **= 2

        # Calculate the overdispersion parameter tau
        V = self.obsm["_mu_LFC"] ** 2
        V *= dispersions[None, :]
        V += self.obsm["_mu_LFC"]

        # Calculate r^2 / (tau * num_vars)
        squared_pearson_res /= V
        squared_pearson_res /= num_vars

        del V

        # Calculate leverage modifier H / (1 - H)^2
        diag_mul = 1 - self.obsm["_hat_diagonals"]
        diag_mul **= 2
        diag_mul = self.obsm["_hat_diagonals"] / diag_mul

        # Multiply r^2 / (tau * num_vars) by H / (1 - H)^2 to get cook's distance
        squared_pearson_res *= diag_mul

        del diag_mul

        if self.low_memory:
            del self.obsm["_mu_LFC"]
            del self.obsm["_hat_diagonals"]

        self.layers["cooks"] = np.full((self.n_obs, self.n_vars), np.nan)
        self.layers["cooks"][:, self.var["non_zero"]] = squared_pearson_res

        if not self.quiet:
            logger.info("... done in %.2f seconds.", time.time() - start)

    def refit(self) -> None:
        """Refit Cook outliers.

        Replace values that are filtered out based on the Cooks distance with imputed values, and then re-run the whole DESeq2 pipeline on replaced values.
        """
        # Replace outlier counts
        self._replace_outliers()
        if not self.quiet:
            logger.info("Replacing %d outlier genes.", sum(self.var["replaced"]))

        if sum(self.var["replaced"]) > 0:
            # Refit dispersions and LFCs for genes that had outliers replaced
            self._refit_without_outliers()
        else:
            # Store the fact that no sample was refitted
            self.var["refitted"] = np.full(
                self.n_vars,
                False,
            )

    def cooks_outlier(self):
        """Filter p-values based on Cooks outliers."""
        if "_pvalue_cooks_outlier" in self.var.keys():
            return self.var["_pvalue_cooks_outlier"]

        num_samples = self.n_obs
        num_vars = self.obsm["design_matrix"].shape[-1]
        cooks_cutoff = f.ppf(0.99, num_vars, num_samples - num_vars)

        # As in DESeq2, only take samples with 3 or more replicates when looking for
        # max cooks.
        use_for_max = n_or_more_replicates(self.obsm["design_matrix"], 3)

        # If for a gene there are 3 samples or more that have more counts than the
        # maximum cooks sample, don't count this gene as an outlier.

        # Take into account whether we already replaced outliers
        if self.refit_cooks and (self.var["refitted"].sum() > 0) and "replace_cooks" in self.layers.keys():
            cooks_outlier = (self.layers["replace_cooks"][use_for_max, :] > cooks_cutoff).any(axis=0)

        else:
            cooks_outlier = (self.layers["cooks"][use_for_max, :] > cooks_cutoff).any(axis=0)

        design_matrix = self.obsm["design_matrix"]
        if design_matrix.shape[1] == 2 and len(design_matrix.value_counts()) == 2:
            pos = self.layers["cooks"][:, cooks_outlier].argmax(0)
            cooks_outlier[cooks_outlier] = (
                self.X[:, cooks_outlier] > self.X[:, cooks_outlier][pos, np.arange(len(pos))]
            ).sum(axis=0) < 3

        if self.low_memory:
            del self.layers["cooks"]

        if self.low_memory and "replace_cooks" in self.layers.keys():
            del self.layers["replace_cooks"]

        self.var["_pvalue_cooks_outlier"] = cooks_outlier
        return self.var["_pvalue_cooks_outlier"]

    def to_picklable_anndata(self) -> ad.AnnData:
        """Convert the DESeqDataSet to a picklable AnnData object.

        Builds an AnnData object from the DESeqDataSet with the same data, but converts the design matrix to a DataFrame to remove the formulaic model_spec attribute, which is not picklable.

        Returns
        -------
        The AnnData object, without DeseqDataSet unpicklable attributes.
        """
        # Initialize an AnnData object
        adata = ad.AnnData(
            X=self.X,
            obs=self.obs,
            var=self.var,
            obsm=self.obsm,
            varm=self.varm,
            uns=self.uns,
            layers=self.layers,
        )

        # Convert the design matrix to a DataFrame to remove model_spec
        adata.obsm["design_matrix"] = pd.DataFrame(cast(np.ndarray, adata.obsm["design_matrix"]))

        return adata

    def _fit_MoM_dispersions(self) -> None:
        """Rough method of moments initial dispersions fit.

        Estimates are the max of "robust" and "method of moments" estimates.
        """
        # Check that size_factors are available. If not, compute them.
        if "normed_counts" not in self.layers:
            self.fit_size_factors(fit_type=self.size_factors_fit_type)

        normed_counts = self.layers["normed_counts"][:, self.non_zero_idx]
        rde = self.inference.fit_rough_dispersions(
            normed_counts,
            self.obsm["design_matrix"].values,
        )
        mde = self.inference.fit_moments_dispersions(normed_counts, self.obs["size_factors"].to_numpy())
        alpha_hat = np.minimum(rde, mde)

        self.var["_MoM_dispersions"] = np.full(self.n_vars, np.nan)
        self.var.loc[self.var["non_zero"], "_MoM_dispersions"] = np.clip(alpha_hat, self.min_disp, self.max_disp)

    def plot_dispersions(
        self, log: bool = True, save_path: str | None = None, ax: Axes | None = None, **kwargs
    ) -> None:
        """Plot dispersions.

        Make a scatter plot with genewise dispersions, trend curve and final (MAP) dispersions.

        Parameters
        ----------
        log
            Whether to log scale x and y axes.
        save_path
            The path where to save the plot.
            If left None, the plot won't be saved.
        ax
            The axes to plot on.
            If left None, a new figure is created and shown.
        **kwargs
            Keyword arguments for the scatter plot.
        """
        disps = [
            self.var["genewise_dispersions"],
            self.var["dispersions"],
            self.var["fitted_dispersions"],
        ]
        legend_labels = ["Estimated", "Final", "Fitted"]
        make_scatter(
            disps,
            legend_labels=legend_labels,
            x_val=self.var["_normed_means"].to_numpy(),
            log=log,
            save_path=save_path,
            ax=ax,
            **kwargs,
        )

    def plot_rle(self, normalize: bool = True, save_path: str | None = None, ax: Axes | None = None, **kwargs) -> None:
        """Plot the relative log expression (RLE) of each sample.

        Make a box plot per sample of the log counts of each gene minus its median across samples.
        Boxes centered on zero with similar spreads indicate that the samples are well normalized.

        Parameters
        ----------
        normalize
            Whether to plot normalized counts instead of raw counts.
            Size factors are fitted first if needed.
        save_path
            The path where to save the plot.
            If left None, the plot won't be saved.
        ax
            The axes to plot on.
            If left None, a new figure is created and shown.
        **kwargs
            Keyword arguments for the box plot.
        """
        if normalize and "normed_counts" not in self.layers:
            self.fit_size_factors(fit_type=self.size_factors_fit_type)
        make_rle_plot(
            self.layers["normed_counts"] if normalize else self.X,
            sample_names=self.obs_names,
            save_path=save_path,
            ax=ax,
            **kwargs,
        )

    def _fit_parametric_dispersion_trend(self, vst: bool = False):
        r"""Fit the dispersion curve according to a parametric model.

        :math:`f(\mu) = \alpha_1/\mu + a_0`.

        The fit is based on genes whose dispersions are above 100 * min_disp.

        Parameters
        ----------
        vst
            Whether the dispersion trend curve is being fitted as part of the VST pipeline.
        """
        disp_param_name = "vst_genewise_dispersions" if vst else "genewise_dispersions"

        if disp_param_name not in self.var:
            self.fit_genewise_dispersions(vst)

        # Exclude all-zero counts
        targets = pd.Series(
            self.var.loc[self.non_zero_genes, disp_param_name].copy(),
            index=self.non_zero_genes,
        )
        covariates = pd.Series(
            1 / self.var.loc[self.non_zero_genes, "_normed_means"],
            index=self.non_zero_genes,
        )

        for gene in self.non_zero_genes:
            if np.isinf(covariates.loc[gene]).any() or np.isnan(covariates.loc[gene]).any():
                targets = targets.drop(labels=[gene])
                covariates = covariates.drop(labels=[gene])

        use_for_fit = targets > 100 * self.min_disp
        targets, covariates = targets[use_for_fit], covariates[use_for_fit]

        # Initialize coefficients
        coeffs, stable = np.array([0.1, 1.0]), False
        for _ in range(11):
            old_coeffs = coeffs
            # Filter out genes that are too far away from the curve before refitting
            pred_ratios = targets / dispersion_trend(self.var.loc[targets.index, "_normed_means"], coeffs)
            good = (pred_ratios > 1e-4) & (pred_ratios < 15)
            coeffs, _, converged = self.inference.dispersion_trend_gamma_glm(covariates[good], targets[good])
            if not converged or (coeffs <= 1e-10).any():
                break
            stable = (np.log(coeffs / old_coeffs) ** 2).sum() < 1e-6
            if stable:
                break

        if not stable:
            warnings.warn(
                "The dispersion trend curve fitting did not converge. Switching to a local dispersion trend.",
                UserWarning,
                stacklevel=2,
            )

            self._fit_local_dispersion_trend(vst)
            return

        trend_coeffs = {"a0": float(coeffs[0]), "a1": float(coeffs[1])}
        if vst:
            self.uns["vst_trend_coeffs"] = trend_coeffs
        else:
            self.uns["trend_coeffs"] = trend_coeffs

            self.var["fitted_dispersions"] = np.full(self.n_vars, np.nan)
            self.uns["disp_function_type"] = "parametric"
            self.var.loc[self.var["non_zero"], "fitted_dispersions"] = self.disp_function(
                self.var.loc[self.var["non_zero"], "_normed_means"]
            )

    def _fit_mean_dispersion_trend(self, vst: bool = False):
        """Use the mean of dispersions as trend curve.

        Parameters
        ----------
        vst
            Whether the dispersion trend curve is being fitted as part of the VST pipeline.
        """
        disp_param_name = "vst_genewise_dispersions" if vst else "genewise_dispersions"

        self.uns["mean_disp"] = trim_mean(
            self.var.loc[self.var[disp_param_name] > 10 * self.min_disp, disp_param_name].to_numpy(),
            proportiontocut=0.001,
        )

        if vst:
            self.vst_fit_type = "mean"
        else:
            self.uns["disp_function_type"] = "mean"
        self.var["fitted_dispersions"] = np.full(self.n_vars, self.uns["mean_disp"])

    def _fit_local_dispersion_trend(self, vst: bool = False):
        """Fit the dispersion curve with a local regression of log dispersions over log means.

        Parameters
        ----------
        vst
            Whether the dispersion trend curve is being fitted as part of the VST pipeline.
        """
        disp_param_name = "vst_genewise_dispersions" if vst else "genewise_dispersions"

        if disp_param_name not in self.var:
            self.fit_genewise_dispersions(vst)

        use_for_fit = self.var[disp_param_name] > 100 * self.min_disp
        normed_means = self.var.loc[use_for_fit, "_normed_means"].to_numpy()
        trend = fit_local_regression(
            np.log(normed_means), np.log(self.var.loc[use_for_fit, disp_param_name].to_numpy()), weights=normed_means
        )

        if vst:
            self.vst_fit_type = "local"
            self.uns["vst_local_trend"] = trend
        else:
            self.uns["local_trend"] = trend

            self.var["fitted_dispersions"] = np.full(self.n_vars, np.nan)
            self.uns["disp_function_type"] = "local"
            self.var.loc[self.var["non_zero"], "fitted_dispersions"] = self.disp_function(
                self.var.loc[self.var["non_zero"], "_normed_means"]
            )

    def _vst_transform_local(self, normed_counts: np.ndarray) -> np.ndarray:
        """Apply the variance stabilizing transformation of a local dispersion trend.

        The transformation has no closed form.
        As in DESeq2, the inverse standard deviation is integrated numerically over a grid of normalized counts, and the integral is interpolated with a cubic spline.

        Parameters
        ----------
        normed_counts
            Normalized counts to transform.

        Returns
        -------
        Variance stabilized counts.
        """
        fitted_counts = self.layers["normed_counts"]
        grid = np.sinh(np.linspace(0, np.arcsinh(np.nanmax(fitted_counts)), 1000))[1:]
        dispersions = np.exp(predict_local_regression(self.uns["vst_local_trend"], np.log(grid)))
        integrand = 1 / np.sqrt(dispersions * grid**2 + np.mean(1 / self.obs["size_factors"]) * grid)
        knots = np.arcsinh((grid[1:] + grid[:-1]) / 2)
        integral = np.cumsum(np.diff(grid) * (integrand[1:] + integrand[:-1]) / 2)
        left, right = ([(3, 6 * np.polyfit(knots[end], integral[end], 3)[0])] for end in (slice(4), slice(-4, None)))
        spline = make_interp_spline(knots, integral, bc_type=(left, right))  # type: ignore[arg-type]

        low, high = np.nanquantile(fitted_counts.mean(axis=0), [0.95, 0.999])
        scale = (np.log2(high) - np.log2(low)) / (spline(np.arcsinh(high)) - spline(np.arcsinh(low)))
        return scale * (spline(np.arcsinh(normed_counts)) - spline(np.arcsinh(low))) + np.log2(low)

    def _replace_outliers(self) -> None:
        """Replace values that are filtered out (based on Cooks) with imputed values."""
        # Check that cooks distances are available. If not, compute them.
        if "cooks" not in self.layers:
            self.calculate_cooks()

        num_samples = self.n_obs
        num_vars = self.obsm["design_matrix"].shape[1]

        # Check whether cohorts have enough samples to allow refitting
        self.obs["replaceable"] = n_or_more_replicates(self.obsm["design_matrix"], self.min_replicates).values

        if self.obs["replaceable"].sum() == 0:
            # No sample can be replaced. Set self.replaced to False and exit.
            self.var["replaced"] = np.full(
                self.n_vars,
                False,
            )
            return

        # Get positions of counts with cooks above threshold
        cooks_cutoff = f.ppf(0.99, num_vars, num_samples - num_vars)
        idx = self.layers["cooks"] > cooks_cutoff
        self.var["replaced"] = idx.any(axis=0)

        if sum(self.var["replaced"] > 0):
            # Compute replacement counts: trimmed means * size_factors
            counts_to_refit_X = np.array(self.X[:, self.var["replaced"]])

            trim_base_mean = pd.DataFrame(
                np.asarray(
                    trimmed_mean(
                        counts_to_refit_X / self.obs["size_factors"].to_numpy()[:, None],
                        trim=0.2,
                        axis=0,
                    )
                ),
                index=self.var_names[self.var["replaced"]],
            )

            replacement_counts = (
                pd.DataFrame(
                    trim_base_mean.values * self.obs["size_factors"].values,
                    index=self.var_names[self.var["replaced"]],
                    columns=self.obs_names,
                )
                .astype(int)
                .T
            )

            counts_to_refit_X[self.obs["replaceable"].to_numpy()[:, None] & idx[:, self.var["replaced"]]] = (
                replacement_counts.values[self.obs["replaceable"].to_numpy()[:, None] & idx[:, self.var["replaced"]]]
            )
            self.layers["replace_counts"] = np.array(self.X)
            self.layers["replace_counts"][:, self.var["replaced"]] = counts_to_refit_X

    def _refit_without_outliers(
        self,
    ) -> None:
        """Re-run the whole DESeq2 pipeline with replaced outliers."""
        assert self.refit_cooks, "Trying to refit Cooks outliers but the 'refit_cooks' flag is set to False"

        # Check that _replace_outliers() was previously run.
        if "replaced" not in self.var:
            self._replace_outliers()

        # Only refit genes for which replacing outliers hasn't resulted in all zeroes
        new_all_zeroes = (self.layers["replace_counts"][:, self.var["replaced"]] == 0).all(axis=0)

        self.var["refitted"] = self.var["replaced"].copy()
        # Only replace if genes are not all zeroes after outlier replacement
        self.var.loc[self.var["refitted"], "refitted"] = ~new_all_zeroes

        # Take into account new all-zero genes
        if new_all_zeroes.sum() > 0:
            self.var.loc[self.new_all_zeroes_genes, "_normed_means"] = 0
            self.varm["LFC"].loc[self.new_all_zeroes_genes, :] = 0

        if self.var["refitted"].sum() == 0:  # if no gene can be refitted, we can skip
            return

        if isinstance(self.new_all_zeroes_genes, pd.MultiIndex):
            raise ValueError

        counts_to_refit = self.counts_to_refit
        sub_dds = DeseqDataSet(
            counts=pd.DataFrame(
                cast(np.ndarray, counts_to_refit.X),
                index=counts_to_refit.obs_names,
                columns=counts_to_refit.var_names,
            ),
            metadata=self.obs,
            design=self.design,
            min_mu=self.min_mu,
            min_disp=self.min_disp,
            max_disp=self.max_disp,
            refit_cooks=self.refit_cooks,
            min_replicates=self.min_replicates,
            beta_tol=self.beta_tol,
            inference=self.inference,
            quiet=self.quiet,
        )

        # Use the same size factors
        sub_dds.obs["size_factors"] = counts_to_refit.obs["size_factors"]
        sub_dds.layers["normed_counts"] = sub_dds.X / sub_dds.obs["size_factors"].to_numpy()[:, None]

        # Estimate gene-wise dispersions.
        sub_dds.fit_genewise_dispersions()

        # Compute trend dispersions.
        # Note: the trend curve is not refitted.
        sub_dds.uns["disp_function_type"] = self.uns["disp_function_type"]
        if sub_dds.uns["disp_function_type"] == "parametric":
            sub_dds.uns["trend_coeffs"] = self.uns["trend_coeffs"]
        elif sub_dds.uns["disp_function_type"] == "mean":
            sub_dds.uns["mean_disp"] = self.uns["mean_disp"]
        elif sub_dds.uns["disp_function_type"] == "local":
            sub_dds.uns["local_trend"] = self.uns["local_trend"]
        sub_dds.var["_normed_means"] = sub_dds.layers["normed_counts"].mean(axis=0)
        # Reshape in case there's a single gene to refit
        sub_dds.var["fitted_dispersions"] = sub_dds.disp_function(sub_dds.var["_normed_means"])

        # Estimate MAP dispersions.
        # Note: the prior variance is not recomputed.
        sub_dds.uns["_squared_logres"] = self.uns["_squared_logres"]
        sub_dds.uns["prior_disp_var"] = self.uns["prior_disp_var"]

        sub_dds.fit_MAP_dispersions()

        # Estimate log-fold changes (in natural log scale)
        sub_dds.fit_LFC()

        # Replace values in main object
        self.var.loc[self.var["refitted"], "_normed_means"] = sub_dds.var["_normed_means"]
        self.varm["LFC"][self.var["refitted"]] = sub_dds.varm["LFC"]
        self.var.loc[self.var["refitted"], "genewise_dispersions"] = sub_dds.var["genewise_dispersions"]
        self.var.loc[self.var["refitted"], "fitted_dispersions"] = sub_dds.var["fitted_dispersions"]
        self.var.loc[self.var["refitted"], "dispersions"] = sub_dds.var["dispersions"]

        self.layers["replace_cooks"] = self.layers["cooks"].copy()

        for col in np.where(self.var["refitted"])[0]:
            self.layers["replace_cooks"][self.obs["replaceable"], col] = 0.0

    def _fit_iterate_size_factors(
        self, niter: int = 10, quant: float = 0.95, control_mask: np.ndarray | None = None
    ) -> None:
        """
        Fit size factors using the ``iterative`` method.

        Used when each gene has at least one zero.

        Parameters
        ----------
        niter
            Maximum number of iterations to perform.
        quant
            Quantile value at which negative likelihood is cut in the optimization.
        control_mask
            Boolean mask over genes restricting the size factor fit to control
            genes. If None (default), all genes are used.

        """
        # Initialize size factors and normed counts fields
        self.obs["size_factors"] = np.ones(self.n_obs)
        self.layers["normed_counts"] = self.X

        # Reduce the design matrix to an intercept and reconstruct at the end
        self.obsm["design_matrix_buffer"] = self.obsm["design_matrix"].copy()
        self.obsm["design_matrix"] = pd.DataFrame(1, index=self.obs_names, columns=["Intercept"])

        # Fit size factors using MLE
        def objective(p, counts, unscaled_mu, dispersions):
            sf = np.exp(p - np.mean(p))
            mu = unscaled_mu * sf[:, None]
            nll = nb_nll(counts=counts, mu=mu, alpha=dispersions)
            # Take out the lowest likelihoods (highest neg) from the sum
            kept = nll < np.quantile(nll, quant)
            gradient = ((mu - counts) / (1 + dispersions * mu))[:, kept].sum(axis=1)
            return nll[kept].sum(), gradient - gradient.mean()

        for i in range(niter):
            # Estimate dispersions based on current size factors
            self.fit_genewise_dispersions()

            # Restrict the genes contributing to the size factor fit to the
            # control genes, if any were provided
            if control_mask is not None and not control_mask.all():
                iter_gene_mask = control_mask & self.var["non_zero"].to_numpy()
                if not iter_gene_mask.any():
                    raise ValueError("No control gene has non-zero counts, cannot fit iterative size factors.")
            else:
                iter_gene_mask = self.var["non_zero"].to_numpy()
            iter_gene_idx = np.arange(self.n_vars)[iter_gene_mask]

            # Use a mean trend curve
            use_for_mean_genes = self.var_names[
                (self.var["genewise_dispersions"] > 10 * self.min_disp) & self.var["non_zero"]
            ]

            if len(use_for_mean_genes) == 0:
                logger.warning("No genes have a dispersion above 10 * min_disp in _fit_iterate_size_factors.")
                break

            mean_disp = trim_mean(
                self[:, use_for_mean_genes].var["genewise_dispersions"],
                proportiontocut=0.001,
            )

            self.var["fitted_dispersions"] = np.ones(self.n_vars) * mean_disp
            self.fit_dispersion_prior()
            self.fit_MAP_dispersions()
            old_sf = self.obs["size_factors"].copy()

            # Fit size factors using MLE
            res = minimize(
                objective,
                np.log(old_sf),
                args=(
                    self.X[:, iter_gene_idx],
                    self.layers["_mu_hat"][:, iter_gene_idx] / old_sf.to_numpy()[:, None],
                    self.var.loc[iter_gene_mask, "dispersions"].to_numpy(),
                ),
                jac=True,
                method="L-BFGS-B",
            )

            self.obs["size_factors"] = np.exp(res.x - np.mean(res.x))

            if not res.success:
                logger.warning("A size factor fitting iteration failed.")
                break

            if (i > 1) and np.sum((np.log(old_sf) - np.log(self.obs["size_factors"])) ** 2) < 1e-4:
                break
            elif i == niter - 1:
                logger.warning("Iterative size factor fitting did not converge.")

        # Restore the design matrix and free buffer
        self.obsm["design_matrix"] = self.obsm["design_matrix_buffer"].copy()
        del self.obsm["design_matrix_buffer"]

        # Store normalized counts
        self.layers["normed_counts"] = self.X / self.obs["size_factors"].to_numpy()[:, None]

    def _check_full_rank_design(self):
        """Check that the design matrix has full column rank."""
        rank = np.linalg.matrix_rank(self.obsm["design_matrix"])
        num_vars = self.obsm["design_matrix"].shape[1]

        if rank < num_vars:
            warnings.warn(
                "The design matrix is not full rank, so the model cannot be "
                "fitted, but some operations like design-free VST remain possible. "
                "To perform differential expression analysis, please remove the design "
                "variables that are linear combinations of others.",
                UserWarning,
                stacklevel=2,
            )

    def _check_design_scale(self):
        """Check that the columns of the design matrix do not take large values."""
        design_matrix = self.obsm["design_matrix"]
        large = design_matrix.columns[(design_matrix.mean().abs() > 5) | (design_matrix.std() > 5)]

        if len(large) > 0:
            warnings.warn(
                f"The columns {list(large)} of the design matrix have a mean or a standard deviation "
                "larger than 5, which can make the model fits overflow or fail to converge. "
                "Please center and scale the corresponding continuous covariates.",
                UserWarning,
                stacklevel=3,
            )
