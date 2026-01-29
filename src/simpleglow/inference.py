from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal
import multiprocessing as mp
import numpy as np

try:
    import emcee
except ImportError as e: # pragma: no cover
    raise ImportError("Install MCMC extras: pip install -e '.[mcmc]") from e
    
from .model import flux_from_state, compute_time_state

PriorType = Literal["uniform", "log_uniform", "normal"]

@dataclass(frozen=True)
class PriorRule:
    """
    Container describing a prior distribution for a single model parameter.

    This class stores the minimal information needed to define common
    one-dimensional priors used in inference (e.g., MCMC or nested sampling).
    The interpretation of the fields depends on the value of `kind`.

    Supported prior types
    ---------------------
    - "uniform":
        Uniform prior over the interval [lo, hi].
        Requires: lo, hi

    - "log_uniform":
        Log-uniform (Jeffreys) prior over the interval [lo, hi].
        Requires: lo, hi
        Notes: lo and hi must be strictly positive.

    - "normal":
        Gaussian (normal) prior with mean `mu` and standard deviation `sigma`.
        Requires: mu, sigma

    Parameters
    ----------
    kind : {"uniform", "log_uniform", "normal"}
        Type of prior distribution.

    lo : float, optional
        Lower bound of the prior (used for uniform and log-uniform priors).

    hi : float, optional
        Upper bound of the prior (used for uniform and log-uniform priors).

    mu : float, optional
        Mean of the normal prior.

    sigma : float, optional
        Standard deviation of the normal prior.

    Notes
    -----
    - This class does not perform validation; consistency checks
      (e.g., required parameters, positivity of bounds) should be handled
      by the code that consumes this object.
    - The dataclass is frozen, making instances immutable and hashable.
    """

    kind: PriorType
    lo: float | None = None
    hi: float | None = None
    mu: float | None = None
    sigma: float | None = None

Array = np.ndarray
Mode = Literal["jet","nr"]
# -------------------------
# Data container
# -------------------------
@dataclass(frozen=True)
class Dataset:
    """
    Immutable container for observational data points.

    This class stores one-dimensional arrays describing a set of flux
    density measurements at given observer times and frequencies. All
    inputs are converted to 1D NumPy arrays of type ``float`` upon
    initialization.

    Parameters
    ----------
    t : array_like
        Observer-frame time in seconds.

    nu : array_like
        Observed frequency in Hertz.

    f : array_like
        Observed flux density in erg s⁻¹ Hz⁻¹ cm⁻².

    sigma : array_like
        1-sigma uncertainty on the flux density, in the same units as ``f``.

    Attributes
    ----------
    t : np.ndarray
        1D array of observer times (seconds).

    nu : np.ndarray
        1D array of observing frequencies (Hertz).

    f : np.ndarray
        1D array of flux densities (erg s⁻¹ Hz⁻¹ cm⁻²).

    sigma : np.ndarray
        1D array of 1-sigma flux uncertainties.

    Notes
    -----
    - All inputs are cast to ``float`` and flattened to 1D arrays using
      ``reshape(-1)``.
    - No explicit consistency checks are performed; the caller is
      responsible for ensuring that all arrays have the same length and
      correspond to the same data points.
    - The class is frozen (immutable). Internal casting is handled via
      ``__post_init__`` using ``object.__setattr__``.
    """
    t: Array
    nu: Array
    f: Array
    sigma: Array
    
    def __post_init__(self):
        object.__setattr__(self, "t", np.asarray(self.t, dtype=float).reshape(-1))
        object.__setattr__(self, "nu", np.asarray(self.nu, dtype=float).reshape(-1))
        object.__setattr__(self, "f", np.asarray(self.f, dtype=float).reshape(-1))
        object.__setattr__(self, "sigma", np.asarray(self.sigma, dtype=float).reshape(-1))

# -------------------------
# Parameterization
# -------------------------
@dataclass(frozen=True)
class ParamSpec:
    """
    Specification for mapping a sampled parameter vector ``theta`` to
    keyword arguments accepted by the physical model.

    A ``ParamSpec`` defines:
    - which parameters are sampled and in what order,
    - which parameters are fixed,
    - how parameters are transformed or interpreted,
    - and which parameters must be present for a given model mode.

    The ``unpack`` method converts a 1D array ``theta`` into a dictionary
    of model keyword arguments with a unified signature.

    Parameters
    ----------
    mode : str
        Model mode. Supported values are:
        - "jet": relativistic jet model; requires
          Ek_iso, Gamma0, theta0, theta_obs
        - "nr": non-relativistic model; requires
          beta0, m, f_factor

        The value is normalized to lowercase and stripped of whitespace.

    names : tuple of str
        Names of the sampled parameters, in the same order as elements
        appear in ``theta``.

    fixed : dict of str to float
        Parameters that are not sampled and are held fixed.

    log10 : tuple of str, optional
        Names of parameters that are sampled in log10-space. This field
        documents intent but is not applied inside ``unpack``.

    priors : dict of str to PriorRule, optional
        Prior rules for parameters in ``theta``-space.

    Notes
    -----
    - This class does not apply priors or log-space transforms; it only
      defines the bookkeeping needed to construct model inputs.
    - The dataclass is frozen (immutable). Mode normalization is handled
      in ``__post_init__``.
    """
    
    mode: str
    names: tuple[str, ...]
    fixed: dict[str, float]
    log10: tuple[str, ...] = ()
    priors: dict[str, PriorRule] = None
    
    def __post_init__(self):
        object.__setattr__(self, "mode", self.mode.strip().lower())
    
    def unpack(self, theta: Array) -> dict:
        """
        Convert a sampled parameter vector into model keyword arguments.

        Parameters
        ----------
        theta : array_like
            1D array of sampled parameter values. Its length must match
            ``len(self.names)``.

        Returns
        -------
        dict
            Dictionary of keyword arguments suitable for passing directly
            to the model implementation. All required parameters are
            present; parameters not relevant to the selected mode are
            included with value ``None``.

        """
        theta = np.asarray(theta, dtype = float)
        if theta.size != len(self.names):
            raise ValueError(f"theta has size {theta.size} but ParamSpec expect {len(self.names)}")
            
        d = dict(self.fixed)
        # Apply transforms for sampled params
        for name, val in zip(self.names, theta):
            d[name] = float(val)
        d.update({name: float(val) for name, val in zip(self.names, theta)})
        
        # Ensure unified signature keys exist (set missing to None)
        # Common required:
        for key in ["z", "n0", "r0", "k", "p", "epsilon_e", "epsilon_B"]:
            if key not in d:
                raise ValueError(f"Missing required parameter '{key}' in ParamSpec.fixed or ParamSpec.names")
        
        # Mode-specific: fill the other branch with None
        if self.mode == "jet":
            for key in ["Gamma0", "Ek_iso", "theta0", "theta_obs"]:
                if key not in d:
                    raise ValueError(f"Missing required parameter '{key}' in ParamSpec.fixed or ParamSpec.names")
            d.setdefault("beta0", None)
            d.setdefault("m", None)
            d.setdefault("f_factor", None)
        elif self.mode == "nr":
            for key in ["beta0", "m", "f_factor"]:
                if key not in d:
                    raise ValueError(f"Missing required parameter '{key}' in ParamSpec.fixed or ParamSpec.names")
            d.setdefault("Gamma0", None)
            d.setdefault("Ek_iso", None)
            d.setdefault("theta0", None)
            d.setdefault("theta_obs", None)
        else:  # pragma: no cover
            raise ValueError(f"Unknown mode: {self.mode}")
        
        return d

# -------------------------
# Likelihood / priors
# -------------------------

class Prior:
    """
    Log-prior evaluator for a parameter vector ``theta``.

    This object converts a :class:`ParamSpec` prior specification into a
    callable that returns the total log prior probability, ``log p(theta)``.
    Each element of ``theta`` is matched to a parameter name via
    ``spec.names`` and evaluated using the corresponding :class:`PriorRule`.

    Supported prior rules
    ---------------------
    - "uniform":
        Flat prior within bounds. Outside bounds returns ``-np.inf``.
        If the parameter name is listed in ``spec.log10``, the bounds are
        interpreted in log10-space (i.e., checks ``lo <= log10(val) <= hi``).

    - "normal":
        Gaussian prior with mean ``mu`` and standard deviation ``sigma``.
        Contributes the standard normal log-density.

    - "log_uniform":
        Jeffreys / log-flat prior for positive parameters within bounds:
        returns ``-log(val)`` plus truncation. Requires ``val > 0`` and
        ``lo <= val <= hi``; otherwise returns ``-np.inf``.

    Notes
    -----
    - The prior is evaluated in the units/parameterization of ``theta`` as
      passed in, except for parameters listed in ``spec.log10`` under the
      "uniform" rule, where bounds are applied to ``log10(val)``.
    - Missing prior rules for any sampled parameter raise ``ValueError``.
    - This object does not validate that each PriorRule has the required
      fields set (e.g. ``lo/hi`` or ``mu/sigma``); invalid rules may raise
      ``TypeError``/``ValueError`` at evaluation time.
    """
    def __init__(self, spec: ParamSpec):
        """
        Parameters
        ----------
        spec : ParamSpec
            Parameter specification containing the sampled parameter names
            and the prior rules mapping.

        """
        if spec.priors is None:
            raise ValueError("spec.priors must be provided for Prior")
        self.names = spec.names
        self.rules = spec.priors
        self.log10 = spec.log10
        
    def __call__(self, theta: np.ndarray) -> float:
        """
        Evaluate the total log prior for a given parameter vector.

        Parameters
        ----------
        theta : array_like
            1D parameter vector in the same order as ``self.names``.

        Returns
        -------
        float
            Total log prior probability. Returns ``-np.inf`` if any parameter
            violates a bounded prior constraint.

        """
        theta = np.asarray(theta, float)
        lp = 0.0
        for name, val in zip(self.names, theta):
            rule = self.rules.get(name)
            if rule is None:
                raise ValueError(f"No prior rule for parameter '{name}'")
                
            if name in self.log10:
                if np.any(~np.isfinite(val)) or np.any(val < -1e-30):
                    val = np.clip(val, 1e-300, np.inf)
                val = np.log10(val)
                
            if rule.kind == "uniform":
                if not (rule.lo <= val <= rule.hi):
                    return -np.inf
            elif rule.kind == "normal":
                lp += -0.5 * ((val - rule.mu) / rule.sigma) ** 2 - np.log(rule.sigma * np.sqrt(2*np.pi))

            elif rule.kind == "log_uniform":
                # only meaningful if val is linear-positive in theta-space
                if val <= 0 or not (rule.lo <= val <= rule.hi):
                    return -np.inf
                lp += -np.log(val)

            else:
                raise ValueError(f"Unknown prior kind: {rule.kind}")

        return float(lp)

def gaussian_loglike(resid: Array, sigma: Array) -> float:
    """
    Compute the Gaussian log-likelihood for a set of residuals.

    This function evaluates the log-likelihood assuming independent,
    normally distributed errors with known standard deviations.

    Parameters
    ----------
    resid : array_like
        Residuals between the observed data and the model prediction
        (e.g., data − model).

    sigma : array_like
        1-sigma uncertainties associated with each residual. Must have
        the same shape as ``resid``.

    Returns
    -------
    float
        The total Gaussian log-likelihood.

    Notes
    -----
    - The likelihood is given by:
      ``-0.5 * sum[(resid / sigma)^2 + log(2π σ^2)]``.
    """
    return float(-0.5 * np.sum((resid / sigma) ** 2.0 + np.log(2.0 * np.pi * sigma ** 2.0)))
    
def log_probability(theta: Array, data: Dataset, model_fn: Callable[[Array, Array, Array], Array], prior_fn: Callable[[Array], float], ) -> float:
    """
    Compute the total log-posterior probability for a parameter vector.

    Parameters
    ----------
    theta : array_like
        1D array of sampled parameters.

    data : Dataset
        Observational data container holding times, frequencies, fluxes,
        and uncertainties.

    model_fn : callable
        Model function with signature
        ``model_fn(t, nu, theta) -> f_model``, where ``t`` and ``nu`` are
        arrays from ``data`` and ``f_model`` is the predicted flux
        density array.

    prior_fn : callable
        Prior function with signature ``prior_fn(theta) -> log_prior``.

    Returns
    -------
    float
        Total log-posterior probability. Returns ``-np.inf`` if the prior
        is invalid, the model fails, or any non-finite values are produced.
    """
    lp = float(prior_fn(theta))
    if not np.isfinite(lp):
        return -np.inf
    f_model = model_fn(data.t, data.nu, theta)
    if f_model is None:
        return -np.inf
    if not np.all(np.isfinite(f_model)):
        return -np.inf
    f_model = np.asarray(f_model, dtype=float)
        
    if not np.all(np.isfinite(f_model)):
        return -np.inf
    
    resid = data.f - f_model
    ll = gaussian_loglike(resid, data.sigma)
    return float(lp + ll)


# -------------------------
# Walker init + run
# -------------------------
def initialize_walkers(theta01: Array, nwalkers: int, frac: float = 1e-3, rng: np.random.Generator | None = None, ) -> Array:
    """
    Initialize MCMC walkers around an initial parameter vector.

    Parameters
    ----------
    theta01 : array_like
        Reference parameter vector around which walkers are initialized.

    nwalkers : int
        Number of walkers to generate.

    frac : float, optional
        Fractional width of the Gaussian perturbations. The standard
        deviation for each parameter is ``frac * |theta01|`` (or
        ``frac`` if the parameter value is zero). Default is ``1e-3``.

    rng : np.random.Generator, optional

    Returns
    -------
    np.ndarray
        Array of shape ``(nwalkers, len(theta01))`` containing the
        initialized walker positions.

    Notes
    -----
    - This initialization assumes that ``theta01`` is a reasonable
      starting point for the sampler.
    """
    rng = rng or np.random.default_rng()
    theta01 = np.asarray(theta01, dtype=float)
    scale = frac * np.where(theta01 != 0.0, np.abs(theta01), 1.0)
    return theta01 + rng.normal(size=(nwalkers, theta01.size)) * scale

class ModelFn:
    """
    Callable model wrapper for evaluating flux densities at (t, nu) points.

    Instances are callable and can be passed directly to likelihood or
    posterior evaluation routines.

    Parameters
    ----------
    spec : ParamSpec
        Parameter specification defining how the sampled parameter vector
        ``theta`` is unpacked into model keyword arguments.

    use_smooth : bool
        If True, use the smooth flux component (index 1) returned by
        ``flux_from_state``. If False, use the standard flux component
        (index 0).

    Notes
    -----
    - The model is evaluated point-wise and grouped by unique observer
      times, so the dynamical state is computed once per unique time.
    - Model failures, non-finite values, or non-physical fluxes result in
      NaNs, allowing the likelihood to reject the parameter set.
    """
    def __init__(self, spec, use_smooth):
        self.spec = spec
        self.use_smooth = use_smooth

    def __call__(self, t, nu, theta):
        """
        Evaluate the model flux density.

        Parameters
        ----------
        t : array_like
            Observer-frame times (seconds).

        nu : array_like
            Observing frequencies (Hertz). Must have the same shape as ``t``.

        theta : array_like
            1D sampled parameter vector to be unpacked using ``spec``.

        Returns
        -------
        np.ndarray
            Model-predicted flux densities with the same shape as ``t``.
            Returns an array of NaNs if the model evaluation fails.

        Notes
        -----
        - The function assumes that each element of ``t`` corresponds to
          a single observing frequency in ``nu``.
        - Flux values that are negative, non-finite, or extremely small
          are clipped to non-negative finite values.
        """
        params = self.spec.unpack(theta)
        if self.use_smooth:
            flux_index = 1
        else:
            flux_index = 0
        t = np.asarray(t, float).reshape(-1)
        nu = np.asarray(nu, float).reshape(-1)

        f = np.empty_like(t, dtype=float)

        unique_t, inv = np.unique(t, return_inverse=True)
        for j, tj in enumerate(unique_t):
            idx = np.where(inv == j)[0]
            state = compute_time_state(float(tj), **params)
            out = flux_from_state(nu[idx], state, p=params["p"], z=params["z"])
            val = out[flux_index]*state.past_factor
            # Guard: allow flux_from_state to signal failure with -1 etc.
            expected_shape = nu[idx].shape
            if val.shape != expected_shape:
                return np.full(expected_shape, np.nan)

            if np.any(~np.isfinite(val)) or np.any(val < -1e-30):
                val = np.clip(val, 0.0, np.inf)
            f[idx] = val
            
            if val.shape != nu[idx].shape or np.any(~np.isfinite(val)) or np.any(val < 0):
                return np.full_like(val, np.nan)

        return f

def logprob_emcee(th: Array, data: Dataset, model_fn, prior_fn) -> float:
    """
    Adapter for ``emcee`` log-probability interface.

    Parameters
    ----------
    th : array_like
        1D parameter vector.

    data : Dataset
        Observational data container.

    model_fn : callable
        Model evaluation function with signature
        ``model_fn(t, nu, theta) -> f_model``.

    prior_fn : callable
        Prior evaluation function with signature
        ``prior_fn(theta) -> log_prior``.

    Returns
    -------
    float
        Log-posterior probability value.
    """
    return log_probability(th, data, model_fn=model_fn, prior_fn=prior_fn)

def run_mcmc(
    data: Dataset,
    model_fn: Callable[[Array, Array, Array], Array],
    prior_fn: Callable[[Array], float],
    theta01: Array,
    nwalkers: int = 32,
    nsteps: int = 2000,
    nburn: int = 500,
    thin: int = 1,
    frac_init: float = 1e-3,
    rng: np.random.Generator | None = None,
    progress: bool = True,
    nproc: int | None = None,
):
    """
    Run an ensemble MCMC sampler (emcee) and return the sampler and flattened chain.

    This is a convenience wrapper around :class:`emcee.EnsembleSampler` that:
    1) initializes walker positions around an initial guess,
    2) runs MCMC for a fixed number of steps (optionally in parallel),
    3) extracts a flattened post-burn-in chain.

    Parameters
    ----------
    data : Dataset
        Observational data container.

    model_fn : callable
        Model evaluation function with signature
        ``model_fn(t, nu, theta) -> f_model``.

    prior_fn : callable
        Prior evaluation function with signature
        ``prior_fn(theta) -> log_prior``.

    theta01 : array_like
        Initial parameter vector (length ``ndim``) used as the center for
        walker initialization.

    nwalkers : int, optional
        Number of ensemble walkers. A common heuristic is ``nwalkers >= 2*ndim``.
        Default is 32.

    nsteps : int, optional
        Number of MCMC steps to run (including burn-in). Default is 2000.

    nburn : int, optional
        Number of initial steps to discard when extracting the returned chain.
        Default is 500.

    thin : int, optional
        Thinning factor applied when extracting the returned chain. Default is 1.

    frac_init : float, optional
        Fractional scatter used to initialize walkers around ``theta01`` (see
        :func:`initialize_walkers`). Default is 1e-3.

    rng : np.random.Generator, optional
        Random number generator used for walker initialization. If ``None``,
        a default generator is created inside :func:`initialize_walkers`.

    progress : bool, optional
        Whether to show emcee's progress bar. Default is True.

    nproc : int, optional
        Number of processes to use for parallel likelihood evaluation.
        If ``None`` or ``<= 1``, runs in serial. If ``> 1``, uses a
        multiprocessing pool with the "spawn" start method (safer on macOS).

    Returns
    -------
    sampler : emcee.EnsembleSampler
        The configured sampler after running MCMC. You can use this to inspect
        diagnostics (acceptance fractions, autocorrelation time, full chains, etc.).

    chain : np.ndarray
        Flattened post-burn-in chain of shape ``(n_samples, ndim)``, produced by
        ``sampler.get_chain(discard=nburn, thin=thin, flat=True)``.
    """
    theta01 = np.asarray(theta01, dtype=float)
    ndim = theta01.size
    if nwalkers < 2 * ndim:
        raise ValueError("nwalkers should be at least ~2*ndim")

    p0 = initialize_walkers(theta01, nwalkers=nwalkers, frac=frac_init, rng=rng)

    if nproc is None or nproc <= 1:
        sampler = emcee.EnsembleSampler(
            nwalkers, ndim, logprob_emcee, args=(data, model_fn, prior_fn)
        )
        sampler.run_mcmc(p0, nsteps, progress=progress)
    else:
        ctx = mp.get_context("spawn")  # safest on macOS
        with ctx.Pool(processes=nproc) as pool:
            sampler = emcee.EnsembleSampler(
                nwalkers, ndim, logprob_emcee, args=(data, model_fn, prior_fn), pool=pool
            )
            sampler.run_mcmc(p0, nsteps, progress=progress)

    chain = sampler.get_chain(discard=nburn, thin=thin, flat=True)
    return sampler, chain
