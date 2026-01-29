from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from scipy.optimize import fsolve, root_scalar
from .density import rho_func
from .microphysics import bfield_func, gamma_min_func, gamma_c_func, freq_gamma_e_func, nu_c_func, beta_dn, chi_e, number_electron_func
from .dynamics_nsj import radius_non_spreading, solve_Gamma_for_nsj
from .dynamics_nr import radius_powerlaw, beta_powerlaw
from .geometry import past_factor_func
from .spectrum import synchrotron_spectrum_func, nu_a_calculation
from astropy.constants import m_e, m_p, c, sigma_T, e
from .cosmology import DEFAULT_COSMOLOGY

me = m_e.cgs.value
mp = m_p.cgs.value
C = c.cgs.value
sigmaT = sigma_T.cgs.value
qe = e.esu.value

@dataclass(frozen=True)
class TimeState:
    """
    Container holding all derived physical quantities at a single observer time.

    A `TimeState` represents the dynamical and radiative state of the outflow
    evaluated at one observer-frame time `t_off`, including geometry, density,
    magnetic field, characteristic electron Lorentz factors, synchrotron break
    frequencies, and peak flux normalization.

    Attributes
    ----------
    t_off : float
        Observer-frame time (seconds) at which the state is evaluated.

    dl : float
        Luminosity distance (cm).

    a : float
        Doppler/geometric time-conversion factor used to map off-axis observer
        time to an “on-axis/effective” time. For NR mode this is 1.

    Gamma : float
        Bulk Lorentz factor.

    beta : float
        Dimensionless velocity v/c.

    R : float
        Shock radius (cm).

    rho : float
        External mass density at radius R (g cm^-3).

    B : float
        Post-shock magnetic field strength (Gauss), as computed by `bfield_func`.

    N : float
        Effective number of radiating electrons, as computed by `number_electron_func`.

    gamma_min : float
        Minimum electron Lorentz factor of the non-thermal distribution.

    gamma_c : float
        Electron Lorentz factor at which radiative cooling becomes important.

    nu_m : float
        Synchrotron characteristic frequency corresponding to `gamma_min` (Hz).

    nu_c : float
        Synchrotron cooling frequency corresponding to `gamma_c` (Hz).

    nu_a : float
        Synchrotron self-absorption frequency for the selected spectral regime (Hz),
        or a negative sentinel value if regime selection fails.

    nu_ac : float
        Additional absorption-related break frequency (Hz) associated with the
        selected regime, or a negative sentinel value if selection fails.

    spectrum_type : float
        Integer-like code (1–5) indicating which SSA/spectral ordering regime was
        selected. May be -1 for an unphysical/fallback state.

    f_nu_max : float
        Peak flux-density normalization (in the same flux-density units assumed
        by downstream routines; depends on constants used in the implementation).

    past_factor : float
        Geometric suppression factor applied for off-axis emission (dimensionless).
        For NR mode this is 1.
    """
    t_off: float
    dl: float
    a: float
    Gamma: float
    beta: float
    R: float
    rho: float
    B: float
    N: float
    gamma_min: float
    gamma_c: float
    nu_m: float
    nu_c: float
    nu_a: float
    nu_ac: float
    spectrum_type: float
    f_nu_max: float
    past_factor: float
    
def compute_time_state(time_off: float, *, z, n0, r0, k, p, epsilon_e, epsilon_B,
                       Gamma0=None, Ek_iso=None, theta0=None, theta_obs=None,
                       beta0=None, m=None, f_factor=None,
                       cosmo=DEFAULT_COSMOLOGY) -> TimeState:
    """
    Compute the dynamical + synchrotron spectral state at a given observer time.

    This function is the central “state builder” used by the model evaluator:
    given an observer-frame time and physical parameters, it computes the shock
    dynamics (Γ, β, R), microphysics (B, electron counts and Lorentz factors),
    characteristic synchrotron break frequencies (ν_m, ν_c, ν_a), and the peak
    flux normalization. The output is returned as an immutable :class:`TimeState`.

    Two evolution branches are supported, selected by which mode-specific
    parameters are provided:

    Relativistic jet branch (off-axis, non-spreading) Activated when *all* of the following are provided: ``Gamma0``, ``Ek_iso``, ``theta0``, ``theta_obs``.
        - Uses a root solve (`root_scalar`) to find Γ consistent with an off-axis time mapping via the factor `a`.
        - Computes deceleration / jet-break / NR transition times and uses `radius_non_spreading` for radius evolution.
        - Computes an off-axis “past factor” via `past_factor_func`.

    Non-relativistic / power-law branch Activated when *all* of the following are provided: ``beta0``, ``m``, ``f_factor``.
        - Uses power-law prescriptions for R(t) and β(t) via `radius_powerlaw` and `beta_powerlaw`.
        - Sets `a = 1` and `past_factor = 1`.

    Parameters
    ----------
    time_off : float
        Observer-frame time (seconds) at which to compute the state.

    z : float
        Redshift.

    n0 : float
        External number density normalization at r0 (e.g., cm^-3).

    r0 : float
        Reference radius for the density normalization (cm).

    k : float
        External density power-law index: rho ∝ r^(-k).

    p : float
        Electron power-law index.

    epsilon_e : float
        Fraction of post-shock energy in non-thermal electrons.

    epsilon_B : float
        Fraction of post-shock energy in magnetic fields.

    Gamma0 : float, optional
        Initial bulk Lorentz factor for the relativistic branch.

    Ek_iso : float, optional
        Isotropic-equivalent kinetic energy for the relativistic branch (erg).

    theta0 : float, optional
        Jet half-opening angle (radians) for the relativistic branch.

    theta_obs : float, optional
        Viewing angle (radians) for the relativistic branch.

    beta0 : float, optional
        Initial velocity (v/c) for the NR/power-law branch.

    m : float, optional
        Deceleration (power-law) index for the NR/power-law branch.

    f_factor : float, optional
        Emission filling factor (or related normalization) used by the NR branch electron-number prescription.

    cosmo : astropy.cosmology.Cosmology, optional
        Cosmology used to compute luminosity distance. Defaults to ``DEFAULT_COSMOLOGY``.

    Returns
    -------
    TimeState
        Immutable container with dynamics and spectral quantities at `time_off`.
    """
    ...

    dl_mpc = (cosmo.luminosity_distance(z)).value
    dl = dl_mpc*3.086*1e24
    
    if Gamma0 is not None and Ek_iso is not None and theta0 is not None and theta_obs is not None:
        # jet_type = currently only non spreading
        beta0 = np.sqrt(1.-(1./(Gamma0**2.))) # initial velocity
        delta_theta = theta_obs - theta0
        a0 = (1.-beta0)/(1-beta0*np.cos(delta_theta)) # Doppler ratio
        # jet constants
        A = mp*n0*(r0**k) # density [g/(cm^{3-k})]
        r_dec = (((3.-k)*Ek_iso)/(4.*np.pi*A*(C**2.)*(Gamma0**2.)))**(1/(3.-k)) # deceleration radius [cm]
        t_dec = (1.+z)*r_dec/(2.*C*(Gamma0**2.)) # deceleration time [s]
        t_jb = t_dec*((theta0*Gamma0)**((8.-2.*k)/(3.-k))) # jet break time [s]
        t_nr = t_jb*(theta0**(-2.)) # mildly relativistic time [s]
        # jet evolution
        res = root_scalar(solve_Gamma_for_nsj, bracket=[1.0, Gamma0], args=(time_off,Gamma0,delta_theta,t_dec,t_nr,k), method="brentq")
        if not res.converged:
            raise RuntimeError("root_scalar did not converge")
        temp_Gamma = float(res.root)
        temp_beta = np.sqrt(1.-(1./temp_Gamma**2.))
        temp_a = (1.-temp_beta)/(1.-temp_beta*np.cos(delta_theta))
        temp_u = temp_Gamma*temp_beta
        time_on = time_off*temp_a
        temp_radius = radius_non_spreading(time=time_on,t_dec=t_dec,r_dec=r_dec,t_jb=t_jb,t_nr=t_nr,k=k)
        # density
        temp_rho = rho_func(n0=n0,r0=r0,k=k,radius=temp_radius)
        # magnetic field
        temp_bfield = bfield_func(epsilon_B = epsilon_B, rho = temp_rho, Gamma = temp_Gamma)
        # number of electrons
        temp_N = number_electron_func(rho = temp_rho, radius = temp_radius, beta = temp_beta, p = p, epsilon_e = epsilon_e, chi_e_0 = 1., k = k)
        # multiplying factor
        temp_past_factor = past_factor_func(a=temp_a,theta0=theta0,theta_obs=theta_obs,Gamma=temp_Gamma)
        # nu_min
        temp_gamma_min = gamma_min_func(epsilon_e=epsilon_e,p=p,Gamma=temp_Gamma)
        temp_nu_m = freq_gamma_e_func(Gamma=temp_Gamma,gamma_e=temp_gamma_min,B=temp_bfield)*(1.+z)
    elif beta0 is not None and m is not None and f_factor is not None:
        Gamma0 = 1.0 / np.sqrt(1.0 - (beta0**2.0) ) # initial Lorentz factor
        # jet evolution
        t0 = r0 / (beta0 * C)
        temp_radius = radius_powerlaw(t_obs = time_off, R0 = r0, t0 = t0, m = m)
        temp_beta = beta_powerlaw(t_obs = time_off, R0 = r0, t0 = t0, m = m)
        temp_Gamma = 1.0 / np.sqrt(1.0 - (temp_beta**2.0) )
        # density
        temp_rho = rho_func(n0=n0,r0=r0,k=k,radius=temp_radius)
        # magnetic field
        temp_bfield = bfield_func(epsilon_B = epsilon_B, rho = temp_rho, beta = temp_beta)
        # number of electrons
        temp_N = number_electron_func(rho = temp_rho, radius = temp_radius, beta = temp_beta, p = p, epsilon_e = epsilon_e, epsilon_B = epsilon_B, f_factor = f_factor)
        temp_u = temp_beta * temp_Gamma
        temp_a = 1.0
        time_on = time_off*temp_a
        temp_past_factor = 1.0
        t_dec = -99.
        t_jb = -99.
        t_nr = -99.
        # nu_min
        temp_gamma_min = gamma_min_func(epsilon_e=epsilon_e,p=p,beta=temp_beta)
        temp_nu_m = freq_gamma_e_func(Gamma=temp_Gamma,gamma_e=temp_gamma_min,B=temp_bfield)*(1.+z)
    else:
        raise(ValueError("Provide either beta_0, m (deceleration index) and f_factor (emission filling factor) for NR or Gamma_0, Ek_iso, theta_0, and theta_obs (for relativistic)."))

    # nu_c
    temp_gamma_c = gamma_c_func(Gamma=temp_Gamma,bfield=temp_bfield,time=time_on)
    temp_nu_c = nu_c_func(bfield=temp_bfield,p=p,epsilon_e=epsilon_e,epsilon_B=epsilon_B,
                    Gamma=temp_Gamma,gamma_c=temp_gamma_c,gamma_min=temp_gamma_min,time=time_on)*(1.+z)
    
    # What is the synchrotron peak
    temp_f_nu_max = (me*(C**2.)*sigmaT/(3.*qe))*(temp_Gamma*temp_bfield*temp_N)/(4.*np.pi*(dl**2.))
    # Evaluating SSA frequency
    nu_a1, nu_a2, nu_a3, nu_a4, nu_a5, nu_ac1, nu_ac2, nu_ac3, nu_ac4, nu_ac5 = \
                nu_a_calculation(temp_radius, temp_Gamma, temp_bfield, temp_N, temp_gamma_min, temp_nu_m, temp_gamma_c, temp_nu_c, p, z, dl)
    # Selecting the correct regime
    if nu_a1 <= temp_nu_m <= temp_nu_c:
        temp_nu_a = nu_a1
        temp_nu_ac = nu_ac1
        temp_spectrum_type = 1
    elif temp_nu_m <= nu_a2 <= temp_nu_c:
        temp_nu_a = nu_a2
        temp_nu_ac = nu_ac2
        temp_spectrum_type = 2
    elif temp_nu_m <= nu_a3 and temp_nu_c <= nu_a3:
        temp_nu_a = nu_a3
        temp_nu_ac = nu_ac3
        temp_spectrum_type = 3
    elif temp_nu_c <= nu_a4 <= temp_nu_m:
        temp_nu_a = nu_a4
        temp_nu_ac = nu_ac4
        temp_spectrum_type = 4
    elif nu_a5 <= temp_nu_c <= temp_nu_m:
        temp_nu_a = nu_a5
        temp_nu_ac = nu_ac5
        temp_spectrum_type = 5
    else: # If for some reason that won't work we want to see it in an unphysical output
        temp_nu_a = -1.
        temp_nu_ac = -1.
        temp_spectrum_type = -1.
    
    return TimeState(
        t_off=time_off,dl=dl,
        Gamma=temp_Gamma, beta=temp_beta, a=temp_a, R=temp_radius,
        rho=temp_rho, B=temp_bfield, N=temp_N,
        gamma_min=temp_gamma_min, gamma_c=temp_gamma_c,
        nu_m=temp_nu_m, nu_c=temp_nu_c,
        nu_a=temp_nu_a, nu_ac=temp_nu_ac,spectrum_type=temp_spectrum_type,
        f_nu_max=temp_f_nu_max,
        past_factor=temp_past_factor,
    )

def flux_from_state(nu_obs, state, *, p, z):
    """
    Compute the observed synchrotron flux density from a precomputed time state.
    
    Parameters
    ----------
    nu_obs : float or array_like Observed frequency (or frequencies) in the observer frame (Hz).
    
    state : TimeState
        Precomputed dynamical and spectral state at the relevant observer time.

    p : float
        Electron power-law index.

    z : float
        Source redshift.

    Returns
    -------
    flux : np.ndarray
        Synchrotron flux density evaluated at ``nu_obs`` using the standard (non-smoothed) spectral prescription.

    flux_smooth : np.ndarray
        Synchrotron flux density evaluated at ``nu_obs`` using the smoothed spectral prescription.
    """
    # Convert to comoving/emitter-frame frequency used in your synchrotron function
    nu_on = np.atleast_1d(nu_obs).astype(float) / (1.0 + z) / state.a
    
    flux, flux_smooth = synchrotron_spectrum_func(frequency=nu_on,f_nu_max=state.f_nu_max,nu_m=state.nu_m,nu_c=state.nu_c,nu_a=state.nu_a,nu_ac=state.nu_ac,p=p,spectrum_type=state.spectrum_type)
    
    return flux, flux_smooth
