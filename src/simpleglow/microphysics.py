# src/sfaradiglow/microphysics.py
import numpy as np
from astropy.constants import m_p, m_e, c, sigma_T

mp = m_p.cgs.value
me = m_e.cgs.value
C = c.cgs.value
sigmaT = sigma_T.cgs.value
qe = 4.8e-10 # electron charge [cgs]

def bfield_func(epsilon_B: float, rho: float, Gamma: float | None = None, beta: float | None = None) -> float:
    """
    Magnetic field from epsilon_B * post-shock internal energy density.

    Parameters
    ----------
    epsilon_B : float
        Fraction of post-shock internal energy density in magnetic fields.

    rho : float
        External mass density at the shock (g cm⁻³).

    Gamma : float, optional
        Bulk Lorentz factor of the shocked fluid. Used for the relativistic
        branch.

    beta : float, optional
        Dimensionless velocity (v/c) of the shocked fluid. Used for the
        non-relativistic branch.

    Returns
    -------
    float
        Magnetic field strength in Gauss (cgs units).
    """
    if beta is None and Gamma is None:
        raise ValueError("Provide either beta (for NR) or Gamma (for relativistic).")

    if beta is None:
        # Relativistic-ish branch
        e_int = 4.0 * Gamma * (Gamma - 1.0) * rho * (C**2)
    else:
        # NR strong shock branch: e_int ≈ (9/8) rho v^2
        v = beta * C
        e_int = (9.0 / 8.0) * rho * (v**2)

    # B^2 / (8pi) = epsilon_B * e_int
    return float(np.sqrt(8.0 * np.pi * epsilon_B * e_int))

def beta_dn(p, chi_e_0, epsilon_e):
    """
    Deep-Newtonian correction
    
    Parameters
    ----------
    p : float
        Power-law index of the electrons

    chi_e_0 : float
        Normalization for the fraction of electrons injected into the
        non-thermal population (relativistic branch).

    epsilon_e : float
        Fraction of energy in the relativistic electrons

    Returns
    -------
    float
        The deep-Newtonian transitional velocity
    """
    return np.sqrt(
        (2.0 ** (3.0 / 2.0))
        * ((p - 1.0) / (p - 2.0))
        * (chi_e_0 / epsilon_e)
        * (me / mp)
        )

def chi_e(chi_e_0, beta, beta_dn):
    """
    Deep-Newtonian correction
    Parameters
    ----------
    chi_e_0 : float
        Normalization for the fraction of electrons injected into the
        non-thermal population (relativistic branch).

    beta : float
        Velocity normalized to the speed of light
    
    beta_dn : float
        The deep-Newtonian transitional velocity

    Returns
    -------
    float
        The fraction of electrons injected into the
        non-thermal population (relativistic branch).
    """
    return chi_e_0 * np.minimum(1.0, (beta / beta_dn) ** 2.0)
    
def number_electron_func(rho: float, radius: float, beta: float, p: float, epsilon_e: float, \
                            chi_e_0: float | None = None, k: float | None = None, f_factor: float | None = None, epsilon_B: float | None = None) -> float:
    """
    Compute the effective number of emitting electrons.

    This function returns the number of electrons contributing to the
    synchrotron emission, using different prescriptions for relativistic
    and non-relativistic outflows.

    Two branches are supported:

    Relativistic branch
        Activated when ``chi_e_0`` and ``k`` are provided.
        Follows the convention of Beniamini et al. (2023), where only a
        fraction of shocked electrons participate in the non-thermal
        distribution.

    Non-relativistic branch
        Activated when ``epsilon_B`` and ``f_factor`` are provided.
        Follows the prescription introduced by Chevalier (1998) and
        discussed in Sfaradi et al. (2025b), where the emitting volume
        is parameterized via a filling factor.

    Parameters
    ----------
    rho : float
        External mass density at the shock (g cm⁻³).

    radius : float
        Shock radius (cm).

    beta : float
        Dimensionless shock velocity (v/c).

    p : float
        Electron power-law index.

    epsilon_e : float
        Fraction of post-shock energy in non-thermal electrons.

    chi_e_0 : float, optional
        Normalization for the fraction of electrons injected into the
        non-thermal population (relativistic branch).

    k : float, optional
        External density power-law index (relativistic branch).

    f_factor : float, optional
        Emission filling factor defining the fraction of the shocked
        volume that contributes to the emission (non-relativistic branch).

    epsilon_B : float, optional
        Fraction of post-shock energy in magnetic fields (non-relativistic
        branch).

    Returns
    -------
    float
        Effective number of emitting electrons.

    Notes
    -----
    - Relativistic branch:
      ``N_e = (ρ / m_p) * [π / (3 − k)] * R³ * χ_e(β)``.
    - Non-relativistic branch:
      The electron number density is inferred from energy partition
      arguments and multiplied by an emitting volume
      ``(4π/3) f_factor R³``.
    """
    if chi_e_0 is not None and k is not None:
        Ne = (rho / mp) * (np.pi / (3.0 - k)) * (radius**3)
        beta_dn_val = beta_dn(p, chi_e_0, epsilon_e)
        chi_e_val = chi_e(chi_e_0, beta, beta_dn_val)
        return Ne * chi_e_val
    elif epsilon_B is not None and f_factor is not None:
        bfield = bfield_func(epsilon_B = epsilon_B, rho = rho, beta = beta)
        gamma_min_possible = 1.0
        N0 = (epsilon_e / epsilon_B) * ((bfield ** 2.0) * (p - 2.0)) / (8.0 * np.pi * (gamma_min_possible ** 2.0) * me * (C ** 2.0))
        Volume = (4.0 * np.pi / 3.0) * f_factor * (radius ** 3.0)
        return N0 * Volume
    else:
        raise ValueError("Provide either f_factor (emission filling factor) and epsilon_B (for NR) or chi_e_0 and k (for relativistic).")
    

def gamma_min_func(epsilon_e: float, p: float, Gamma: float | None = None, beta: float | None = None):
    """
    Compute the minimum electron Lorentz factor, γ_min.

    Different lower bounds are enforced depending on whether the flow is
    relativistic or non-relativistic.

    Parameters
    ----------
    epsilon_e : float
        Fraction of post-shock energy in non-thermal electrons.

    p : float
        Electron power-law index (p > 2).

    Gamma : float, optional
        Bulk Lorentz factor of the shocked fluid. Used for the relativistic
        branch.

    beta : float, optional
        Dimensionless velocity (v/c) of the shocked fluid. Used for the
        non-relativistic branch.

    Returns
    -------
    float
        Minimum electron Lorentz factor γ_min.
    """
    if Gamma is not None:
        gamma_min_possible = np.sqrt(2.0)
    elif beta is not None:
        gamma_min_possible = 1.0
    else:
        raise ValueError("Provide either beta (for NR) or Gamma (for relativistic).")
    if beta is not None:
        Gamma = 1.0 / np.sqrt(1.0 - (beta ** 2.0))
    gamma_min = epsilon_e*((p-2.)/(p-1.))*(mp/me)*(Gamma-1.)
    if gamma_min < gamma_min_possible:
        gamma_min = gamma_min_possible
    return gamma_min

def gamma_c_func(Gamma,bfield,time):
    """
    Compute the electron cooling Lorentz factor.

    Parameters
    ----------
    Gamma : float
        Bulk Lorentz factor of the emitting region.

    bfield : float
        Post-shock magnetic field strength (Gauss).

    time : float
        Effective time available for radiative cooling (seconds). In the
        relativistic case this is typically the on-axis/effective time.

    Returns
    -------
    float
        Cooling Lorentz factor γ_c.

    Notes
    -----
    - Inverse-Compton cooling is not included (FOR NOW!!).
    """
    gamma_c = 6.*np.pi*me*C/(sigmaT*Gamma*(bfield**2.)*(time))
    return gamma_c

def nu_c_func(bfield,p,epsilon_e,epsilon_B,Gamma,gamma_c,gamma_min,time):
    """
    Compute the synchrotron cooling frequency.

    Parameters
    ----------
    bfield : float
        Post-shock magnetic field strength (Gauss).

    p : float
        Electron power-law index. Included for interface consistency;
        not explicitly used in the current expression.

    epsilon_e : float
        Fraction of post-shock energy in non-thermal electrons.
        Included for interface consistency; not explicitly used.

    epsilon_B : float
        Fraction of post-shock energy in magnetic fields.
        Included for interface consistency; not explicitly used.

    Gamma : float
        Bulk Lorentz factor of the emitting region.

    gamma_c : float
        Cooling electron Lorentz factor. Included for interface
        consistency; not explicitly used.

    gamma_min : float
        Minimum electron Lorentz factor. Included for interface
        consistency; not explicitly used.

    time : float
        Effective cooling time (seconds).

    Returns
    -------
    float
        Synchrotron cooling frequency ν_c (Hz).

    Notes
    -----
    - This form is algebraically equivalent to computing ν(γ_c) using
      ``gamma_c_func`` and the synchrotron characteristic frequency.
    - Inverse-Compton cooling is not included (FOR NOW!!).
    """
    nu_c = 18.*np.pi*qe*me*C/((sigmaT**2.)*(bfield**3.)*Gamma*(time**2.))
    return nu_c

def freq_gamma_e_func(Gamma,gamma_e,B):
    """
    Compute the synchrotron characteristic frequency for a given electron energy.
    
    Parameters
    ----------
    Gamma : float
        Bulk Lorentz factor of the emitting region.

    gamma_e : float
        Electron Lorentz factor.

    B : float
        Magnetic field strength in the emitting region (Gauss).

    Returns
    -------
    float
        Synchrotron characteristic frequency (Hz).
    """
    freq = Gamma*(gamma_e**2.)*qe*B/(2.*np.pi*me*C)
    return freq

def f2ge_func(Gamma,freq,B):
    """
    Convert synchrotron frequency to electron Lorentz factor.

    Parameters
    ----------
    Gamma : float
        Bulk Lorentz factor of the emitting region.

    freq : float
        Synchrotron frequency (Hz).

    B : float
        Magnetic field strength in the emitting region (Gauss).

    Returns
    -------
    float
        Electron Lorentz factor γ_e corresponding to ``freq``.
    """
    gamma_e = np.sqrt(2.*np.pi*me*C*freq/(Gamma*qe*B))
    return gamma_e
