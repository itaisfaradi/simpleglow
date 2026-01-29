from __future__ import annotations
import numpy as np

########### NON-SPREADING JET ONLY ###########

def non_spreading_jet(t_on,Gamma0,delta_theta,k,t_dec,t_jb,t_nr):
    """
    Compute the dynamical evolution of a non-spreading relativistic jet (see Beniamini et al. 2023)

    Parameters
    ----------
    t_on : float
        Observer-frame time at which to evaluate the jet dynamics.

    Gamma0 : float
        Initial bulk Lorentz factor of the jet.

    delta_theta : float
        Angle between the jet axis and the line of sight (radians).

    k : float
        Power-law index of the external density profile
        (rho ∝ r^(-k)).

    t_dec : float
        Deceleration time of the jet.

    t_jb : float
        Jet break time. Included for completeness but not explicitly
        used in the non-spreading evolution.

    t_nr : float
        Time of transition to the non-relativistic regime.

    Returns
    -------
    temp_u1 : float
        Four-velocity (Γβ) of the jet at time ``t_on``.

    temp_Gamma1 : float
        Bulk Lorentz factor Γ at time ``t_on``.

    temp_beta1 : float
        Dimensionless velocity β = v/c at time ``t_on``.

    temp_a1 : float
        Doppler factor-related geometric term,
        ``(1 - β) / (1 - β cos(delta_theta))``.

    Notes
    -----
    - For ``t_on <= t_dec``, the jet coasts with constant Γ = Γ₀.
    - For ``t_dec < t_on <= t_nr``, the jet decelerates according to the
      relativistic Blandford–McKee scaling.
    - For ``t_on > t_nr``, the evolution follows the non-relativistic
      Sedov–Taylor scaling.
    - The jet opening angle is assumed constant (no lateral spreading).
    """
    beta0 = np.sqrt(1.-(1./(Gamma0**2.))) # initial velocity
    ## creating gamma*beta vector
    if t_on <= t_dec:
        temp_u1 = Gamma0*beta0
    elif t_dec <= t_on <= t_nr:
        temp_u1 = Gamma0*beta0* \
                ((t_on/t_dec)**((k-3.)/(8.-2.*k)))
    elif t_on >= t_nr:
        temp_u1 = Gamma0*beta0* \
                ((t_nr/t_dec)**((k-3.)/(8.-2.*k)))* \
                ((t_on/t_nr)**((k-3.)/(5.-k)))
    temp_beta1 = temp_u1/np.sqrt(1+temp_u1**2.)
    temp_Gamma1 = 1./np.sqrt(1-temp_beta1**2.)
    temp_a1 = (1.-temp_beta1)/(1.-temp_beta1*np.cos(delta_theta))
    return temp_u1, temp_Gamma1, temp_beta1, temp_a1

def radius_non_spreading(time,t_dec,r_dec,t_jb,t_nr,k):
    """
    Compute the shock radius evolution for a non-spreading jet.

    The radius follows piecewise power-law scalings in observer time,
    transitioning from a coasting phase through relativistic deceleration
    and into the non-relativistic regime.

    Parameters
    ----------
    time : float
        Observer-frame time at which to evaluate the radius.

    t_dec : float
        Deceleration time of the jet.

    r_dec : float
        Shock radius at the deceleration time ``t_dec``.

    t_jb : float
        Jet break time. Included for completeness but not explicitly used
        in the non-spreading evolution.

    t_nr : float
        Time of transition to the non-relativistic regime.

    k : float
        Power-law index of the external density profile
        (rho ∝ r^(-k)).

    Returns
    -------
    float
        Shock radius at the given observer time.

    Notes
    -----
    - For ``time <= t_dec``, the radius grows linearly with time
      (coasting phase).
    - For ``t_dec < time <= t_nr``, the evolution follows the
      Blandford–McKee self-similar solution.
    - For ``time > t_nr``, the evolution follows the non-relativistic
      Sedov–Taylor scaling.
    - The jet opening angle is assumed constant (no lateral spreading).
    """
    if time <= t_dec:
        temp_radius1 = r_dec*(time/t_dec)
    elif t_dec < time <= t_nr:
        temp_radius1 = r_dec*((time/t_dec)**(1./(4.-k)))
    elif t_nr < time:
        temp_radius1 = r_dec*((t_nr/t_dec)**(1./(4.-k)))*((time/t_nr)**(2./(5.-k)))
    return temp_radius1

def solve_Gamma_for_nsj(x,time_off,Gamma0,delta_theta,t_dec,t_nr,k):
    """
    Root function for solving the Lorentz factor of a non-spreading jet.

    This function is designed to be used with a root-finding algorithm
    (e.g., ``scipy.optimize.root`` or ``brentq``) to solve for the bulk
    Lorentz factor Γ at a given observer time offset.

    The solution enforces consistency between the assumed Γ (passed as
    ``x``) and the expected four-velocity evolution of a non-spreading
    jet evaluated at the corresponding on-axis time.

    Parameters
    ----------
    x : float
        Trial value of the bulk Lorentz factor Γ.

    time_off : float
        Observer-frame time offset (off-axis time).

    Gamma0 : float
        Initial bulk Lorentz factor of the jet.

    delta_theta : float
        Angle between the jet axis and the line of sight (radians).

    t_dec : float
        Deceleration time of the jet.

    t_nr : float
        Time of transition to the non-relativistic regime.

    k : float
        Power-law index of the external density profile
        (rho ∝ r^(-k)).

    Returns
    -------
    float
        Difference between the expected four-velocity (Γβ) from the
        dynamical model and the trial four-velocity corresponding to
        ``x``. A root (value = 0) corresponds to a self-consistent Γ.
    """
    beta0 = np.sqrt(1.-(1./(Gamma0**2.))) # initial velocity
    Gamma = x
    beta = np.sqrt(1.-(1./Gamma**2.))
    a = (1.-beta)/(1.-beta*np.cos(delta_theta))
    Gamma = 1./np.sqrt(1.-(beta**2.))
    tempu = Gamma*beta
    t_on = time_off*a
    ## creating gamma*beta vector
    if t_on <= t_dec:
        return Gamma0*beta0 - tempu
    elif t_dec <= t_on <= t_nr:
        return Gamma0*beta0*((t_on/t_dec)**((k-3.)/(8.-2.*k))) - tempu
    elif t_on >= t_nr:
        return Gamma0*beta0*((t_nr/t_dec)**((k-3.)/(8.-2.*k)))*((t_on/t_nr)**((k-3.)/(5.-k))) - tempu
