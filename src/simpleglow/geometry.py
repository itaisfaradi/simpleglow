from __future__ import annotations

# accounting for off-axis observer
def past_factor_func(a,theta0,theta_obs,Gamma):
    """
    Compute the geometric suppression (past) factor for off-axis emission.

    This function evaluates a multiplicative factor that accounts for
    relativistic beaming and geometric suppression of emission when the
    observer is located off-axis relative to the jet opening angle.

    The expression follows piecewise prescriptions depending on the
    relative values of the jet opening angle, observer angle, and
    Lorentz factor (see Beniamini et al. 2023).

    Parameters
    ----------
    a : float
        Doppler-related factor,
        ``a = (1 - β) / (1 - β cos(delta_theta))``.

    theta0 : float
        Jet half-opening angle (radians).

    theta_obs : float
        Observer viewing angle relative to the jet axis (radians).

    Gamma : float
        Bulk Lorentz factor of the emitting material.

    Returns
    -------
    float
        Geometric suppression factor applied to the emitted flux.
    """
    delta_theta = theta_obs - theta0
    if theta0 <= theta_obs <= 2.*theta0:
        past_factor = a**2.
    elif delta_theta >= theta0 > 1./Gamma:
        past_factor = ((Gamma*theta0)**2.)*(a**3.)
    elif theta0 <= 1./Gamma:
        past_factor = a**3.
    return 0.5*past_factor
