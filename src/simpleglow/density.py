from __future__ import annotations

import numpy as np
from astropy.constants import m_p

mp = m_p.cgs.value
def rho_func(n0,r0,k,radius):
	"""
    Compute a simple power-law density profile.

    The density is assumed to follow:
    ``rho(r) = m_p * n0 * (r / r0)^(-k)``,
    where ``n0`` is the number density at radius ``r0``.

    Parameters
    ----------
    n0 : float
        Number density normalization (e.g., in cm⁻³) at radius ``r0``.

    r0 : float
        Reference radius corresponding to ``n0``.

    k : float
        Power-law index of the density profile.

    radius : float or array_like
        Radius (or radii) at which to evaluate the density.

    Returns
    -------
    float or np.ndarray
        Mass density at the given radius (same shape as ``radius``).
    """
	rho = mp*n0*((radius/r0)**(-k))
	return rho
