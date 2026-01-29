from __future__ import annotations
import numpy as np
from astropy.constants import c

C = c.cgs.value  # cm/s


def radius_powerlaw(t_obs: float, R0: float, t0: float, m: float) -> float:
    """
    Computes the radius assuming a simple power-law evolution
    
    Parameters
    ----------
    t_obs: float
        Time in the observer's frame in seconds
    
    R0: float
        Normalization radius in cm
        
    t0: float
        Normalization time in seconds
        
    m: float
        Temporal power-law index (m=1 means constant expansion)
        
    Returns
    -------
    float
        The radius at the observed time
    """
    return R0 * (t_obs / t0) ** m


def beta_powerlaw(t_obs: float, R0: float, t0: float, m: float) -> float:
    """
    Computes the velocity assuming a simple power-law evolution
    
    Parameters
    ----------
    t_obs: float
        Time in the observer's frame in seconds
    
    R0: float
        Normalization radius in cm
        
    t0: float
        Normalization time in seconds
        
    m: float
        Temporal power-law index (m=1 means constant expansion)
        
    Returns
    -------
    float
        The normalized velocity (v/c) at the observed time
    """
    R = radius_powerlaw(t_obs, R0, t0, m)
    v = m * R / t_obs
    beta = v / C
    # keep it physical
    return float(np.clip(beta, 0.0, 0.999999999))
