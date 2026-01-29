import numpy as np
from simpleglow.dynamics_nr import radius_powerlaw, beta_powerlaw

def test_radius_powerlaw_scaling():
    R0, t0, m = 1e16, 10.0, 0.8
    assert np.isclose(radius_powerlaw(t0, R0, t0, m), R0)
    r2 = radius_powerlaw(10*t0, R0, t0, m)
    assert np.isclose(r2 / R0, 10**m)

def test_beta_powerlaw_finite_and_subrel():
    beta = beta_powerlaw(t_obs=1e5, R0=1e16, t0=1e3, m=0.8)
    assert np.isfinite(beta)
    assert 0.0 <= beta < 1.0
