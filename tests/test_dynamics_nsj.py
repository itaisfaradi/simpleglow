import numpy as np

from simpleglow.dynamics_nsj import (
    non_spreading_jet,
    radius_non_spreading,
    solve_Gamma_for_nsj,
)


def test_non_spreading_jet_outputs_physical():
    u, Gamma, beta, a = non_spreading_jet(
        t_on=1.0,
        Gamma0=10.0,
        delta_theta=0.2,
        k=0,
        t_dec=2.0,
        t_jb=5.0,   # not used by this function but keep signature consistent
        t_nr=100.0,
    )

    assert np.isfinite(u)
    assert np.isfinite(Gamma)
    assert np.isfinite(beta)
    assert np.isfinite(a)

    assert 0.0 < beta < 1.0
    assert Gamma >= 1.0
    assert u >= 0.0
    assert a > 0.0


def test_non_spreading_jet_matches_initial_before_tdec():
    # For t_on <= t_dec, u should equal Gamma0*beta0
    Gamma0 = 10.0
    beta0 = np.sqrt(1.0 - 1.0 / (Gamma0**2))

    u, Gamma, beta, a = non_spreading_jet(
        t_on=1.0,
        Gamma0=Gamma0,
        delta_theta=0.1,
        k=0,
        t_dec=2.0,
        t_jb=5.0,
        t_nr=100.0,
    )

    assert np.isclose(u, Gamma0 * beta0, rtol=1e-12, atol=0.0)


def test_radius_non_spreading_monotonic_in_time():
    # radius should increase with time for typical parameters
    t_dec = 2.0
    r_dec = 1e17
    t_jb = 5.0
    t_nr = 100.0
    k = 0

    times = np.array([0.5, 2.0, 10.0, 100.0, 300.0])
    radii = np.array([radius_non_spreading(t, t_dec, r_dec, t_jb, t_nr, k) for t in times])

    assert np.all(np.isfinite(radii))
    assert np.all(radii > 0.0)
    assert np.all(np.diff(radii) >= 0.0)


def test_radius_non_spreading_equals_rdec_at_tdec():
    t_dec = 2.0
    r_dec = 1e17
    t_jb = 5.0
    t_nr = 100.0
    k = 0

    r = radius_non_spreading(t_dec, t_dec, r_dec, t_jb, t_nr, k)
    assert np.isclose(r, r_dec, rtol=0.0, atol=0.0)


def test_solve_Gamma_for_nsj_returns_finite():
    val = solve_Gamma_for_nsj(
        x=2.0,
        time_off=1.0,
        Gamma0=10.0,
        delta_theta=0.2,
        t_dec=2.0,
        t_nr=100.0,
        k=0,
    )
    assert np.isfinite(val)


