import numpy as np
import pytest

from simpleglow import model


# -------------------------
# Helpers for stubbing cosmology
# -------------------------
class DummyDist:
    def __init__(self, value):
        self.value = float(value)

class DummyCosmo:
    def __init__(self, dl_mpc=1000.0):
        self._dl_mpc = float(dl_mpc)

    def luminosity_distance(self, z):
        # ignore z intentionally; tests want determinism
        return DummyDist(self._dl_mpc)


# -------------------------
# TimeState tests
# -------------------------
def test_timestate_is_frozen():
    ts = model.TimeState(
        t_off=1.0, dl=1.0,
        a=1.0, Gamma=2.0, beta=0.5, R=1.0,
        rho=1.0, B=1.0, N=1.0,
        gamma_min=1.0, gamma_c=1.0,
        nu_m=1.0, nu_c=1.0, nu_a=1.0, nu_ac=1.0,
        spectrum_type=1.0,
        f_nu_max=1.0,
        past_factor=1.0,
    )
    with pytest.raises(Exception):
        ts.R = 2.0  # frozen dataclass should reject mutation


# -------------------------
# compute_time_state tests: NR branch
# -------------------------
def test_compute_time_state_nr_branch_basic(monkeypatch):
    """
    NR branch triggers when beta0, m, f_factor are provided.
    We stub the physics so the output is predictable.
    """
    # constants used inside compute_time_state for dl conversion
    # (dl = dl_mpc * 3.086 * 1e24)
    cosmo = DummyCosmo(dl_mpc=10.0)

    # Stub: radius and beta evolution
    monkeypatch.setattr(model, "radius_powerlaw", lambda t_obs, R0, t0, m: 2.0e15)
    monkeypatch.setattr(model, "beta_powerlaw", lambda t_obs, R0, t0, m: 0.2)

    # Stub: rho, B, N, gamma_min, gamma_c, nu conversions
    monkeypatch.setattr(model, "rho_func", lambda n0, r0, k, radius: 1.23e-24)
    monkeypatch.setattr(model, "bfield_func", lambda epsilon_B, rho, beta=None, Gamma=None: 0.5)
    monkeypatch.setattr(model, "number_electron_func", lambda **kwargs: 4.0e50)

    monkeypatch.setattr(model, "gamma_min_func", lambda epsilon_e, p, beta=None, Gamma=None: 10.0)
    monkeypatch.setattr(model, "freq_gamma_e_func", lambda Gamma, gamma_e, B: 1.0e9)  # base (on-axis) Hz
    monkeypatch.setattr(model, "gamma_c_func", lambda Gamma, bfield, time: 100.0)
    monkeypatch.setattr(model, "nu_c_func", lambda **kwargs: 1.0e12)

    # SSA candidates: choose regime 1 by making nu_a1 <= nu_m <= nu_c
    def fake_nu_a_calc(*args, **kwargs):
        nu_a1 = 1e8
        nu_a2 = 1e11
        nu_a3 = 1e13
        nu_a4 = 1e7
        nu_a5 = 1e6
        nu_ac1 = 1e8 + 1
        nu_ac2 = 1
        nu_ac3 = 1
        nu_ac4 = 1
        nu_ac5 = 1
        return nu_a1, nu_a2, nu_a3, nu_a4, nu_a5, nu_ac1, nu_ac2, nu_ac3, nu_ac4, nu_ac5

    monkeypatch.setattr(model, "nu_a_calculation", fake_nu_a_calc)

    # Run
    st = model.compute_time_state(
        100.0,
        z=0.1, n0=1.0, r0=1.0e15, k=0.0, p=2.5, epsilon_e=0.1, epsilon_B=0.01,
        beta0=0.3, m=1.0, f_factor=0.2,
        cosmo=cosmo,
    )

    assert isinstance(st, model.TimeState)
    assert st.t_off == 100.0

    # NR branch should set a=1 and past_factor=1
    assert st.a == 1.0
    assert st.past_factor == 1.0

    # Check deterministic stubs propagated
    assert st.R == 2.0e15
    assert st.beta == 0.2
    assert st.rho == 1.23e-24
    assert st.B == 0.5
    assert st.N == 4.0e50
    assert st.gamma_min == 10.0
    assert st.gamma_c == 100.0

    # nu_m, nu_c are multiplied by (1+z) in your code after calling helpers
    # - nu_m uses freq_gamma_e_func(...)*(1+z)
    assert st.nu_m == pytest.approx(1.0e9 * (1.0 + 0.1))
    # - nu_c uses nu_c_func(...)*(1+z)
    assert st.nu_c == pytest.approx(1.0e12 * (1.0 + 0.1))

    # SSA regime selection
    assert st.spectrum_type == 1
    assert st.nu_a == 1e8
    assert st.nu_ac == 1e8 + 1

    # dl conversion check: 10 Mpc -> 10*3.086e24 cm
    assert st.dl == pytest.approx(10.0 * 3.086 * 1e24)


def test_compute_time_state_nr_missing_params_raises():
    with pytest.raises(ValueError):
        model.compute_time_state(
            10.0,
            z=0.1, n0=1.0, r0=1.0e15, k=0.0, p=2.5, epsilon_e=0.1, epsilon_B=0.01,
            beta0=0.3, m=1.0,  # missing f_factor => should not match NR branch
        )


# -------------------------
# compute_time_state tests: jet branch
# -------------------------
def test_compute_time_state_jet_branch_root_failure(monkeypatch):
    """
    Jet branch uses root_scalar; if it doesn't converge, RuntimeError is raised.
    """
    class FakeRes:
        converged = False
        root = 2.0

    monkeypatch.setattr(model, "root_scalar", lambda *a, **k: FakeRes())

    with pytest.raises(RuntimeError):
        model.compute_time_state(
            10.0,
            z=0.1, n0=1.0, r0=1.0e15, k=0.0, p=2.5, epsilon_e=0.1, epsilon_B=0.01,
            Gamma0=10.0, Ek_iso=1e52, theta0=0.1, theta_obs=0.2,
            cosmo=DummyCosmo(dl_mpc=10.0),
        )


def test_compute_time_state_jet_branch_basic(monkeypatch):
    """
    Jet branch triggers when Gamma0, Ek_iso, theta0, theta_obs are provided.
    We stub everything except basic control flow and ensure fields are set.
    """
    # root solver returns a deterministic Gamma
    class FakeRes:
        converged = True
        root = 5.0

    monkeypatch.setattr(model, "root_scalar", lambda *a, **k: FakeRes())

    # Radius evolution in jet branch (depends on time_on)
    monkeypatch.setattr(model, "radius_non_spreading", lambda **kwargs: 9.0e15)

    # Stub microphysics pieces
    monkeypatch.setattr(model, "rho_func", lambda n0, r0, k, radius: 9.9e-25)
    monkeypatch.setattr(model, "bfield_func", lambda epsilon_B, rho, beta=None, Gamma=None: 0.9)
    monkeypatch.setattr(model, "number_electron_func", lambda **kwargs: 7.0e49)
    monkeypatch.setattr(model, "past_factor_func", lambda **kwargs: 0.25)
    monkeypatch.setattr(model, "gamma_min_func", lambda epsilon_e, p, beta=None, Gamma=None: 20.0)
    monkeypatch.setattr(model, "freq_gamma_e_func", lambda Gamma, gamma_e, B: 2.0e9)
    monkeypatch.setattr(model, "gamma_c_func", lambda Gamma, bfield, time: 200.0)
    monkeypatch.setattr(model, "nu_c_func", lambda **kwargs: 3.0e12)

    # SSA: force regime 2 (nu_m <= nu_a2 <= nu_c)
    def fake_nu_a_calc(*args, **kwargs):
        # return (nu_a1..nu_a5, nu_ac1..nu_ac5)
        nu_a1 = 1e7
        nu_a2 = 5e9
        nu_a3 = 1e13
        nu_a4 = 1e7
        nu_a5 = 1e6
        nu_ac1 = 11
        nu_ac2 = 22
        nu_ac3 = 33
        nu_ac4 = 44
        nu_ac5 = 55
        return nu_a1, nu_a2, nu_a3, nu_a4, nu_a5, nu_ac1, nu_ac2, nu_ac3, nu_ac4, nu_ac5

    monkeypatch.setattr(model, "nu_a_calculation", fake_nu_a_calc)

    st = model.compute_time_state(
        123.0,
        z=0.2, n0=1.0, r0=1.0e15, k=0.0, p=2.5, epsilon_e=0.1, epsilon_B=0.01,
        Gamma0=10.0, Ek_iso=1e52, theta0=0.1, theta_obs=0.25,
        cosmo=DummyCosmo(dl_mpc=20.0),
    )

    assert st.t_off == 123.0
    assert st.Gamma == pytest.approx(5.0)
    assert st.R == pytest.approx(9.0e15)
    assert st.rho == pytest.approx(9.9e-25)
    assert st.B == pytest.approx(0.9)
    assert st.N == pytest.approx(7.0e49)
    assert st.past_factor == pytest.approx(0.25)

    # nu_m and nu_c are multiplied by (1+z)
    assert st.nu_m == pytest.approx(2.0e9 * (1.0 + 0.2))
    assert st.nu_c == pytest.approx(3.0e12 * (1.0 + 0.2))

    # Regime 2 selected
    assert st.spectrum_type == 1


# -------------------------
# flux_from_state tests
# -------------------------
def test_flux_from_state_frequency_transform_and_plumbing(monkeypatch):
    """
    Ensure nu_on = nu_obs / (1+z) / a and that values are passed correctly
    to synchrotron_spectrum_func. Also ensure it returns both outputs.
    """
    recorded = {}

    def fake_synchrotron_spectrum_func(**kwargs):
        recorded.update(kwargs)
        # return two arrays matching frequency shape
        freq = np.asarray(kwargs["frequency"], float)
        return 1.0 * np.ones_like(freq), 2.0 * np.ones_like(freq)

    monkeypatch.setattr(model, "synchrotron_spectrum_func", fake_synchrotron_spectrum_func)

    st = model.TimeState(
        t_off=1.0, dl=1.0,
        a=2.0, Gamma=2.0, beta=0.5, R=1.0,
        rho=1.0, B=1.0, N=1.0,
        gamma_min=1.0, gamma_c=1.0,
        nu_m=10.0, nu_c=20.0, nu_a=30.0, nu_ac=40.0,
        spectrum_type=3.0,
        f_nu_max=99.0,
        past_factor=1.0,
    )

    nu_obs = np.array([100.0, 200.0])
    flux, flux_smooth = model.flux_from_state(nu_obs, st, p=2.2, z=0.5)

    # output shapes
    assert flux.shape == (2,)
    assert flux_smooth.shape == (2,)
    assert np.all(flux == 1.0)
    assert np.all(flux_smooth == 2.0)

    # verify frequency transform
    expected_nu_on = nu_obs / (1.0 + 0.5) / st.a
    assert np.allclose(recorded["frequency"], expected_nu_on)

    # verify required args forwarded from state
    assert recorded["f_nu_max"] == st.f_nu_max
    assert recorded["nu_m"] == st.nu_m
    assert recorded["nu_c"] == st.nu_c
    assert recorded["nu_a"] == st.nu_a
    assert recorded["nu_ac"] == st.nu_ac
    assert recorded["p"] == 2.2
    assert recorded["spectrum_type"] == st.spectrum_type
