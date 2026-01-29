import numpy as np
from simpleglow.spectrum import bpl, synchrotron_spectrum_func


def test_bpl_returns_finite_and_positive():
    nu = np.logspace(8, 12, 50)
    y = bpl(nu, fp=1.0, nup=1e10, beta1=0.5, beta2=1.2, s=2.0)
    assert np.all(np.isfinite(y))
    assert np.all(y > 0)


def test_bpl_near_break_is_fp():
    # For this symmetric smooth-BPL definition, at nu=nup the value is fp * 2^(-1/s)
    fp = 3.0
    s = 2.0
    y = bpl(1.0, fp=fp, nup=1.0, beta1=0.5, beta2=1.5, s=s)
    assert np.isclose(y, fp * (2.0) ** (-1.0 / s), rtol=1e-12, atol=0.0)


def test_bpl_asymptotic_slopes():
    fp = 1.0
    nup = 1e10
    beta1 = 2.5
    beta2 = -1.0
    s = 5.0  # make break fairly sharp

    nu_low = np.array([1e8, 1e9])     # well below nup
    nu_high = np.array([1e11, 1e12])  # well above nup

    y_low = bpl(nu_low, fp=fp, nup=nup, beta1=beta1, beta2=beta2, s=s)
    y_high = bpl(nu_high, fp=fp, nup=nup, beta1=beta1, beta2=beta2, s=s)

    # Below break: y ∝ nu^beta1
    slope_low = np.log(y_low[1] / y_low[0]) / np.log(nu_low[1] / nu_low[0])
    assert np.isclose(slope_low, beta1, atol=5e-2)

    # Above break: y ∝ nu^beta2
    slope_high = np.log(y_high[1] / y_high[0]) / np.log(nu_high[1] / nu_high[0])
    assert np.isclose(slope_high, beta2, atol=5e-2)
