import numpy as np

from simpleglow.microphysics import (
    number_electron_func,
    beta_dn,
    chi_e,
)

def test_number_electron_positive():
    rho = 1e-24
    r = 1e17
    k = 0
    chi_e_0 = 1.0
    epsilon_e = 0.1
    epsilon_B = 0.1
    p = 2.5
    f_factor = 0.5
    beta = 0.9999
    Ne = number_electron_func(rho=rho, radius=r, beta = beta, epsilon_e=epsilon_e, p=p, k=k, chi_e_0=chi_e_0)
    assert Ne > 0
    beta = 0.1
    Ne = number_electron_func(rho=rho, radius=r, beta = beta, epsilon_e=epsilon_e, p=p, f_factor = f_factor, epsilon_B = epsilon_B)
    assert Ne > 0

def test_beta_dn_positive():
    beta = beta_dn(p=2.5, chi_e_0=1.0, epsilon_e=0.1)
    assert beta > 0

def test_chi_e_capped_at_chi_e0():
    out = chi_e(chi_e_0=1.0, beta=10.0, beta_dn=1.0)
    assert out == 1.0
