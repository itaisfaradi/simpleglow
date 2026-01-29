import numpy as np
from simpleglow.density import rho_func
from astropy.constants import m_p, m_e

mp = m_p.cgs.value
def test_rho_func_power_law_k0_constant():
	r = np.array([1.0, 2.0, 3.0])
	out = rho_func(n0=5.0, r0=1.0, k=0, radius=r)
	assert np.allclose(out/mp,5.0)

def test_rho_func_power_law_k2_inverse_square():
	r = np.array([1.0, 2.0, 4.0])
	out = rho_func(n0=1.0, r0=1.0, k=2, radius=r)
	# rho \propto r^-2 so ratios should match
	assert np.isclose(out[1] / out[0], (2.0)**(-2.0))
	assert np.isclose(out[2] / out[0], (4.0)**(-2.0))
