import numpy as np
from simpleglow.geometry import past_factor_func


def test_past_factor_branch1_thetaobs_between_theta0_and_2theta0():
    a = 2.0
    theta0 = 0.2
    theta_obs = 0.3  # between theta0 and 2*theta0 (=0.4)
    Gamma = 10.0
    out = past_factor_func(a, theta0, theta_obs, Gamma)
    assert np.isclose(out, 0.5 * a**2)


def test_past_factor_branch2_offaxis_and_theta0_gt_1_over_Gamma():
    a = 2.0
    theta0 = 0.2
    theta_obs = 0.5  # delta_theta=0.3 >= theta0
    Gamma = 10.0     # 1/Gamma=0.1, so theta0 > 1/Gamma
    out = past_factor_func(a, theta0, theta_obs, Gamma)
    expected = 0.5 * ((Gamma * theta0) ** 2) * (a**3)
    assert np.isclose(out, expected)


def test_past_factor_branch3_theta0_le_1_over_Gamma():
    a = 2.0
    theta0 = 0.05
    theta_obs = 0.2  # ensure not in branch1
    Gamma = 10.0     # 1/Gamma=0.1, so theta0 <= 1/Gamma
    out = past_factor_func(a, theta0, theta_obs, Gamma)
    assert np.isclose(out, 0.5 * a**3)
