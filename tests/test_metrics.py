import numpy as np
import pytest

from vsd.calibration import LogisticCalibrator
from vsd.metrics import act_dcf, bootstrap_eer_ci, cllr, compute_eer, min_dcf


def test_eer_perfect_separation():
    s = np.array([3, 4, 5, -3, -4, -5.0])
    y = np.array([1, 1, 1, 0, 0, 0])
    assert compute_eer(s, y)[0] == 0.0


def test_eer_random_is_about_half():
    rng = np.random.default_rng(0)
    s = rng.standard_normal(20000)
    y = rng.integers(0, 2, 20000)
    assert abs(compute_eer(s, y)[0] - 0.5) < 0.02


def test_eer_known_gaussian():
    # Two unit-variance Gaussians 2 apart -> EER = Phi(-1) ~= 0.1587
    rng = np.random.default_rng(1)
    s = np.concatenate([rng.normal(1, 1, 50000), rng.normal(-1, 1, 50000)])
    y = np.concatenate([np.ones(50000), np.zeros(50000)])
    assert abs(compute_eer(s, y)[0] - 0.1587) < 0.005


def test_min_dcf_bounds_and_act_ge_min():
    rng = np.random.default_rng(2)
    s = np.concatenate([rng.normal(2, 1, 2000), rng.normal(-2, 1, 2000)])
    y = np.concatenate([np.ones(2000), np.zeros(2000)])
    m = min_dcf(s, y)
    assert 0 <= m <= 1
    assert act_dcf(s, y) >= m - 1e-9


def test_cllr_uninformative_is_one_bit():
    s = np.zeros(100)
    y = np.array([1, 0] * 50)
    assert abs(cllr(s, y) - 1.0) < 1e-9


def test_calibration_reduces_cllr_of_scaled_scores():
    rng = np.random.default_rng(3)
    llr = np.concatenate([rng.normal(2, 2, 5000), rng.normal(-2, 2, 5000)])
    y = np.concatenate([np.ones(5000), np.zeros(5000)])
    bad = 8 * llr + 5  # over-confident and shifted
    cal = LogisticCalibrator().fit(bad, y)
    assert cllr(cal.transform(bad), y) < cllr(bad, y)
    assert compute_eer(cal.transform(bad), y)[0] == pytest.approx(compute_eer(bad, y)[0])


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.default_rng(4)
    s = np.concatenate([rng.normal(1, 1, 500), rng.normal(-1, 1, 500)])
    y = np.concatenate([np.ones(500), np.zeros(500)])
    lo, hi = bootstrap_eer_ci(s, y, n_boot=200)
    assert lo <= compute_eer(s, y)[0] <= hi
