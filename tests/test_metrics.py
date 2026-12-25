# -*- coding: utf-8 -*-
"""Property tests of `common/metrics.py`.

Three numerical bugs are on record in these estimators, all found by reading: a Hill
threshold that biased xi low by about xi/k, a division by zero at xi = 0 hidden by a
blanket warning filter, and `int(0.999 * 100) == 99` overwriting the 0.99 column.
"""
import warnings

import numpy as np
import pytest
from scipy.stats import genpareto, norm

from common import metrics

# ------------------------------------------------------------ GPD quantiles

@pytest.mark.parametrize("xi", [-0.4, 0.0, 0.15, 0.5, 0.9, 1.5])
def test_gpd_quantile_matches_scipy(xi):
    a = np.array([0.01, 0.5, 0.9, 0.99, 0.999])
    got = metrics.gpd_quantile(a, np.full_like(a, xi))
    want = genpareto.ppf(a, c=xi)
    assert np.allclose(got, want, rtol=1e-9, atol=1e-9)


def test_gpd_quantile_is_the_gumbel_limit_at_zero():
    a = np.array([0.1, 0.5, 0.99])
    assert np.allclose(metrics.gpd_quantile(a, np.zeros_like(a)), -np.log(1 - a))


def test_gpd_quantile_raises_no_numeric_warning_at_zero():
    """The exact bug the blanket warning filter used to hide."""
    with np.errstate(all="raise"), warnings.catch_warnings():
        warnings.simplefilter("error")
        metrics.gpd_quantile(np.array([0.5, 0.99]), np.array([0.0, 0.0]))


# ------------------------------------------------------------- the inversions

@pytest.mark.parametrize("xi", [-0.2, 0.0, 0.3, 0.7, 1.2, 3.0])
def test_xi_from_ratio_round_trips(xi):
    r = float(metrics.gpd_quantile(0.99, xi) / metrics.gpd_quantile(0.9, xi))
    assert metrics.xi_from_ratio(r) == pytest.approx(xi, abs=1e-6)


@pytest.mark.parametrize("xi", [-0.2, 0.0, 0.3, 0.7, 1.2, 3.0])
def test_xi_from_residual_ratio_round_trips(xi):
    q = metrics.gpd_quantile(np.array([0.99, 0.9, 0.5]), np.full(3, xi))
    r = float((q[0] - q[2]) / (q[1] - q[2]))
    assert metrics.xi_from_residual_ratio(r) == pytest.approx(xi, abs=1e-6)


def test_residual_ratio_is_location_invariant_and_the_raw_one_is_not():
    """The reason the location-invariant estimator replaced the raw ratio."""
    xi, loc = 0.7, 5.0
    q = metrics.gpd_quantile(np.array([0.99, 0.9, 0.5]), np.full(3, xi)) + loc
    raw = metrics.xi_from_ratio(float(q[0] / q[1]))
    res = metrics.xi_from_residual_ratio(float((q[0] - q[2]) / (q[1] - q[2])))
    assert res == pytest.approx(xi, abs=1e-6)
    assert raw < xi - 0.2          # biased low, which is the documented failure


def test_xi_from_ratio_returns_nan_outside_the_bracket():
    assert np.isnan(metrics.xi_from_ratio(1e9))


# ------------------------------------------------------------------ Hill

def test_hill_recovers_a_known_pareto_index():
    rng = np.random.default_rng(0)
    xi = 0.5
    y = (1 - rng.random(200_000)) ** (-xi)      # Pareto with tail index xi
    assert metrics.hill(y, k_share=0.02) == pytest.approx(xi, abs=0.02)


def test_hill_threshold_is_the_k_plus_first_order_statistic():
    """The biased form uses y[-k] and drops about xi/k on average.

    One draw of that gap is a single order-statistic spacing and therefore
    noisy, so the size is checked over 400 samples and the direction on each.
    """
    rng = np.random.default_rng(1)
    xi, k = 0.9, 30
    gaps = []
    for _ in range(400):
        y = np.sort((1 - rng.random(300)) ** (-xi))
        correct = float(np.mean(np.log(y[-k:]) - np.log(y[-k - 1])))
        biased = float(np.mean(np.log(y[-k:]) - np.log(y[-k])))
        assert metrics.hill(y, k_share=0.0, k_min=k) == pytest.approx(correct)
        assert correct > biased
        gaps.append(correct - biased)
    assert float(np.mean(gaps)) == pytest.approx(xi / k, rel=0.25)


def test_hill_is_nan_when_the_sample_is_shorter_than_k():
    assert np.isnan(metrics.hill(np.array([1.0, 2.0, 3.0])))


# --------------------------------------------------------- truncated mean

@pytest.mark.parametrize("xi", [0.2, 0.5, 0.9])
def test_truncated_mean_matches_numeric_integration(xi):
    t = 8.0
    grid = np.linspace(0, t, 400_001)
    pdf = genpareto.pdf(grid, c=xi)
    # numpy 2 renamed trapz to trapezoid; the venvs run different majors.
    trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    want = trapz(grid * pdf, grid) / trapz(pdf, grid)
    assert float(metrics.truncated_mean_std(t, xi)) == pytest.approx(want, rel=1e-3)


# --------------------------------------------------------------- sd shift

def test_sd_shift_is_one_without_an_outlier_and_large_with_one():
    x = np.arange(100.0)
    assert metrics.sd_shift(x) == pytest.approx(np.std(x) / np.std(x[:-1]), rel=1e-12)
    assert metrics.sd_shift(np.append(x, 1e6)) > 50


# --------------------------------------------------------- scoring rules

def test_pinball_matches_the_definition():
    q = np.array([[1.0, 2.0, 3.0]])
    y = np.array([2.5])
    got = metrics.pinball_all(q, y, [0.5, 0.9, 0.99])
    # y is below the 0.99 quantile, so that term is (alpha - 1) * (y - q) > 0.
    want = np.array([[0.5 * 1.5, 0.9 * 0.5, (0.99 - 1) * (2.5 - 3.0)]])
    assert np.allclose(got, want)


def test_pinball_at_selects_by_level_not_by_a_rounded_key():
    """int(0.999 * 100) == 99 is how a 0.99 column was overwritten once."""
    q = np.tile(np.array([[1.0, 2.0, 3.0, 4.0]]), (5, 1))
    y = np.full(5, 2.5)
    levels = [0.5, 0.9, 0.99, 0.999]
    a = metrics.pinball_at(q, y, 0.99, levels)
    b = metrics.pinball_at(q, y, 0.999, levels)
    assert a != b


def test_twcrps_ignores_everything_below_the_threshold():
    q = np.array([[1.0, 2.0, 3.0]])
    y = np.array([2.0])
    assert metrics.twcrps(q, y, threshold=10.0) == pytest.approx(0.0)
    assert metrics.twcrps(q, y, threshold=0.0) == pytest.approx(metrics.crps(q, y))


@pytest.mark.parametrize("xi", [0.3, 0.7, 0.9])
def test_gpd_cap_offset_is_the_tail_beyond_the_cap(xi):
    # E(Y - u)+ above the (1 - p)-quantile, against the closed form E(Y - q)+ at q = u.
    p = 1e-6
    u = genpareto.ppf(1 - p, xi)
    plus = metrics.gpd_expected_pinball(u, 1.0, xi, 1.0)
    assert metrics.gpd_cap_offset(1.0, xi, p) == pytest.approx(plus, rel=1e-6)


def test_level_weights_cover_the_unit_interval():
    w = metrics.level_weights([0.5, 0.9, 0.99, 0.999])
    assert w.sum() == pytest.approx(1.0)
    assert np.allclose(w, [0.7, 0.245, 0.0495, 0.0055])


def test_crps_weighted_equals_the_plain_mean_on_equal_cells():
    rng = np.random.default_rng(0)
    levels = (np.arange(50) + 0.5) / 50
    q = np.sort(rng.normal(size=(30, 50)), axis=1)
    y = rng.normal(size=30)
    assert metrics.crps_weighted(q, y, levels) == pytest.approx(metrics.crps(q, y, levels))


@pytest.mark.parametrize("xi", [0.3, 0.7])
def test_crps_weighted_recovers_the_gpd_crps(xi):
    # For a correct forecast the expected CRPS is E|Y - Y'| / 2 = 1 / ((1 - xi)(2 - xi)).
    # An uneven grid, weighted, lands on it; the plain mean on three levels does not.
    levels = np.unique(np.r_[(np.arange(99) + 0.5) / 100, 0.995, 0.999, 0.9995])
    y = genpareto.rvs(xi, size=400_000, random_state=np.random.default_rng(1))
    q = np.broadcast_to(genpareto.ppf(levels, xi), (len(y), len(levels)))
    want = 1.0 / ((1.0 - xi) * (2.0 - xi))
    assert metrics.crps_weighted(q, y, levels) == pytest.approx(want, rel=0.02)
    three = [0.5, 0.9, 0.99]
    q3 = np.broadcast_to(genpareto.ppf(three, xi), (len(y), 3))
    assert abs(metrics.crps(q3, y, three) / want - 1) > 0.05


def test_mean_from_quantiles_recovers_the_mean_of_a_uniform():
    levels = list(np.linspace(0.01, 0.99, 99))
    q = np.array([levels])                      # quantile function of U(0, 1)
    assert float(metrics.mean_from_quantiles(q, levels)[0]) == pytest.approx(0.5, abs=0.01)


# -------------------------------------------------------------- guards

@pytest.mark.parametrize("xi", [0.3, 0.7])
def test_implied_xi_recovers_the_index_from_exact_quantiles(xi):
    q = metrics.gpd_quantile(np.array([0.5, 0.9, 0.99]), np.full(3, xi))
    rows = np.tile(q, (20, 1)) * np.linspace(1, 3, 20)[:, None]
    assert metrics.implied_xi(rows[:, 2], rows[:, 1]) == pytest.approx(xi, abs=1e-6)
    assert metrics.implied_xi(rows[:, 2], rows[:, 1], rows[:, 0]) == pytest.approx(xi, abs=1e-6)


def test_implied_xi_is_nan_when_no_row_has_a_denominator():
    z = np.zeros(5)
    assert np.isnan(metrics.implied_xi(z, z))
    assert np.isnan(metrics.implied_xi(z, z, z))


def test_rel_change_by_level_skips_zero_references():
    ref = np.array([[0.0, 1.0], [1.0, -2.0], [2.0, 4.0]])
    new = np.array([[5.0, 2.0], [2.0, -1.0], [4.0, 8.0]])
    assert metrics.rel_change_by_level(ref, new) == pytest.approx([1.0, 1.0])
    assert metrics.rel_change_by_level(ref, new, positive=True)[1] == pytest.approx(1.0)


# ------------------------------------------------------ calibration and truth

@pytest.mark.parametrize("q", [-1.0, 0.0, 3.0, 40.0, 300.0])
@pytest.mark.parametrize("tau", [0.5, 0.99, 0.999])
def test_gpd_expected_pinball_matches_quadrature(q, tau):
    from scipy.integrate import quad
    xi, sigma = 0.7, 2.0
    dist = genpareto(xi, scale=sigma)

    def rho(y):
        d = y - q
        return max(tau * d, (tau - 1) * d) * dist.pdf(y)
    want = sum(quad(rho, a, b, limit=400)[0]
               for a, b in [(0, max(q, 0) + 1e-12), (max(q, 0) + 1e-12, np.inf)])
    got = float(metrics.gpd_expected_pinball(q, sigma, xi, tau))
    assert got == pytest.approx(want, rel=1e-5)


def test_calibration_factors_minimise_the_pinball():
    rng = np.random.default_rng(0)
    q = rng.uniform(1, 10, 500)
    y = q * rng.lognormal(0.3, 0.5, 500)
    tau = 0.9
    c_mul = metrics.factor_for_pinball(y, q, tau)
    c_add = metrics.shift_for_pinball(y, q, tau)
    for c in (0.98, 1.02):
        assert metrics.pinball(y, c_mul * q, tau) <= metrics.pinball(y, c * c_mul * q, tau)
    for d in (-0.05, 0.05):
        assert metrics.pinball(y, q + c_add, tau) <= metrics.pinball(y, q + c_add + d, tau)


@pytest.mark.parametrize("q", [-1.0, 0.5, 5.0, 60.0])
def test_lognormal_expected_pinball_matches_the_integral(q):
    u = (np.arange(1_000_000) + 0.5) / 1e6
    y = 2.0 * np.exp(1.5 * norm.ppf(u))
    for a in (0.5, 0.99):
        got = float(metrics.lognormal_expected_pinball(q, 2.0, 1.5, a))
        assert got == pytest.approx(metrics.pinball(y, np.full_like(y, q), a), rel=1e-3)
