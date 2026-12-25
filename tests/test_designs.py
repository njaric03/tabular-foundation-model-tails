# -*- coding: utf-8 -*-
"""The wider designs: densities, expected loss and the shares."""
import numpy as np
import pytest

from common import designs, generator, metrics


@pytest.mark.parametrize("family", designs.FAMILIES)
def test_log_density_is_the_slope_of_the_quantile(family):
    lo, hi = designs.SHAPE_RANGE[family]
    u, e = np.array([0.2, 0.5, 0.9, 0.99]), 1e-6
    for h in (lo, (lo + hi) / 2, hi):
        slope = (designs.core(family, u + e, h) - designs.core(family, u - e, h)) / (2 * e)
        z = designs.core(family, u, h)
        assert np.allclose(np.exp(designs.log_density(family, z, h)) * slope, 1, rtol=1e-4)


def test_fixed_gpd_is_the_generator():
    a = designs.fixed("gpd", 300, np.random.default_rng(3))
    b = generator.gpd(300, np.random.default_rng(3), xi=generator.XI_OF_X, clip=True)
    assert np.array_equal(a.X, b.X)
    assert np.allclose(a.y, b.y, rtol=1e-12)


def test_expected_pinball_matches_the_closed_form():
    s, h = np.array([0.5, 1.0, 3.0]), np.full(3, 0.7)
    c = designs.Data(X=np.zeros((3, 1)), y=s, s=s, h=h, family="gpd")
    loss = designs.ExpectedPinball(c)
    for a in (0.5, 0.99, 0.999):
        q = designs.quantile(c, a) * np.array([0.6, 1.0, 1.7])
        exact = metrics.gpd_expected_pinball(q, s, 0.7, a) - a * metrics.gpd_cap_offset(s, 0.7)
        assert np.allclose(loss(q, a), exact, rtol=2e-3)


def test_true_quantiles_have_full_shares():
    for seed in range(20):
        c = designs.RandomGenerator(seed).draw(900, np.random.default_rng(seed))
        r = designs.shares(*(designs.quantile(c, a) for a in (0.5, 0.9, 0.99)), c)
        assert r["shape_share"] == pytest.approx(1) and r["scale_share"] == pytest.approx(1)
        assert r["shape_true"] > 0.3 and r["scale_true"] > 0.2
