# -*- coding: utf-8 -*-
"""Designs wider than `generator.gpd`: five tail families and randomly drawn generators.

Every design is y = s(x) Z with Z from a family whose shape parameter h depends on x. The
families cover three classes of tail: power laws (gpd, burr, studentt), the lognormal and
the Weibull, whose tails are lighter than any power law. A larger h is a heavier tail in
all of them, and the ranges are set so that log(Q(0.99) / Q(0.9)) moves by a similar amount.

    c = designs.fixed("weibull", 2000, rng)     # the features and s(x) of generator.gpd
    g = designs.RandomGenerator(7000)           # features, s(x), h(x) and family drawn
    c = g.draw(2000, rng)
    c.X, c.y, c.s, c.h, c.family
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.stats import norm
from scipy.stats import t as student_t

from common import generator

# The range of the shape parameter: the tail index for the first three, sigma for the
# lognormal and 1 / k for the Weibull.
SHAPE_RANGE = {"gpd": (generator.XI_LO, generator.XI_HI),
               "burr": (generator.XI_LO, generator.XI_HI),
               "studentt": (generator.XI_LO, generator.XI_HI),
               "lognormal": (0.5, 1.75),
               "weibull": (0.5, 2.36)}
FAMILIES = tuple(SHAPE_RANGE)
# The largest uniform draw, as in generator.gpd(clip=True).
U_CAP = 1e-9


class Data(NamedTuple):
    X: np.ndarray
    y: np.ndarray
    s: np.ndarray
    h: np.ndarray
    family: str


def core(family, u, h):
    """The quantile of Z at level u for shape h."""
    if family == "lognormal":
        return np.exp(h * norm.ppf(u))
    if family == "weibull":
        return (-np.log1p(-np.asarray(u, float))) ** h
    return generator.family_quantile(family, u, h, 1.0)


def log_density(family, z, h):
    """log f(z) for z > 0, for the reference that is told the family."""
    if family == "gpd":
        return -(1 / h + 1) * np.log1p(h * z)
    if family == "burr":
        # 1 - F = (1 + z^c)^(-1 / (h c))
        c = generator.BURR_C
        k = 1 / (h * c)
        return np.log(c * k) + (c - 1) * np.log(z) - (k + 1) * np.log1p(z ** c)
    if family == "studentt":
        return np.log(2) + student_t.logpdf(z, df=1 / h)
    if family == "lognormal":
        return norm.logpdf(np.log(z) / h) - np.log(h * z)
    if family == "weibull":
        k = 1 / h
        return np.log(k) + (k - 1) * np.log(z) - z ** k
    raise ValueError(family)


def quantile(c: Data, a):
    """The true conditional quantile at level a, row by row."""
    return c.s * core(c.family, a, c.h)


def _response(family, X, s, share, rng):
    lo, hi = SHAPE_RANGE[family]
    h = lo + (hi - lo) * share
    u = np.clip(rng.random(len(X)), U_CAP, 1 - U_CAP)
    return Data(X=X, y=s * core(family, u, h), s=s, h=h, family=family)


def fixed(family, n, rng) -> Data:
    """The features and the scale of `generator.gpd`, h rising with x4 as xi(x) does."""
    c = generator.covariates(n, rng, xi=generator.XI_OF_X)
    return _response(family, c.X, c.s, norm.cdf(c.X[:, 4]), rng)


class RandomGenerator:
    """One generator drawn from the seed: family, features, scale and shape functions.

    3 to 12 features come from correlated standard normals z, each kept, turned uniform or
    lognormal, or cut into a binary one. The log scale and the shape are each a random sum
    of one to three terms in z: linear, sine, absolute value or a product of two. Both sums
    are standardised on a fixed sample. The log scale gets a standard deviation between 0.3
    and 1, and the shape goes through the normal distribution function, so h covers the
    range of its family.
    """

    def __init__(self, seed):
        rng = np.random.default_rng([seed, 2512])
        self.family = str(rng.choice(FAMILIES))
        self.d = int(rng.integers(3, 13))
        self.mix = np.eye(self.d) + 0.3 * rng.normal(size=(self.d, self.d))
        self.mix /= np.linalg.norm(self.mix, axis=1, keepdims=True)
        self.kinds = rng.choice(["normal", "uniform", "lognormal", "binary"], size=self.d,
                                p=[0.4, 0.2, 0.2, 0.2])
        self.kinds[0] = "normal"            # at least one feature that is not binary
        self.scale_sd = float(rng.uniform(0.3, 1.0))
        self.scale_terms, self.shape_terms = self._terms(rng), self._terms(rng)
        z = self._visible(np.random.default_rng([seed, 2513]).normal(size=(20_000, self.d)))
        self.moments = [(v.mean(), v.std()) for v in
                        (self._sum(self.scale_terms, z), self._sum(self.shape_terms, z))]

    def _terms(self, rng):
        usable = [j for j in range(self.d) if self.kinds[j] != "binary"]
        out = []
        for i in range(int(rng.integers(1, 4))):
            # The first term is on a feature that is not binary, so the sum has terciles.
            j = int(rng.choice(usable if i == 0 else self.d))
            kind = str(rng.choice(["linear", "sine", "abs", "product"]))
            k = int(rng.integers(self.d))
            out.append((kind, j, k, float(rng.choice([-1, 1]) * rng.uniform(0.5, 1))))
        return out

    def _visible(self, e):
        """The normals behind the features, with a binary feature reduced to its two values."""
        z = e @ self.mix.T
        return np.where(self.kinds == "binary", np.where(z > 0, 1.0, -1.0), z)

    @staticmethod
    def _sum(terms, z):
        f = {"linear": lambda a, b: a, "sine": lambda a, b: np.sin(2 * a),
             "abs": lambda a, b: np.abs(a), "product": lambda a, b: a * (1 + b) / 2}
        return sum(w * f[kind](z[:, j], z[:, k]) for kind, j, k, w in terms)

    def draw(self, n, rng) -> Data:
        z = self._visible(rng.normal(size=(n, self.d)))
        (ms, ss), (mh, sh) = self.moments
        scale = np.clip((self._sum(self.scale_terms, z) - ms) / ss, -3, 3)
        shape = (self._sum(self.shape_terms, z) - mh) / sh
        X = np.where(self.kinds == "uniform", norm.cdf(z),
                     np.where(self.kinds == "lognormal", np.exp(z), z))
        return _response(self.family, X, np.exp(self.scale_sd * scale), norm.cdf(shape), rng)


class ExpectedPinball:
    """E rho_a(Y - q) per row under the law of a design, by numerical integration.

    Integrates (Q(u) - q)+ over t = -log(1 - u) up to the cap of the uniform and adds the
    mass on the cap, so it needs only the quantile function and holds for every family.
    """

    def __init__(self, c: Data, nodes=3000):
        top = -np.log(U_CAP)
        t = (np.arange(nodes) + 0.5) * top / nodes
        self.w = np.append(np.exp(-t) * top / nodes, U_CAP)
        u = np.append(-np.expm1(-t), 1 - U_CAP)
        self.w /= self.w.sum()
        self.Q = c.s[:, None] * core(c.family, u[None, :], c.h[:, None])
        self.mean = self.Q @ self.w

    def __call__(self, q, a):
        q = np.asarray(q, float)
        plus = np.maximum(self.Q - q[:, None], 0.0) @ self.w
        return plus - (1 - a) * (self.mean - q)


def shares(q50, q90, q99, c: Data) -> dict:
    """Shape and scale shares that assume no family.

    Shape: the change of the median log(Q(0.99) / Q(0.9)) from the bottom tercile of h to
    the top one, over the same change of the true quantiles. Scale: the same for
    log Q(0.5) across the terciles of s.
    """
    def change(v, by):
        lo, hi = np.quantile(by, [1 / 3, 2 / 3])
        return np.nanmedian(v[by >= hi]) - np.nanmedian(v[by <= lo])

    def log(v):
        return np.log(np.where(v > 0, v, np.nan))

    true = {a: quantile(c, a) for a in (0.5, 0.9, 0.99)}
    shape_true = change(np.log(true[0.99] / true[0.9]), c.h)
    scale_true = change(np.log(true[0.5]), c.s)
    return dict(shape_share=change(log(q99) - log(q90), c.h) / shape_true,
                scale_share=change(log(q50), c.s) / scale_true,
                shape_true=shape_true, scale_true=scale_true,
                n_nonpositive=int((np.minimum(q50, q90) <= 0).sum()))
