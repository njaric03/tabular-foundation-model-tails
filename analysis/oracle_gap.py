# -*- coding: utf-8 -*-
"""How far the models are from the best possible forecast, from stored runs only.

Written on 25.12.2026, after every run it reads and with no prediction before it: all
numbers here are post hoc. On the generator the true quantiles are known, so the lowest
expected pinball any forecast can reach is known as well, and

    gap = expected pinball / expected pinball of the true quantiles - 1

Both terms are under the generator's own law, whose uniform is capped
(`dose_ensemble.generator_law`); without that correction the gaps at xi = 0.9 come out too
small. The test scales are redrawn from the seeds and no model is fitted.

    gap       every model of the dose curve, by arm, on the clean context and with a row,
              beside a constant: the plain quantile of the context, blind to x
    wins      the seeds of 20 in which a model is below that constant
    context   the same models and seeds at 2000 and 10000 context rows, clean
    cap       what clip_200 costs a forecast that knows the true quantiles and is cut at
              the cap of the context, on the segments of `legit_segment.py`, beside the
              change the models show
    shape     what following only a share of the true change in shape costs, with Q(0.9)
              right and the shape right on average

    python -m analysis.oracle_gap [gap|wins|context|cap|shape]
"""
import itertools
import sys

import numpy as np
import pandas as pd

from analysis.dose_ensemble import generator_law
from common import generator, metrics, paths, tables, transforms

LEVELS = {"99": 0.99, "999": 0.999}
CAP_C = 200.0
ARMS = ["raw", "clip", "log"]
DOSE = {"TabPFN-V3 x1": "dose_v3_nest1", "TabPFN-V3 x8": "dose_v3_nest8",
        "TabPFN-v3.5 x1": "dose_tabpfn35_nest1_fp32",
        "TabPFN-v3.5 x8": "dose_tabpfn35_nest8_fp32",
        "TabICLv2 x1": "dose_tabicl_nest1", "TabICLv2 x8": "dose_tabicl_nest8",
        "GBM": "dose_gbm", "XGB": "dose_xgb", "LGBM": "dose_lgbm", "CB": "dose_catboost",
        "GBM-tuned": "dose_gbm_tuned", "XGB-tuned": "dose_xgb_tuned",
        "LGBM-tuned": "dose_lgbm_tuned", "CB-tuned": "dose_catboost_tuned"}
# (2000 rows, 10000 rows); the seeds of the larger run are the first ten of the smaller.
CONTEXT = {"TabPFN-V3 x1": ("dose_v3_nest1", "n10k_nest1"),
           "TabPFN-V3 x8": ("dose_v3_nest8", "n10k_nest8"),
           "TabICLv2 x1": ("tabicl_n2k_nest1", "tabicl_n10k_nest1"),
           "TabICLv2 x8": ("tabicl_n2k_nest8", "tabicl_n10k_nest8")}
SEGMENT = ["legit_segment_log", "legit_segment_nest8", "legit_segment_tabpfn35_nest1_fp32",
           "legit_segment_tabpfn35_nest8_fp32"]
SEGMENT_XI, SEGMENT_SHARE = 0.7, 0.05
# Shares of the true change in shape the models of chapter 4 follow, and two references.
SHAPE_SHARES = [1.0, 0.44, 0.25, 0.19, 0.0]

# The contexts of the dose curve on which the constant is computed.
CONST_XI, SHIFTS, CONST_SEEDS = (0.7, 0.9), (1.0, 20.0, 50.0), range(7000, 27000, 1000)
N_TRAIN, N_TEST = 2000, 900

_oracle: dict = {}


def expected(q, s, xi, level):
    """Expected pinball per row under the generator's capped law."""
    return (metrics.gpd_expected_pinball(q, s, xi, level)
            - level * metrics.gpd_cap_offset(s, xi))


def oracle_loss(seed, n_train, n_test, xi, level):
    """Mean expected pinball of the true quantiles on the test rows of one seed."""
    key = (int(seed), int(n_train), int(n_test), float(xi), level)
    if key not in _oracle:
        rng = np.random.default_rng(key[0])
        generator.gpd(key[1], rng, xi=xi, clip=True)
        s = generator.gpd(key[2], rng, xi=xi, clip=True).s
        _oracle[key] = float(expected(s * metrics.gpd_quantile(level, xi), s, xi, level).mean())
    return _oracle[key]


def gaps(name):
    """One row per cell of a `clip_context_*` file with gap99 and gap999."""
    d = tables.ok_rows(pd.read_csv(paths.result(f"h3_repair/clip_context_{name}.csv")))
    d = d[d.variant.isin(ARMS) & ((d.variant != "clip") | (d.clip_c == CAP_C))]
    d = generator_law(d)
    for t, a in LEVELS.items():
        best = [oracle_loss(*k, a) for k in zip(d.seed, d.n_train, d.n_test, d.xi)]
        d[f"gap{t}"] = d[f"epb{t}"] / best - 1
    return d


def constant_gaps():
    """gap99 and gap999 of the context's own quantile as the forecast for every row, on
    the contexts of the dose curve: one row per (xi, sd shift, seed)."""
    rows = []
    for xi, shift, seed in itertools.product(CONST_XI, SHIFTS, CONST_SEEDS):
        rng = np.random.default_rng(seed)
        y = generator.gpd(N_TRAIN, rng, xi=xi, clip=True).y
        s = generator.gpd(N_TEST, rng, xi=xi, clip=True).s
        if shift > 1:
            y = np.append(y, metrics.y0_for_sd_shift(y, shift))
        gap = {f"gap{t}": expected(np.full(N_TEST, np.quantile(y, a)), s, xi, a).mean()
               / oracle_loss(seed, N_TRAIN, N_TEST, xi, a) - 1 for t, a in LEVELS.items()}
        rows.append(dict(xi=xi, sd_shift_target=shift, seed=seed, variant="raw", **gap))
    return pd.DataFrame(rows)


def wins_table():
    """Seeds in which a model's gap is below the constant's, by level, xi and sd shift."""
    key, rows = ["xi", "sd_shift_target", "seed"], []
    const = constant_gaps().drop(columns="variant")
    for config, name in DOSE.items():
        j = gaps(name).merge(const, on=key, suffixes=("", "_const"))
        for t in LEVELS:
            j[f"below{t}"] = j[f"gap{t}"] < j[f"gap{t}_const"]
        w = j.groupby(["variant", "xi", "sd_shift_target"])[[f"below{t}" for t in LEVELS]].sum()
        rows.append(w.assign(config=config).reset_index())
    return pd.concat(rows, ignore_index=True)


def gap_table():
    """Median gap over the seeds: config by (level, xi, shift, arm)."""
    c = constant_gaps().groupby(["xi", "sd_shift_target", "variant"])[["gap99", "gap999"]].median()
    rows = [c.assign(config="constant").reset_index()]
    for config, name in DOSE.items():
        m = gaps(name).groupby(["xi", "sd_shift_target", "variant"])[["gap99", "gap999"]].median()
        rows.append(m.assign(config=config).reset_index())
    return pd.concat(rows, ignore_index=True)


def context_table():
    """Median gap at 2000 and at 10000 rows over the seeds both files hold, xi 0.7."""
    rows = []
    for config, names in CONTEXT.items():
        a, b = (gaps(n).query("sd_shift_target == 1 and xi == 0.7")
                .set_index(["variant", "seed"])[["gap99", "gap999"]] for n in names)
        j = a.join(b, rsuffix="_10k", how="inner")
        for arm, g in j.groupby(level="variant"):
            for t in LEVELS:
                rows.append(dict(config=config, arm=arm, level=t, seeds=len(g),
                                 gap_2k=g[f"gap{t}"].median(),
                                 gap_10k=g[f"gap{t}_10k"].median(),
                                 lower_at_10k=int((g[f"gap{t}_10k"] < g[f"gap{t}"]).sum())))
    return pd.DataFrame(rows)


def capped_oracle(seed, m, n_train, n_test):
    """Per level and row group, the relative cost of cutting the true quantiles at the
    context's own clip_200, and the share of rows whose true quantile lies above it."""
    xi = SEGMENT_XI
    rng = np.random.default_rng(seed)
    train = generator.gpd(n_train, rng, xi=xi, clip=True)
    test = generator.gpd(n_test, rng, xi=xi, clip=True)
    pick = np.random.default_rng([seed, 1])       # as in legit_segment.py
    g_tr = pick.random(n_train) < SEGMENT_SHARE
    g_te = pick.random(n_test) < SEGMENT_SHARE
    y = train.y * np.where(g_tr, m, 1.0)
    s = test.s * np.where(g_te, m, 1.0)
    cap = np.median(y) + CAP_C * transforms.robust_sd(y)
    r = {}
    for t, a in LEVELS.items():
        q = s * metrics.gpd_quantile(a, xi)
        best, cut = expected(q, s, xi, a), expected(np.minimum(q, cap), s, xi, a)
        for group, rows in (("all", slice(None)), ("seg", g_te)):
            r[f"oracle{t}_{group}"] = cut[rows].mean() / best[rows].mean() - 1
            r[f"above{t}_{group}"] = float((q[rows] > cap).mean())
    return r


def cap_table():
    """Cost of clip_200 on a clean context: the models' and the perfect forecast's."""
    rows, seen = [], {}
    for name in SEGMENT:
        d = tables.ok_rows(pd.read_csv(paths.result(f"h3_repair/{name}.csv")))
        d = d[d.sd_shift_target == 1]
        key = ["model", "n_est", "seg_scale", "seed", "n_train", "n_test"]
        w = d[d.variant.isin(["raw", "clip"])].pivot_table(
            index=key, columns="variant", values=[f"epb{t}_{g}" for t in LEVELS
                                                  for g in ("all", "seg")])
        for k in w.index:
            design = (int(k[3]), float(k[2]), int(k[4]), int(k[5]))
            if design not in seen:
                seen[design] = capped_oracle(*design)
            r = dict(model=f"{k[0]} x{k[1]}", seg_scale=k[2], seed=k[3], **seen[design])
            for t in LEVELS:
                for g in ("all", "seg"):
                    c = f"epb{t}_{g}"
                    r[f"model{t}_{g}"] = w.loc[k, (c, "clip")] / w.loc[k, (c, "raw")] - 1
            rows.append(r)
    return pd.DataFrame(rows).groupby(["model", "seg_scale"]).median().drop(columns="seed")


def shape_table(n=200_000, seed=0):
    """Excess expected pinball when xi(x) is replaced by its mean plus `share` of its
    deviation and Q(0.9) stays right, on all rows and on the thirds of xi."""
    p = generator.gpd(n, np.random.default_rng(seed), xi=generator.XI_OF_X)
    lo, hi = np.quantile(p.xi, [1 / 3, 2 / 3])
    groups = {"all": slice(None), "light": p.xi < lo, "heavy": p.xi > hi}
    rows = []
    for share in SHAPE_SHARES:
        xi = p.xi.mean() + share * (p.xi - p.xi.mean())
        for t, a in LEVELS.items():
            best = p.s * metrics.gpd_quantile(a, p.xi)
            q = (p.s * metrics.gpd_quantile(0.9, p.xi)
                 * metrics.gpd_quantile(a, xi) / metrics.gpd_quantile(0.9, xi))
            e, o = (metrics.gpd_expected_pinball(v, p.s, p.xi, a) for v in (q, best))
            rows.append(dict(share=share, level=t, **{k: e[r].mean() / o[r].mean() - 1
                                                      for k, r in groups.items()}))
    return pd.DataFrame(rows)


def show(d):
    print(d.map(lambda v: f"{100 * v:.1f}").to_string())


def main(parts):
    pd.set_option("display.width", 200)
    if "gap" in parts:
        g = gap_table()
        g = g[g.sd_shift_target.isin(SHIFTS)]
        for t in LEVELS:
            print(f"\n=== gap to the true quantiles at 0.{t}, %, median over seeds ===")
            show(g.pivot_table(index=["config", "variant"], columns=["xi", "sd_shift_target"],
                               values=f"gap{t}", sort=False))
    if "wins" in parts:
        print("\n=== seeds of 20 in which the model is below the constant ===")
        print(wins_table().pivot_table(index=["config", "variant"], sort=False,
                                       columns=["xi", "sd_shift_target"],
                                       values=[f"below{t}" for t in LEVELS]).astype(int).to_string())
    if "context" in parts:
        print("\n=== 2000 against 10000 context rows, clean, xi 0.7, same seeds ===")
        c = context_table()
        c[["gap_2k", "gap_10k"]] = (100 * c[["gap_2k", "gap_10k"]]).round(1)
        print(c.to_string(index=False))
    if "cap" in parts:
        print("\n=== cost of clip_200 on a clean context, %, median over seeds ===")
        show(cap_table()[[f"{w}{t}_{g}" for t in LEVELS for g in ("all", "seg")
                          for w in ("oracle", "model", "above")]])
    if "shape" in parts:
        print("\n=== cost of following a share of the change in shape, % ===")
        s = shape_table().set_index(["share", "level"])
        print((100 * s).round(2).to_string())


if __name__ == "__main__":
    main(sys.argv[1:] or ["gap", "wins", "context", "cap", "shape"])
