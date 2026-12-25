# -*- coding: utf-8 -*-
"""Does the log still pay where it is not the natural scale of the target?

Every synthetic measurement of the log so far used y = s(x) Z, and there the log turns the
features' effect into a plain shift of log Z. Part of the log's advantage could belong to
that design and not to the heavy tail. The designs here keep the features and the uniforms
of `generator.gpd` and change how y is built from them:

    scale      s(x) Z, Z ~ GPD(xi): the design of every earlier run, the control
    shift5     1 + 5 Phi(l(x)) + Z: the features move the location and the scale is
               constant, so on the log axis both the spread and the tail depend on x
    shift20    1 + 20 Phi(l(x)) + Z, the same with a location that dominates the body
    shift200, shift1000   the same, added later on 25.12.2026 (`run/log_location.sh`): wide
               enough that a constant forecast is far from the truth
    lognormal  s(x) exp(1.5 N): the log is again natural, but the tail is lighter than any
               power law, which no earlier run had
    segment    s(x) Z with a binary feature that multiplies the scale by 20 in 5% of the
               rows, as in `legit_segment.py`: large values that are signal

l(x) is the standardised linear predictor. The arms are raw, clip_200 and log, and the log
with each bound of `transforms.log_bound` on its quantiles, which needs no further fit.
Every context is measured as drawn and with one added row at the centre of x sized to an
sd shift. The loss is the expected pinball under the true conditional law in closed form,
under the generator's capped uniform (`metrics.gpd_cap_offset`), and gap* is its excess
over the loss of the true quantiles.

`xi` is the tail index of the design, 0 for the lognormal. The tuned trees take the
parameters of the generator's setting (0.7 for the lognormal): they were not tuned on the
other designs, except shift200 and shift1000, which have their own.

Predictions S0 to S7 and L1 to L5 of 25.12.2026 in PREREGISTRATION.md, verdicts from
`analysis/log_scale.py` and `analysis/log_location.py`.

    MODELS=GBM SEEDS=2 DESIGNS=shift5 python -u experiments/h3_repair/log_scale.py
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

from common import (
    env,
    generator,
    leverage,
    metrics,
    models,
    paths,
    quiet,
    runner,
    tables,
    transforms,
    tuned,
)

quiet.silence()

DESIGNS = env.names("DESIGNS", "scale,shift5,shift20,lognormal,segment")
MODELS = env.models("TabICLv2")
XI = env.floats("XI", [0.7])
SD_SHIFTS = env.floats("SD_SHIFTS", [1, 20])
SEEDS = env.seeds(env.integer("SEEDS", 20))
N_TRAIN = env.integer("N_TRAIN", 2000)
N_TEST = env.integer("N_TEST", 900)
N_EST = env.integer("N_EST", 1)
OUTPUT = env.text("OUTPUT", "log_scale.csv")
LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["50", "90", "99", "999"]
CAP_C = 200.0
SIGMA = 1.5
LOCATION = generator.LOCATION
# Designs the tuned trees were tuned on; every other design takes the generator's.
TUNED_DESIGNS = ("shift200", "shift1000")
SEGMENT_SCALE, SEGMENT_SHARE = 20.0, 0.05
TUNED_XI = 0.7
ARMS = ["raw", "clip", "log"] + [f"log_{b}" for b in transforms.LOG_BOUNDS]
if set(DESIGNS) - {"scale", "lognormal", "segment", *LOCATION}:
    raise ValueError(f"unknown design in DESIGNS: {DESIGNS}")

COLUMNS = (["design", "xi", "model", "sd_shift_target", "arm", "seed", "n_est", "n_train",
            "n_test", "y_transforms", "sd_shift", "weight", "choice", "bound", "n_bounded999"]
           + [f"epb{t}" for t in TAGS] + [f"gap{t}" for t in TAGS]
           + [f"qratio{t}" for t in TAGS] + [f"seg_gap{t}" for t in TAGS]
           + ["seconds", "reason"])
KEY = ["design", "xi", "model", "sd_shift_target", "arm", "seed", "n_est", "n_train",
       "n_test", "y_transforms"]


def sample(design, n, rng, xi, seg_rng):
    """X, y, the location, the scale and the segment flag; X is drawn before U."""
    c = generator.covariates(n, rng, xi=xi if design != "lognormal" else TUNED_XI)
    U = np.clip(rng.random(n), 1e-9, 1 - 1e-9)
    loc, scale, seg, X = np.zeros(n), c.s, np.zeros(n, bool), c.X
    if design == "lognormal":
        return X, scale * np.exp(SIGMA * norm.ppf(U)), loc, scale, seg
    if design in LOCATION:
        loc, scale = generator.location(design, c.lin), np.ones(n)
    if design == "segment":
        seg = seg_rng.random(n) < SEGMENT_SHARE
        X = np.column_stack([X, seg.astype(float)])
        scale = scale * np.where(seg, SEGMENT_SCALE, 1.0)
    return X, loc + scale * metrics.gpd_quantile(U, xi), loc, scale, seg


def truth(design, a, xi, loc, scale):
    if design == "lognormal":
        return scale * np.exp(SIGMA * norm.ppf(a))
    return loc + scale * metrics.gpd_quantile(a, xi)


def expected(design, q, a, xi, loc, scale):
    """Expected pinball per row under the true law of the design."""
    if design == "lognormal":
        return metrics.lognormal_expected_pinball(q, scale, SIGMA, a)
    return (metrics.gpd_expected_pinball(q - loc, scale, xi, a)
            - a * metrics.gpd_cap_offset(scale, xi))


# The last fits, so that the bounded arms reuse the fit of the arm log.
_fit: dict = {}


def quantiles(cell, arm, X, y, Xte):
    k = (arm, *(cell[c] for c in KEY if c != "arm"))
    if k not in _fit:
        if len(_fit) > 2:
            _fit.clear()
        y_fit, back, _ = transforms.transform(arm, CAP_C, y)
        _fit[k] = back(models.quantiles(cell["model"], X, y_fit, Xte, seed=cell["seed"],
                                        levels=LEVELS, n_est=cell["n_est"]))
    return _fit[k]


def measure(cell):
    design, xi, seed, arm = cell["design"], cell["xi"], cell["seed"], cell["arm"]
    tuned.use(xi=design if design in TUNED_DESIGNS else TUNED_XI if design == "lognormal" else xi,
              n_train=cell["n_train"])
    rng, seg_rng = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    X, y, *_ = sample(design, cell["n_train"], rng, xi, seg_rng)
    Xte, _, loc, scale, seg = sample(design, cell["n_test"], rng, xi, seg_rng)
    if cell["sd_shift_target"] > 1.0:
        y0 = metrics.y0_for_sd_shift(y, cell["sd_shift_target"])
        if not np.isfinite(y0):
            raise RuntimeError(f"sd shift {cell['sd_shift_target']} unreachable on this seed")
        X, y = leverage.add_row(X, y, y0)

    base, _, kind = arm.partition("_")
    q = quantiles(cell, base, X, y, Xte)
    r = dict(sd_shift=float(metrics.sd_shift(y)), weight=transforms.upper_tail_weight(y),
             choice=transforms.choose(y))
    if kind:
        bound = transforms.log_bound(kind, y)
        r.update(bound=bound, n_bounded999=int((q[:, 3] > bound).sum()))
        q = np.minimum(q, bound)
    for i, (a, t) in enumerate(zip(LEVELS, TAGS)):
        best = truth(design, a, xi, loc, scale)
        e = expected(design, q[:, i], a, xi, loc, scale)
        o = expected(design, best, a, xi, loc, scale)
        r[f"epb{t}"] = float(e.mean())
        r[f"gap{t}"] = float(e.mean() / o.mean() - 1)
        r[f"qratio{t}"] = float(np.median(q[:, i] / best))
        if seg.any():
            r[f"seg_gap{t}"] = float(e[seg].mean() / o[seg].mean() - 1)
    return r


def main():
    cells = [dict(design=d, xi=xi, model=m, sd_shift_target=s, arm=a, seed=seed, n_est=N_EST,
                  n_train=N_TRAIN, n_test=N_TEST, y_transforms=models.TABPFN_Y)
             for m in MODELS for d in DESIGNS for xi in (XI if d != "lognormal" else [0.0])
             for s in SD_SHIFTS for seed in SEEDS for a in ARMS]
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"gap99 {r['gap99']:.2%}  gap999 {r['gap999']:.2%}")
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    for t in ("99", "999"):
        print(f"\n=== gap to the true quantiles at 0.{t}, %, median over seeds ===")
        print((100 * d.pivot_table(index=["model", "design", "xi", "sd_shift_target"],
                                   columns="arm", values=f"gap{t}", aggfunc="median")[ARMS]
               ).round(1).to_string())
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


if __name__ == "__main__":
    main()
