# -*- coding: utf-8 -*-
"""What the frozen cap costs a legitimate high-risk segment, where the truth is known.

A cap cannot tell an error from a genuine extreme. On real tables the two cannot be
separated either, so the cost of capping genuine extremes is measured here, on the GPD
generator with a constant xi, plus a segment: a binary feature g, 1 with probability
SHARE, that multiplies the conditional scale by M. The model sees g, so the segment is
learnable and its larger values are signal, not noise. M = 1 is the control: g is then a
feature with no effect.

    clean       the context as drawn
    shift 20    one added row at the centre of x (g = 0) sized to an sd shift of 20, the
                treatment of `clip_context.py`

Arms raw and clip_200 (median + 200 robust sd of the context), the cap frozen after the
runs of 12.9.2026. The loss is the expected pinball under the true conditional law,
computed in closed form for every test row, so it carries no Monte Carlo noise from the
test targets:

    E rho_tau(Y - q) = E(Y - q)+ - (1 - tau)(E Y - q),
    E(Y - q)+ = m (1 + xi q / sigma)^(1 - 1/xi) for q >= 0,  m = sigma / (1 - xi)

The pinball on the drawn test targets is kept beside it. Both are reported for the whole
test set and for the rows in and out of the segment, with the clipped context rows
counted by segment. Seeds are 7500, 8500, ..., which no earlier run of the generator used.

PREDICTIONS WRITTEN BEFORE THE RUN, 1.10.2026
---------------------------------------------
Expected pinball, paired over seeds, foundation models (TabPFN-V3, TabICLv2) unless said.

S1, the control. At M = 1 on a clean context clip_200 changes the expected pinball at 0.99
over the whole test set by less than 2% on the median for each foundation model.

S2, the benefit replicates. At M = 1 under the shift of 20 clip_200 lowers the expected
pinball at 0.99 in at least 18 of 20 seeds for each foundation model.

S3, the segment pays. At M = 20 on a clean context:
  (a) at least half of the clipped context rows are segment rows, on the median;
  (b) the segment's expected pinball at 0.999 is higher under clip_200 than under raw in at
      least 14 of 20 seeds for each foundation model;
  (c) for each foundation model the median relative change of the segment's expected
      pinball at 0.99 is larger than that of the whole test set.

S4, the benefit survives the segment. At M = 20 under the shift of 20 clip_200 lowers the
expected pinball at 0.99 over the whole test set in at least 15 of 20 seeds for TabPFN-V3.

GBM is reported without a prediction. M = 5 lies between and carries none either.

OUTCOME, 1.10.2026
------------------
S1 holds (-0.17% and -0.31%). S2 half: TabPFN-V3 20 of 20, TabICLv2 12 of 20 and +7.4% at
0.999. S3 holds: 3 of 4 clipped rows are segment rows, the segment's 0.999 loss rises in 18
and 20 of 20 seeds (+5.3%, +15.9%), and at 0.99 the segment pays more than the whole set.
S4 holds, 20 of 20. Whether the cap pays depends on what the error does to the raw model:
it hurts TabPFN-V3 (+10% at 0.99), which the cap repairs at a small cost to the segment;
it lifts TabICLv2's too-low clean Q(0.999), and the cap takes the lift away (+54% at 0.999
at M = 20 under the error). Full outcome in PREREGISTRATION.md.

A log arm and TabPFN-V3's default ensemble, 20.10.2026: the same seeds with
ARMS=raw,clip,log, one member for all three models and eight for TabPFN-V3
(`run/confirm_ensemble_log.sh`). Predictions E1 to E3 and L1 to L4 are in
PREREGISTRATION.md, their verdicts come from `analysis/confirm_ensemble_log.py`.
Outcome, 21.10.2026: all seven hold. Eight members cut the row's cost to TabPFN-V3 from
+10.0% to +2.3% at 0.99 and the cap's gain from -9.6% to -2.6%. Log beats clip_200 for
both models at 0.99 but puts TabPFN-V3's Q(0.999) in the segment at M = 20 at about twice
the truth. Its log
rows count n_clipped_seg wrongly (the guard in `measure`). Full outcome in
PREREGISTRATION.md.

TabPFN-3.5 on the same seeds, 21.10.2026: MODELS=TabPFN-v3.5 on the GPU at one and eight
members (`run/confirm_tabpfn35.sh`); predictions F1 to F5 in PREREGISTRATION.md, verdicts
from `analysis/confirm_tabpfn35.py`. Outcome: F1 and F3a fail. The added row costs 3.5
+2.1% at 0.99 and +49% at 0.999 at one member, nothing at eight, where the cap only
costs; under log Q(0.999) in the segment is 1.92 times the truth.

The conditional cap, 29.10.2026: ARMS=raw,clip,cclip on the same seeds at one member
(`run/conditional_cap.sh segment`). cclip applies clip_200 to the residuals standardised
by the model's own cross-fitted median and 0.9 quantile (`transforms.cclip`), so a
segment row whose g predicts its scale is not capped. `row_touched` says whether the
added row was lowered. Predictions U0 to U5 in PREREGISTRATION.md, verdicts from
`analysis/conditional_cap.py`. Outcome: all six hold, raw and clip_200 equal the rows of
20.10.2026 bit for bit. At M = 20 on a clean context cclip lowers no segment row in 19
and 17 of 20 seeds, where clip_200 lowers at least one in every seed; the segment's loss
at 0.999 is +0.05% and +0.6% over raw against +5.3% and +15.9%. The added row is lowered
in every seed and TabPFN-V3 keeps its -9.6% at 0.99. TabICLv2 under the error at M = 20
still pays, less than under clip_200. Full outcome in PREREGISTRATION.md.

    MODELS=GBM SEEDS=2 python -u experiments/h3_repair/legit_segment.py
"""
import numpy as np
import pandas as pd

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

MODELS = env.models("TabPFN-V3,TabICLv2,GBM")
XI = env.floats("XI", [0.7])
SD_SHIFTS = env.floats("SD_SHIFTS", [1, 20])
CLIP_C = env.floats("CLIP_C", [200])
SEEDS = [s + 500 for s in env.seeds(env.integer("SEEDS", 20))]
N_TRAIN = env.integer("N_TRAIN", 2000)
N_TEST = env.integer("N_TEST", 5000)
N_EST = env.integer("N_EST", 1)
# raw, clip and cclip (one arm per CLIP_C) and log, which the generator's positive
# target allows.
ARM_NAMES = env.names("ARMS", "raw,clip")
CAPS = ("clip", "cclip")
OUTPUT = env.text("OUTPUT", "legit_segment.csv")
# Not knobs: the design of the segment. Both are columns.
SCALES = (1.0, 5.0, 20.0)
SHARE = 0.05
LEVELS = [0.5, 0.9, 0.99, 0.999]
TAGS = ["50", "90", "99", "999"]
PARTS = ("all", "seg", "out")
if "raw" not in ARM_NAMES or set(ARM_NAMES) - {"raw", "clip", "log", "cclip"}:
    raise ValueError(f"ARMS takes raw and any of clip, log and cclip, not {ARM_NAMES}")
ARMS = [(a, c) for a in ARM_NAMES for c in (CLIP_C if a in CAPS else [0.0])]

COLUMNS = (["model", "xi", "seg_scale", "seg_share", "sd_shift_target", "variant", "clip_c",
            "seed", "n_est", "n_train", "n_test", "sd_shift", "natural_shift", "n_seg_context",
            "n_seg_test", "n_clipped", "n_clipped_seg", "row_touched"]
           + [f"epb{t}_{p}" for p in PARTS for t in TAGS]
           + [f"pb{t}_{p}" for p in PARTS for t in TAGS]
           + [f"qratio{t}_{p}" for p in ("seg", "out") for t in ("99", "999")]
           + ["seconds", "reason"])
KEY = ["model", "xi", "seg_scale", "seg_share", "sd_shift_target", "variant", "clip_c",
       "seed", "n_est", "n_train", "n_test"]


def design(cell):
    """Context, test and the true scales, the same base draws for every M of a seed."""
    xi, seed, M = cell["xi"], cell["seed"], cell["seg_scale"]
    rng = np.random.default_rng(seed)
    train = generator.gpd(cell["n_train"], rng, xi=xi, clip=True)
    test = generator.gpd(cell["n_test"], rng, xi=xi, clip=True)
    seg = np.random.default_rng([seed, 1])
    g_tr = (seg.random(cell["n_train"]) < cell["seg_share"]).astype(float)
    g_te = (seg.random(cell["n_test"]) < cell["seg_share"]).astype(float)
    X = np.column_stack([train.X, g_tr])
    Xte = np.column_stack([test.X, g_te])
    y = train.y * np.where(g_tr > 0, M, 1.0)
    yte = test.y * np.where(g_te > 0, M, 1.0)
    sigma_te = test.s * np.where(g_te > 0, M, 1.0)
    return X, y, g_tr, Xte, yte, g_te, sigma_te


def measure(cell):
    tuned.use(xi=cell["xi"], n_train=cell["n_train"])
    X, y, g, Xte, yte, g_te, sigma = design(cell)
    natural = float(metrics.sd_shift(y))
    if cell["sd_shift_target"] > 1.0:
        y0 = metrics.y0_for_sd_shift(y, cell["sd_shift_target"])
        if not np.isfinite(y0):
            raise RuntimeError(f"sd shift {cell['sd_shift_target']} unreachable on this seed")
        X, y = leverage.add_row(X, y, y0)
        g = np.append(g, 0.0)
    if cell["variant"] == "cclip":
        def scale(Xa, ya, Xb):
            return models.quantiles(cell["model"], Xa, ya, Xb, seed=cell["seed"],
                                    levels=transforms.CCLIP_LEVELS, n_est=cell["n_est"])
        y_fit, back, n = transforms.cclip(X, y, cell["clip_c"], scale, cell["seed"])
    else:
        y_fit, back, n = transforms.transform(cell["variant"], cell["clip_c"], y)
    q = back(models.quantiles(cell["model"], X, y_fit, Xte, seed=cell["seed"],
                              levels=LEVELS, n_est=cell["n_est"]))
    xi = cell["xi"]
    parts = {"all": np.ones(len(yte), bool), "seg": g_te > 0, "out": g_te == 0}
    # Only a cap clips. log lowers every value above 1, which is no clipped row; the
    # log rows of 20.10.2026 were written before this guard and count them.
    capped = cell["variant"] in CAPS
    clipped = (y_fit < y) & (g > 0) if capped else np.zeros(len(y), bool)
    # The added row is the last one; on a clean context there is none to touch.
    added = cell["sd_shift_target"] > 1.0
    r = dict(sd_shift=float(metrics.sd_shift(y)), natural_shift=natural,
             n_seg_context=int(g.sum()), n_seg_test=int(parts["seg"].sum()),
             n_clipped=n, n_clipped_seg=int(clipped.sum()),
             row_touched=bool(capped and y_fit[-1] < y[-1]) if added else "")
    for i, (a, t) in enumerate(zip(LEVELS, TAGS)):
        e = metrics.gpd_expected_pinball(q[:, i], sigma, xi, a)
        for p, rows in parts.items():
            r[f"epb{t}_{p}"] = float(e[rows].mean())
            r[f"pb{t}_{p}"] = metrics.pinball(yte[rows], q[rows, i], a)
    for i, (a, t) in ((2, (0.99, "99")), (3, (0.999, "999"))):
        truth = sigma * metrics.gpd_quantile(a, xi)
        for p in ("seg", "out"):
            r[f"qratio{t}_{p}"] = float(np.median(q[parts[p], i] / truth[parts[p]]))
    return r


def main():
    cells = [dict(model=m, xi=xi, seg_scale=M, seg_share=SHARE, sd_shift_target=s,
                  variant=v, clip_c=c, seed=seed, n_est=N_EST, n_train=N_TRAIN,
                  n_test=N_TEST)
             for m in MODELS for xi in XI for M in SCALES for s in SD_SHIFTS
             for seed in SEEDS for v, c in ARMS]
    seconds = runner.run(OUTPUT, COLUMNS, KEY, cells, measure,
                         show=lambda r: f"epb99 {r['epb99_all']:.4f}  seg {r['epb99_seg']:.4f}"
                                        f"  epb999 seg {r['epb999_seg']:.3f}"
                                        f"  clipped {r['n_clipped']} ({r['n_clipped_seg']} seg)")
    report()
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


def report():
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    if d.empty:
        return
    key = ["model", "n_est", "xi", "seg_scale", "sd_shift_target", "seed"]
    arm = {v: d[d.variant == v].set_index(key) for v in d.variant.unique()}
    cols = ["epb99_all", "epb99_seg", "epb999_all", "epb999_seg", "epb99_out"]
    by = ["model", "n_est", "seg_scale", "sd_shift_target"]
    for a, b in (("clip", "raw"), ("log", "raw"), ("log", "clip"), ("cclip", "raw"),
                 ("cclip", "clip"), ("cclip", "log")):
        if a not in arm or b not in arm:
            continue
        rel = (arm[a][cols] / arm[b][cols] - 1).dropna()
        print(f"\n=== {a} against {b}, expected pinball, median over seeds ===")
        print(rel.groupby(level=by).median().round(4).to_string())
        print(f"\n=== seeds where {a} is lower than {b} ===")
        print((rel < 0).groupby(level=by).sum().to_string())
    for a in CAPS:
        if a not in arm:
            continue
        clipped = arm[a][["n_clipped", "n_clipped_seg"]].groupby(level=by).median()
        print(f"\n=== context rows lowered by {a}, median ===")
        print(clipped.to_string())
    ratio = d.groupby(["model", "n_est", "seg_scale", "sd_shift_target", "variant"])[
        ["qratio99_seg", "qratio999_seg", "qratio99_out", "qratio999_out"]].median()
    print("\n=== predicted over true quantile, median ===")
    print(ratio.round(3).to_string())


if __name__ == "__main__":
    main()
