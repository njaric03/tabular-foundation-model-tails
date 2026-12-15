# -*- coding: utf-8 -*-
"""How much the quantile readout of `tabpfn` 9.1.0 changes the TabPFN-3 dose curve.

Every TabPFN-3 result ran on `tabpfn` 8.4.0. Version 9.1.0 changed two steps between the
network's output and a reported quantile, with the checkpoint and the forward pass left
as they were:

- PR #1215: `FullSupportBarDistribution.icdf` reads the two outer bars as the half-normal
  tails that `forward` already scored. In 8.4.0 it interpolated linearly inside them.
- PR #1288 and #1309: when the members of an ensemble are pooled, a member whose target
  was transformed has its bar masses moved onto the shared grid. In 8.4.0 that remap
  differenced a CDF that held all mass inside the member's grid; in 9.1.0 the member's
  outer bars spread as half-normal tails over the shared grid, and the first and last
  shared bars take what lies beyond.

Both are reimplemented here from the 9.1.0 source and applied to the 8.4.0 output of the
same fit, so the four readouts of one cell differ in nothing else: 8.4.0 (old remap, old
icdf), 9.1.0 (new remap, new icdf), and each change alone. With one member the shared and
the member grid coincide and only the icdf can change. Later releases (10.0.0 normalises
the target per member) are not measured here.

The cells are those of `clip_context.py` in `run/dose_ensemble.sh`: TabPFN-3 at one and
eight members, xi 0.7 and 0.9, the first ten of its twenty seeds, doses 1, 20 and 50,
raw and clip_200, at six threads. The `*_84` columns must reproduce the stored
`clip_context_dose_v3_nest*.csv` rows; `check_84` is the largest relative gap between the
8.4.0 readout here and the package's own quantiles in the same process.

Predictions written before the run, 10.12.2026:
  P1. One member: no reported number moves. The last bar holds a median mass of about
      4e-6 at every dose (`grid_occupancy.csv`), far below the 1e-3 that Q(0.999) would
      need to fall into it, and the left tail is never read. Median |change| of q99,
      q999, epb99 and epb999 below 0.01% in every dose.
  P2. Eight members: the remap moves at most a little of the safepower members' outer
      mass. The median change of epb99 and epb999 between the 8.4.0 and 9.1.0 readouts
      stays under 0.5% at every dose, and the cost of the row at a dose of 20 (epb at
      20 against 1) and the change of clip against raw each move by under one
      percentage point.
  Decision: a headline (the row's cost at 20 or 50, or clip against raw, as a median
  over seeds) that moves by one percentage point or more is listed for a rerun on a
  current version.

    OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 N_EST=1 OUTPUT=quantile_readout_nest1.csv \
        python -u experiments/side/quantile_readout.py
"""
import math

import numpy as np
import pandas as pd
from scipy.special import erfinv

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
)

quiet.silence()

XI = env.floats("XI", [0.7, 0.9])
SD_SHIFTS = env.floats("SD_SHIFTS", [1, 20, 50])
SEEDS = env.seeds(env.integer("SEEDS", 10))
N_EST = env.integer("N_EST", 1)
N_TRAIN = env.integer("N_TRAIN", 2000)
N_TEST = env.integer("N_TEST", 900)
CLIP_C = 200.0
MODEL = "TabPFN-V3"
LEVELS = [0.5, 0.9, 0.99, 0.999]
OUTPUT = env.text("OUTPUT", "quantile_readout.csv")
READOUTS = ["84", "91", "remap", "icdf"]  # remap: new remap, old icdf; icdf: the reverse

COLUMNS = (["model", "xi", "variant", "clip_c", "sd_shift_target", "sd_shift", "seed",
            "n_est", "n_train", "n_test", "n_clipped", "check_84", "mass_last_91",
            "q999_in_last_91"]
           + [f"{m}{t}_{r}" for r in READOUTS for m in ("q", "epb") for t in ("99", "999")]
           + ["seconds", "reason"])
KEY = ["model", "xi", "variant", "clip_c", "sd_shift_target", "seed", "n_est",
       "n_train", "n_test"]
# Half-normal placing half its mass within one bar width, as FullSupportBarDistribution.
HALF = math.sqrt(2.0) * erfinv(0.5)


def halfnormal_icdf(p, width):
    return width / HALF * math.sqrt(2.0) * erfinv(np.clip(p, 0.0, 1.0 - 1e-16))


def halfnormal_survival(d, width):
    """P(H > d) for the half-normal of one bar width, d >= 0."""
    from scipy.special import erfc
    return erfc(np.maximum(d, 0.0) / (width / HALF) / math.sqrt(2.0))


def icdf(probs, borders, level, tails):
    """The quantile at `level` per row; `tails` reads the outer bars as half-normal."""
    cum = np.cumsum(probs, axis=1)
    idx = np.clip((cum < level).sum(axis=1), 0, probs.shape[1] - 1)
    rows = np.arange(len(idx))
    before = cum[rows, idx] - probs[rows, idx]
    r = np.clip((level - before) / probs[rows, idx], 0.0, 1.0)
    widths = np.diff(borders)
    values = borders[idx] + widths[idx] * r
    if tails:
        right = borders[-2] + halfnormal_icdf(r, widths[-1])
        left = borders[1] - halfnormal_icdf(1.0 - r, widths[0])
        values = np.where(idx == len(widths) - 1, right, values)
        values = np.where(idx == 0, left, values)
    return values


def remap_91(logits, *, frm, to, **_):
    """Bar masses on `frm` moved onto `to`, with the outer bars of `frm` as half-normal
    tails and the outer bars of `to` taking everything beyond. Float64 throughout."""
    import torch
    if frm.shape == to.shape and torch.equal(frm.to(to.dtype), to):
        return torch.softmax(logits, dim=-1)
    f = frm.detach().cpu().double().numpy()
    t = to.detach().cpu().double().numpy()
    p = torch.softmax(logits.double(), dim=-1).cpu().numpy().reshape(-1, len(f) - 1)
    g = f[1:-1]                      # borders of the interior bars
    w = np.diff(g)
    pi = p[:, 1:-1]                  # interior bar masses
    cum = np.concatenate([np.zeros((len(p), 1)), np.cumsum(pi, axis=1)], axis=1)

    def cdf(y):
        """Mass of `frm` at or below each y, per row."""
        inner = np.clip(y, g[0], g[-1])
        k = np.clip(np.searchsorted(g, inner, side="right") - 1, 0, len(w) - 1)
        share = np.where(w[k] > 0, (inner - g[k]) / np.where(w[k] > 0, w[k], 1.0), 1.0)
        interior = cum[:, k] + pi[:, k] * np.clip(share, 0.0, 1.0)
        left = p[:, :1] * np.where(y < g[0], halfnormal_survival(g[0] - y, f[1] - f[0]), 1.0)
        right = p[:, -1:] * np.where(
            y > g[-1], 1.0 - halfnormal_survival(y - g[-1], f[-1] - f[-2]), 0.0)
        return left + interior + right

    # The outer bars of `to` reach to -inf and +inf, so only its inner borders are cut.
    c = cdf(t[1:-1])
    c = np.concatenate([np.zeros((len(p), 1)), c, np.ones((len(p), 1))], axis=1)
    out = np.clip(np.diff(c, axis=1), 0.0, None)
    return torch.as_tensor(out.reshape(*logits.shape[:-1], len(t) - 1), dtype=logits.dtype,
                           device=logits.device)


def pooled(m, Xte, new_remap):
    """Pooled bar probabilities and raw-space borders, with the 8.4.0 or 9.1.0 remap, and
    the package's own quantiles."""
    import tabpfn.regressor as reg
    import torch
    old = reg.translate_probs_across_borders
    if new_remap:
        reg.translate_probs_across_borders = remap_91
    try:
        out = m.predict(Xte, output_type="full", quantiles=LEVELS)
    finally:
        reg.translate_probs_across_borders = old
    probs = torch.softmax(out["logits"].double(), -1).cpu().numpy()
    borders = out["criterion"].borders.detach().cpu().double().numpy()
    q = np.stack([np.asarray(a, dtype=float) for a in out["quantiles"]], axis=1)
    return probs, borders, q


def measure(cell):
    xi, variant, target, seed = (cell[k] for k in ("xi", "variant", "sd_shift_target", "seed"))
    rng = np.random.default_rng(seed)
    train = generator.gpd(cell["n_train"], rng, xi=xi, clip=True)
    test = generator.gpd(cell["n_test"], rng, xi=xi, clip=True)
    X, y, shift = train.X, train.y, 1.0
    if target > 1.0:
        y0 = metrics.y0_for_sd_shift(train.y, target)
        if not np.isfinite(y0):
            raise RuntimeError(f"sd shift {target} unreachable on this seed")
        X, y = leverage.add_row(train.X, train.y, y0)
        shift = float(metrics.sd_shift(y))
    y_fit, _, n_clipped = transforms.transform(variant, cell["clip_c"], y)

    m = models.tabpfn_regressor(MODEL, seed, cell["n_est"])
    m.fit(X, y_fit)
    p_old, b, q_pkg = pooled(m, test.X, new_remap=False)
    p_new, b_new, _ = pooled(m, test.X, new_remap=True)
    assert np.array_equal(b, b_new)

    r = dict(sd_shift=shift, n_clipped=n_clipped)
    reads = {"84": (p_old, False), "91": (p_new, True), "remap": (p_new, False),
             "icdf": (p_old, True)}
    for name, (p, tails) in reads.items():
        q = np.stack([icdf(p, b, a, tails) for a in LEVELS], axis=1)
        if name == "84":
            r["check_84"] = float(np.max(np.abs(q - q_pkg) / np.maximum(np.abs(q_pkg), 1e-12)))
        if name == "91":
            r["mass_last_91"] = float(p[:, -1].mean())
            r["q999_in_last_91"] = float((q[:, 3] >= b[-2]).mean())
        for i, t in ((2, "99"), (3, "999")):
            r[f"q{t}_{name}"] = float(np.median(q[:, i]))
            r[f"epb{t}_{name}"] = float(
                metrics.gpd_expected_pinball(q[:, i], test.s, xi, LEVELS[i]).mean())
    return r


def main():
    arms = [("raw", 0.0), ("clip", CLIP_C)]
    cells = [dict(model=MODEL, xi=xi, variant=v, clip_c=c, sd_shift_target=target,
                  seed=seed, n_est=N_EST, n_train=N_TRAIN, n_test=N_TEST)
             for target in SD_SHIFTS for xi in XI for seed in SEEDS for v, c in arms]
    seconds = runner.run(
        OUTPUT, COLUMNS, KEY, cells, measure,
        show=lambda r: f"epb999 8.4 {r['epb999_84']:.4f} 9.1 {r['epb999_91']:.4f}  "
                       f"check {r['check_84']:.1e}")
    report()
    print(f"\ntotal {seconds:.0f}s -> {OUTPUT}")


def report():
    d = tables.ok_rows(pd.read_csv(paths.result(OUTPUT)))
    if d.empty:
        return
    print(f"\nlargest check_84: {d.check_84.max():.2e}")
    for t in ("99", "999"):
        for m in ("q", "epb"):
            d[f"d_{m}{t}"] = d[f"{m}{t}_91"] / d[f"{m}{t}_84"] - 1
    print("\n=== median change 8.4.0 -> 9.1.0 by arm and dose (%) ===")
    print((100 * d.groupby(["n_est", "variant", "sd_shift_target"])[
        ["d_q99", "d_q999", "d_epb99", "d_epb999"]].median()).round(3).to_string())
    print("\n=== headlines under each readout, median over seeds (%) ===")
    key = ["n_est", "xi", "seed"]
    for name in READOUTS:
        raw = d[d.variant == "raw"].set_index(key + ["sd_shift_target"])
        clean = raw.xs(1.0, level="sd_shift_target")
        rows = []
        for target in sorted(d.sd_shift_target.unique()):
            if target == 1.0:
                continue
            x = raw.xs(target, level="sd_shift_target")
            clip = d[(d.variant == "clip") & (d.sd_shift_target == target)].set_index(key)
            for t in ("99", "999"):
                c = f"epb{t}_{name}"
                cost = (x[c] / clean[c] - 1).groupby("n_est").median()
                gain = (clip[c] / x[c] - 1).groupby("n_est").median()
                for n in cost.index:
                    rows.append(dict(readout=name, n_est=n, dose=target, level=t,
                                     row_cost=100 * cost[n], clip_vs_raw=100 * gain.get(n, np.nan)))
        print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
