# -*- coding: utf-8 -*-
"""Verdicts of predictions G1 to G5 and R1 to R5 of 25.12.2026: tail shape by context size
over five tail families, and both questions on generators drawn at random.

Reads the outputs of `run/general_designs.sh`; written with the predictions, before any of
its runs. A unit is a seed within a family on the fixed designs and a generator on the
random ones. A model whose files are not there yet is skipped.

    python -m analysis.general_designs
"""
import numpy as np
import pandas as pd

from common import designs, paths, tables

LABELS = {"TabICLv2 x1": "TabICLv2_nest1", "TabICLv2 x8": "TabICLv2_nest8",
          "TabPFN-V3 x1": "TabPFN-V3_nest1", "TabPFN-V3 x8": "TabPFN-V3_nest8",
          "TabPFN-v3.5 x1": "TabPFN-v3.5_nest1", "TabPFN-v3.5 x8": "TabPFN-v3.5_nest8",
          "GBM": "GBM"}
N_GRID = (500, 2000, 8000)
SEEDS, GENERATORS = 20, 60
ENOUGH_SEEDS, ENOUGH_GENERATORS = 14, 40


def load(folder, stem, name):
    files = sorted((paths.ROOT / "results" / folder).glob(f"{stem}_{name}*.csv"))
    return tables.ok_rows(pd.concat([pd.read_csv(f) for f in files],
                                    ignore_index=True)) if files else None


def verdict(ok) -> str:
    return "holds" if ok else "FAILS"


def shape(name, d, informed):
    fixed, rand = d[d.design == "fixed"], d[d.design == "random"]
    print(f"\n=== {name}: share of the change, median (fixed: over {SEEDS} seeds, "
          f"random: over {GENERATORS} generators) ===")
    for col in ("shape_share", "scale_share"):
        t = fixed.pivot_table(index="family", columns="n_train", values=col, aggfunc="median")
        t.loc["random"] = rand.groupby("n_train")[col].median()
        print(f"{col}\n{t.round(2).to_string()}")

    def wide(x, col):
        return x.pivot(index=["family", "seed"], columns="n_train", values=col)

    share, scale = wide(fixed, "shape_share"), wide(fixed, "scale_share")
    ref = wide(informed, "shape_share")
    grows = (share[8000] > share[500]).groupby("family").sum()
    print(f"G1 {verdict((grows >= ENOUGH_SEEDS).all())}: grows 500 to 8000 in "
          f"{grows.to_dict()} of {SEEDS} seeds")
    med = scale.groupby("family").median()
    print(f"G2 {verdict(med.ge(0.8).all().all() and med.le(1.2).all().all())}: median scale "
          f"share {med.min().min():.2f} to {med.max().max():.2f}")
    below = (share[2000] < ref[2000]).groupby("family").sum()
    print(f"G3 {verdict((below >= ENOUGH_SEEDS).all())}: below the informed fit at 2000 in "
          f"{below.to_dict()}; at 8000 in {(share[8000] < ref[8000]).groupby('family').sum().to_dict()}")
    r, c = wide(rand, "shape_share"), wide(rand, "scale_share")
    lower = {n: int((r[n] < c[n]).sum()) for n in N_GRID}
    print(f"G4 {verdict(min(lower[500], lower[2000]) >= ENOUGH_GENERATORS)}: shape share below "
          f"scale share in {lower} of {len(r)} generators")
    up = int((r[8000] > r[500]).sum())
    print(f"G5 {verdict(up >= ENOUGH_GENERATORS)}: grows in {up} of {len(r)} generators")


def row(name, d):
    print(f"\n=== {name}: gap to the true quantiles, %, median over {d.seed.nunique()} "
          "random generators ===")
    print((100 * d.pivot_table(index="sd_shift_target", columns="arm", values=["gap99", "gap999"],
                               aggfunc="median")).round(1).to_string())
    for t in ("99", "999"):
        e = d.pivot(index="seed", columns=["sd_shift_target", "arm"], values=f"epb{t}")
        judged = "" if t == "99" else ", reported without a prediction but for R3"
        print(f"-- level 0.{t}{judged}")
        up = e[50, "raw"] / e[1, "raw"] - 1
        print(f"R1 {verdict((up > 0).sum() >= ENOUGH_GENERATORS)}: the row raises raw's loss in "
              f"{(up > 0).sum()}, median {up.median():+.1%}")
        move = {s: e[s, "log"] / e[1, "log"] - 1 for s in (20, 50)}
        print(f"R2 {verdict(all(abs(m.median()) <= 0.02 for m in move.values()))}: the row under "
              "the log, " + ", ".join(f"{s}: median {m.median():+.1%}, largest {m.abs().max():.1%}"
                                      for s, m in move.items()))
        gain = e[1, "log"] / e[1, "raw"] - 1
        print(f"R3 {verdict((gain < 0).sum() >= ENOUGH_GENERATORS)}: clean, log below raw in "
              f"{(gain < 0).sum()}, median {gain.median():+.1%}")
        cap = e[50, "clip"] / e[50, "raw"] - 1
        print(f"R4 {verdict((cap < 0).sum() >= ENOUGH_GENERATORS)}: under the row, cap below raw "
              f"in {(cap < 0).sum()}, median {cap.median():+.1%}")
        by = pd.DataFrame(dict(row=up, log=gain, cap=cap)).groupby(d.groupby("seed").family.first())
        print((100 * by.median()).round(1).assign(n=by.size()).to_string())
    fit = d[(d.arm == "log") & (d.sd_shift_target == 50)].fit_shift
    ratio = fit / d[(d.arm == "log") & (d.sd_shift_target == 1)].set_index("seed").fit_shift.reindex(
        d[(d.arm == "log") & (d.sd_shift_target == 50)].seed).to_numpy()
    print(f"R5 {verdict(fit.max() <= 1.1)}: sd shift of log(y) with a row at 50, largest "
          f"{fit.max():.3f}, over clean {np.max(ratio):.3f}")


def main():
    informed = load("h1_shape_vs_scale", "tail_share", "informed")
    if informed is not None:
        print("=== informed fit, shape share, median and quartiles ===")
        q = informed.groupby(["family", "n_train"]).shape_share.quantile([0.25, 0.5, 0.75])
        print(q.unstack([1, 2]).reindex(designs.FAMILIES).round(2).to_string())
    for name, file in LABELS.items():
        d = load("h1_shape_vs_scale", "tail_share", file)
        if d is not None and informed is not None:
            shape(name, d, informed)
    for name, file in LABELS.items():
        d = load("h3_repair", "random_generators", file)
        if d is not None:
            row(name, d)


if __name__ == "__main__":
    main()
