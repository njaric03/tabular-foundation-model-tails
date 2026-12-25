# -*- coding: utf-8 -*-
"""Verdicts of predictions S0 to S7 of 25.12.2026: the log where it is not the natural
scale of the target.

Reads the outputs of `run/log_scale.sh`; written with the predictions, before any of its
runs. A unit is a seed, 20 per design. A file that is not there yet is skipped.

    python -m analysis.log_scale
"""
import numpy as np
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from analysis.dose_ensemble import generator_law
from common import paths, tables

FILES = {"TabICLv2 x1": "log_scale_TabICLv2_nest1", "TabICLv2 x8": "log_scale_TabICLv2_nest8",
         "TabPFN-V3 x1": "log_scale_TabPFN-V3_nest1", "TabPFN-V3 x8": "log_scale_TabPFN-V3_nest8",
         "TabPFN-v3.5 x1": "log_scale_TabPFN-v3.5_nest1",
         "TabPFN-v3.5 x8": "log_scale_TabPFN-v3.5_nest8",
         "GBM": "log_scale_GBM", "GBM-tuned": "log_scale_GBM-tuned",
         "LGBM-tuned": "log_scale_LGBM-tuned"}
FOUNDATION = [m for m in FILES if m.startswith("Tab")]
TREES = [m for m in FILES if not m.startswith("Tab")]
SHIFTS = ("shift5", "shift20")


def load(config):
    """The model's file, or its parts when the run was split over processes."""
    folder = paths.ROOT / "results" / "h3_repair"
    files = [*folder.glob(f"{FILES[config]}.csv"), *sorted(folder.glob(f"{FILES[config]}_p?.csv"))]
    return tables.ok_rows(pd.concat([pd.read_csv(f) for f in files],
                                    ignore_index=True)) if files else None


def wide(d, col, xi=0.7):
    """Seeds by (design, sd shift, arm); the lognormal joins every xi."""
    d = d[(d.xi == xi) | (d.design == "lognormal")]
    return d.pivot_table(index="seed", columns=["design", "sd_shift_target", "arm"], values=col)


def table(d):
    for t in ("99", "999"):
        print(f"\ngap at 0.{t}, %, median over seeds")
        w = d.pivot_table(index=["design", "xi", "sd_shift_target"], columns="arm",
                          values=f"gap{t}", aggfunc="median", sort=False)
        print((100 * w).round(1).to_string())
    n = d[(d.arm == "raw")].groupby(["design", "xi", "sd_shift_target"], sort=False).choice
    print("\nchoice of transforms.choose:", n.agg(lambda c: c.value_counts().to_dict()).to_dict())


def control(d, name="clip_context_dose_tabicl_nest1.csv"):
    """S0: the design `scale` repeats the stored cells of clip_context.py."""
    old = tables.ok_rows(pd.read_csv(paths.result(f"h3_repair/{name}")))
    old = generator_law(old[(old.xi == 0.7) & old.variant.isin(["raw", "clip", "log"])])
    old = old[(old.variant != "clip") | (old.clip_c == 200)]
    key = ["sd_shift_target", "arm", "seed"]
    j = (d[(d.design == "scale") & (d.xi == 0.7)].set_index(key)[["epb99", "epb999"]]
         .join(old.rename(columns={"variant": "arm"}).set_index(key)[["epb99", "epb999"]],
               rsuffix="_old", how="inner"))
    gap = max(float((j[c] / j[f"{c}_old"] - 1).abs().max()) for c in ("epb99", "epb999"))
    verdict("S0", len(j) >= 120 and gap <= 0.01, f"{len(j)} cells, largest relative gap {gap:.1e}")


def wins(w, design, a, b, shift=1.0):
    return int((w[(design, shift, a)] < w[(design, shift, b)]).sum())


def rules(config, d, best_tree):
    g99, g999, e99 = wide(d, "gap99"), wide(d, "gap999"), wide(d, "epb99")
    med = {k: g99[(k, 1.0, "log")].median() for k in ("scale", *SHIFTS)}
    verdict("S1", med["shift20"] > med["scale"],
            "log's gap at 0.99, clean: " + ", ".join(f"{k} {v:.1%}" for k, v in med.items()))
    n = {k: wins(g99, k, "log", "raw") for k in SHIFTS}
    verdict("S2", n["shift5"] >= 14, f"log below raw at 0.99, clean: {n} of {len(g99)} (shift5)")
    n = {k: wins(g999, k, "log", "raw") for k in SHIFTS}
    verdict("S3", min(n.values()) >= 14, f"log below raw at 0.999, clean: {n} of {len(g999)}")
    m, n = g99[("lognormal", 1.0, "log")].median(), wins(g99, "lognormal", "log", "raw")
    verdict("S4", m < 0.015 and n >= 14, f"lognormal: log's gap {m:.1%}, below raw in {n}")
    rise = {k: (e99[(k, 20.0, "log")] / e99[(k, 1.0, "log")] - 1).median()
            for k in d.design.unique()}
    verdict("S5", max(abs(v) for v in rise.values()) <= 0.01,
            "log, row against clean at 0.99: " + ", ".join(f"{k} {v:+.2%}"
                                                           for k, v in rise.items()))
    if best_tree:
        mine = {k: g99[(k, 1.0, "log")].median() for k in best_tree}
        verdict("S7", all(mine[k] < best_tree[k] for k in mine),
                "log's gap against the best tuned tree and arm: "
                + ", ".join(f"{k} {mine[k]:.1%} / {best_tree[k]:.1%}" for k in mine))


def main():
    pd.set_option("display.width", 220)
    data = {c: load(c) for c in FILES}
    data = {c: d for c, d in data.items() if d is not None}
    for c, d in data.items():
        print(f"\n=== {c}, {len(d)} cells ===")
        table(d)
    best_tree = {}
    for c in ("GBM-tuned", "LGBM-tuned"):
        if c in data:
            m = wide(data[c], "gap99").median()
            for k in data[c].design.unique():
                best = min(m[(k, 1.0, a)] for a in ("raw", "clip", "log"))
                best_tree[k] = min(best, best_tree.get(k, np.inf))
    print("\n=== verdicts, xi 0.7 ===")
    if "TabICLv2 x1" in data:
        control(data["TabICLv2 x1"])
    for c in FOUNDATION:
        if c in data:
            print(f"\n{c}")
            rules(c, data[c], best_tree)
    if "GBM-tuned" in data:
        w = wide(data["GBM-tuned"], "epb99")
        r = {k: (w[(k, 1.0, "log")] / w[(k, 1.0, "raw")] - 1).median() for k in SHIFTS}
        print("\nGBM-tuned")
        verdict("S6", max(abs(v) for v in r.values()) <= 0.02, "log against raw at 0.99, clean: "
                + ", ".join(f"{k} {v:+.1%}" for k, v in r.items()))


if __name__ == "__main__":
    main()
