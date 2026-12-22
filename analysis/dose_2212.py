# -*- coding: utf-8 -*-
"""Verdicts of rules C1 to C5 and V1 to V3 of 22.12.2026: the dose curve of TabICLv2 at
one and eight members, and raw TabPFN-V3 under tabpfn 10.0.0. Expected pinball under the
generator's law; a task is one (xi, seed) pair, 40 in all. A missing file is skipped.

    python -m analysis.dose_2212
"""
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from analysis.dose_ensemble import arm, generator_law, load, rise, wide

FILES = {("ICL", 1): "clip_context_dose_tabicl_nest1.csv",
         ("ICL", 8): "clip_context_dose_tabicl_nest8.csv",
         ("V3", 1): "clip_context_dose_v3_tabpfn10_nest1.csv",
         ("V3", 8): "clip_context_dose_v3_tabpfn10_nest8.csv"}
# Stored medians under tabpfn 8.4.0 (22.10.2026, generator's law) at a shift of 50.
OLD = {(1, "epb99"): .082, (1, "epb999"): .230, (8, "epb99"): .008, (8, "epb999"): .069}
SHIFTS = (4.0, 20.0, 50.0)


def main():
    w = {}
    for k, f in FILES.items():
        d = load(f)
        if d is None:
            continue
        g = generator_law(d)
        w[k] = {c: wide(g, c) for c in ("q99", "q999", "epb99", "epb999")}
        # Only tasks with every shift measured.
        w[k] = {c: v.dropna() for c, v in w[k].items()}
        print(f"\n{k[0]} x{k[1]}: {len(d)} rows, {len(w[k]['epb99'])} complete tasks")
        for c, v in w[k].items():
            for s in SHIFTS:
                r = rise(v, s)
                xi = " ".join(f"xi{x:g} {a.median():+.1%}" for x, a in r.groupby(level="xi"))
                print(f"  {c:6s} shift {s:<3g} median {r.median():+7.2%}  quartiles "
                      f"{r.quantile(.25):+.1%} {r.quantile(.75):+.1%}  up {(r > 0).sum()}/{len(r)}"
                      f"  worst {r.max():+.1%}  {xi}")
        if k[0] == "ICL":
            for c in ("epb99", "epb999"):
                for v in ("clip", "log"):
                    print(f"  {c} {v} over raw, shift 1/4/20/50: " + "  ".join(
                        f"{a.median():+.1%} ({(a < 0).sum()})"
                        for a in (arm(w[k][c], s, v, "raw") for s in (1.0, *SHIFTS))))
    print()
    if ("ICL", 1) in w and ("ICL", 8) in w:
        a, b = w[("ICL", 1)], w[("ICL", 8)]
        for s in (20.0, 50.0):
            r1, r8 = rise(a["epb99"], s), rise(b["epb99"], s)
            verdict("C1", r8.median() > 0 and r8.median() >= r1.median() / 2,
                    f"shift {s:g}: {r8.median():+.2%} at eight, {r1.median():+.2%} at one")
            n = int((r8 < r1.reindex(r8.index)).sum())
            verdict("C2", n < 30, f"shift {s:g}: smaller at eight in {n} of {len(r8)}")
            q1, q8 = rise(a["q99"], s), rise(b["q99"], s)
            verdict("C3", q8.median() < 0 and q8.median() <= q1.median() / 2,
                    f"shift {s:g}: Q(0.99) {q8.median():+.1%} at eight, {q1.median():+.1%} at one")
        r = rise(b["epb999"], 20.0)
        verdict("C4", (r < 0).sum() >= 24 and r.median() < 0,
                f"0.999, shift 20: lower in {(r < 0).sum()} of {len(r)}, median {r.median():+.1%}")
        r, c = arm(b["epb99"], 50.0, "clip", "raw"), arm(b["epb99"], 1.0, "clip", "raw")
        verdict("C5", (r < 0).sum() >= 28 and c.median() <= .02,
                f"clip_200 below raw at shift 50 in {(r < 0).sum()} of {len(r)}, median "
                f"{r.median():+.1%}; clean {c.median():+.2%}")
    if ("V3", 1) in w and ("V3", 8) in w:
        for n in (1, 8):
            for rule, c in (("V1", "epb999"), ("V2", "epb99")):
                r = rise(w[("V3", n)][c], 50.0).median()
                verdict(rule, abs(r - OLD[(n, c)]) <= .01,
                        f"{c} x{n}, shift 50: {r:+.1%} against {OLD[(n, c)]:+.1%} on 8.4.0")
        for s in (20.0, 50.0):
            r1, r8 = (rise(w[("V3", n)]["epb99"], s) for n in (1, 8))
            k = int((r8 < r1.reindex(r8.index)).sum())
            verdict("V3", k >= 30, f"shift {s:g}: smaller at eight in {k} of {len(r8)}")


if __name__ == "__main__":
    main()
