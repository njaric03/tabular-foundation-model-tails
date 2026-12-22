# -*- coding: utf-8 -*-
"""Verdicts of the predictions of 22.12.2026: TabICLv2 at eight members, the target
transform, and the conditional cap at eight members.

Reads the outputs of `run/nest8_2212.sh`; a part that is not there yet is skipped, and
every line says how many seeds or tables it rests on. Written with the predictions in
docs/predictions_2212.md, before any of the runs.

    python -m analysis.nest8_2212
"""
import pandas as pd

from analysis.confirm_ensemble_log import seg_rel, unit_rel, verdict
from common import paths, tables

CLEAN, SHIFT = 1.0, 20.0
FM = ("TabICLv2", "TabPFN-V3")
DIR = paths.ROOT / "results" / "h3_repair"


def parts(pattern):
    """The parts of one run as one frame, or None."""
    files = sorted(DIR.glob(pattern))
    if not files:
        print(f"{pattern}: not there yet")
        return None
    return tables.ok_rows(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))


def rise(d):
    """Per table: the median over repeats of raw's loss at 0.99 under the visible error over
    the clean context, minus one."""
    w = d[d.arm == "raw"].pivot_table(index=["dataset", "repeat"], columns="context",
                                      values="pb99")
    return (w.visible / w.clean - 1).groupby(level="dataset").median()


def clean_gap(a, b):
    """Per table: the median over repeats of a's clean raw loss at 0.99 over b's."""
    s = [d[(d.arm == "raw") & (d.context == "clean")].set_index(["dataset", "repeat"]).pb99
         for d in (a, b)]
    return (s[0] / s[1] - 1).dropna().groupby(level="dataset").median()


def listing(s):
    return ", ".join(f"{k} {v:+.2%}" for k, v in s.items())


def count(name, r, need, detail="", below=True):
    n = int((r < 0).sum() if below else (r > 0).sum())
    verdict(name, n >= need, f"{detail}{n} of {len(r)} {'below' if below else 'above'}, "
                             f"median {r.median():+.2%}")


def segment():
    d = parts("legit_segment_nest8_TabICLv2_s*.csv")
    if d is None:
        return
    count("N1", seg_rel(d, "epb99_all", 1.0, SHIFT, "log", "raw"), 18, "log/raw: ")
    count("N2", seg_rel(d, "epb999_seg", 20.0, CLEAN, "clip", "raw"), 14, "clip/raw: ",
          below=False)
    count("N3", seg_rel(d, "epb99_all", 20.0, SHIFT, "clip", "raw"), 11, "clip/raw: ",
          below=False)
    count("N4", seg_rel(d, "epb999_all", 1.0, CLEAN, "log", "raw"), 15, "log/raw: ")
    print("\nmedians over seeds, TabICLv2 at eight members:")
    for col in ("epb99_all", "epb999_all", "epb99_seg", "epb999_seg"):
        for M in (1.0, 5.0, 20.0):
            line = [f"  {col:11s} M {M:4g}"]
            r = seg_rel(d, col, M, SHIFT, "raw", "raw", CLEAN)
            line.append(f"raw shift/clean {r.median():+7.2%} ({(r > 0).sum()} up)")
            for s in (CLEAN, SHIFT):
                for arm in ("clip", "log"):
                    r = seg_rel(d, col, M, s, arm, "raw")
                    line.append(f"{arm}/raw@{s:g} {r.median():+7.2%} ({(r < 0).sum()} low)")
            print("  ".join(line))
    print(d.groupby(["seg_scale", "sd_shift_target", "variant"])[
        ["qratio99_seg", "qratio999_seg", "qratio99_out", "qratio999_out"]]
        .median().round(3).to_string())


def unit():
    d = parts("unit_error_confirm_nest8_TabICLv2_*.csv")
    if d is None:
        return None
    def u(level, cx, a, b):
        return unit_rel(d, level, cx, a, b).droplevel("model")
    r = u("pb99", "visible", "clip", "raw")
    verdict("N5", (r < 0).sum() <= 2, f"clip/raw: {(r < 0).sum()} of {len(r)}: {listing(r)}")
    r = u("pb99", "visible", "log", "raw")
    verdict("N6", (r < 0).sum() >= 4, f"log/raw: {(r < 0).sum()} of {len(r)}: {listing(r)}")
    r = u("pb99", "visible", "log", "clip")
    verdict("N7", (r < 0).sum() >= 3, f"log/clip: {(r < 0).sum()} of {len(r)}: {listing(r)}")
    print("\nmedians over repeats, TabICLv2 at eight members:")
    for level in ("pb99", "pb999"):
        for cx in ("clean", "visible", "random"):
            for a in ("clip", "log"):
                print(f"  {level:5s} {cx:7s} {a:4s}/raw {listing(u(level, cx, a, 'raw'))}")
    print(f"  raw visible/clean 0.99: {listing(rise(d))}")
    return d


def target_transform(default8):
    half = parts("unit_error_confirm_yhalf_*.csv")
    none = parts("unit_error_confirm_ynone_*.csv")
    raw8 = parts("unit_error_confirm_raw8_TabPFN-V3_*.csv")
    if half is not None and default8 is not None:
        g = rise(half) - rise(default8)
        verdict("Z1", (g > 0).sum() >= 3, f"half - default: {(g > 0).sum()} of {len(g)} "
                f"larger; half {listing(rise(half))}; default {listing(rise(default8))}")
        g = clean_gap(half, default8)
        verdict("Z2", (g < 0).sum() >= 3, f"clean half/default: {(g < 0).sum()} of {len(g)}"
                                          f" lower: {listing(g)}")
        print(f"  share left out of the average: median {half.yj_broken.median():.4f}, "
              f"largest {half.yj_broken.max():.4f}")
    if none is not None and raw8 is not None:
        g = rise(none) - rise(raw8)
        verdict("Z3", (g < 0).sum() >= 3, f"none - default: {(g < 0).sum()} of {len(g)} "
                f"smaller; none {listing(rise(none))}; default {listing(rise(raw8))}")
        print(f"  clean none/default 0.99: {listing(clean_gap(none, raw8))}")


def conditional_cap():
    s, u = parts("legit_segment_cclip8_*.csv"), parts("unit_error_confirm_cclip8_*.csv")
    for m in FM:
        if s is not None and m in set(s.model):
            d = s[s.model == m]
            count("V1", seg_rel(d, "epb999_seg", 20.0, CLEAN, "cclip", "clip"), 14, f"{m}: ")
            t = d[(d.variant == "cclip") & (d.sd_shift_target == SHIFT)]
            for M in (1.0, 20.0):
                k = t[t.seg_scale == M].row_touched.astype(str) == "True"
                verdict("V2", k.sum() >= 18, f"{m}, M = {M:g}: {k.sum()} of {len(k)} lowered")
            if m == "TabPFN-V3":
                count("V3", seg_rel(d, "epb99_all", 1.0, SHIFT, "cclip", "raw"), 18, f"{m}: ")
    if u is not None:
        r = unit_rel(u, "pb99", "visible", "cclip", "clip")
        verdict("V4", (r.abs() <= 0.01).sum() >= 8, f"{(r.abs() <= 0.01).sum()} of {len(r)}"
                " within 1%: " + ", ".join(f"{a}/{b} {v:+.2%}" for (a, b), v in r.items()))


if __name__ == "__main__":
    segment()
    target_transform(unit())
    conditional_cap()
