# -*- coding: utf-8 -*-
"""The rule that picks raw, the cap or the log from the context target, against always
taking one of them (24.12.2026).

`transforms.choose` reads the context target alone. The runs of `run/arm_choice.sh` are
`unit_error_confirm.py` with the arms raw, clip_200 and log, so every context has the loss
of each arm and the rule's loss is the loss of the arm it names. The contexts are drawn
again here from the script's own seeds, without a model, and the rule's choices are
written to `arm_choice_<part>_rule.csv`; for the test tables that file was written and
committed before their first fit.

A policy's loss on a table and a context is its mean pinball at 0.99 over the repeats. Two
policies are compared by the ratio of those means per table and by its geometric mean
over the tables; a table is one unit. The oracle takes the lowest of the three losses in
every repeat. It is chosen on the test rows, so it is a bound and not a method.

The runs on the GPU (`run/arm_choice.sh gpu`) use the test tables and the same choices; a
configuration is a model with its number of members, written `TabPFN-V3 x8`.

    python -m analysis.arm_choice rule pilot|test     the choices, no model
    python -m analysis.arm_choice pilot|test          the comparison and the verdicts
    python -m analysis.arm_choice gpu                 the same for the runs on the GPU
"""
import sys

import numpy as np
import pandas as pd

from common import datasets, paths, tables, transforms

PILOT = ["bank8FM", "218_house_8L", "avocado_sales", "elevators", "medical_charges",
         "visualizing_soil", "SGEMM_GPU_kernel_performance", "CPS1988"]
TEST = ["black_friday", "564_fried", "Parkinsons_Telemonitoring", "year", "BNG(stock)",
        "colleges", "superconduct", "IEEE80211aa-GATS", "dataset_sales", "MiamiHousing2016",
        "Bike_Sharing_Demand", "sulfur", "fifa", "227_cpu_small", "abalone", "503_wind",
        "SAT11-HAND-runtime-regression", "1199_BNG_echoMonths", "house_sales",
        "1193_BNG_lowbwt", "particulate-matter-ukair-2017", "houses", "NASA_PHM2008",
        "kin8nm", "BIAS_CORRECTION"]
PARTS = {"pilot": (PILOT, 5), "test": (TEST, 10)}
CONTEXTS = ("clean", "visible", "random")
POLICIES = ("raw", "clip", "log", "rule", "oracle")
DIR = paths.ROOT / "results" / "h3_repair"


def rule_file(part):
    return DIR / f"arm_choice_{part}_rule.csv"


def write_rule(part):
    """The rule's choice in every context of the part, from the draws of the run."""
    from experiments.h3_repair import unit_error_confirm as run
    names, repeats = PARTS[part]
    rows = []
    for name in names:
        _, y = datasets.load(name, positive_only=True)
        for r, (idx, vis, rnd, _) in enumerate(run.draws(y)[:repeats]):
            clean = y[idx[:run.N_FIT]]
            for context, row in zip(CONTEXTS, (-1, vis, rnd)):
                if context != "clean" and row < 0:
                    continue
                yc = clean.copy()
                if row >= 0:
                    yc[row] *= run.FACTOR
                cap = np.median(yc) + transforms.CHOOSE_C * transforms.robust_sd(yc)
                rows.append(dict(dataset=name, repeat=r, context=context,
                                 weight=round(transforms.upper_tail_weight(yc), 4),
                                 n_above=int((yc > cap).sum()),
                                 choice=transforms.choose(yc)))
        print(f"  {name}: {rows[-1]['weight']:.2f}", flush=True)
    pd.DataFrame(rows).to_csv(rule_file(part), index=False, lineterminator="\n")
    print(f"-> {rule_file(part)}")


def losses(part, level="pb99"):
    """One row per model, table, repeat and context with the loss of every policy."""
    gpu = part == "gpu"
    part = "test" if gpu else part
    files = sorted(DIR.glob("arm_choice_test_*_gpu_fp32.csv" if gpu
                            else f"arm_choice_{part}_[0-9]*.csv"))
    d = tables.ok_rows(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    if gpu:
        d["model"] = d.model + " x" + d.n_est.astype(str)
    w = d.pivot_table(index=["model", "dataset", "repeat", "context"], columns="arm",
                      values=level).dropna().reset_index()
    w = w.merge(pd.read_csv(rule_file(part)), on=["dataset", "repeat", "context"])
    w["rule"] = [row[row["choice"]] for _, row in w.iterrows()]
    w["oracle"] = w[["raw", "clip", "log"]].min(axis=1)
    return w


def ratios(w, model, a, b):
    """Per table and context, the mean loss of policy a over that of policy b."""
    m = w[w.model == model].groupby(["dataset", "context"])[list(POLICIES)].mean()
    return (m[a] / m[b]).unstack("context")[list(CONTEXTS)]


def geo(r):
    return np.exp(np.log(r).mean())


def verdict(name, holds, detail):
    print(f"{name:3s} {'holds' if holds else 'FAILS'}: {detail}")


def differing(w, model):
    """Tables where the rule does not name the log in most clean contexts."""
    c = w[(w.model == model) & (w.context == "clean")]
    share = (c.choice != "log").groupby(c.dataset).mean()
    return list(share[share > 0.5].index)


def report(part):
    w = losses(part)
    pd.set_option("display.width", 200)
    for model in sorted(w.model.unique()):
        n = w[w.model == model].dataset.nunique()
        print(f"\n=== {model}, {n} tables, mean pinball at 0.99 ===")
        c = w[w.model == model]
        print("choices:", c.groupby("context").choice.value_counts().unstack(fill_value=0)
              .loc[list(CONTEXTS)].to_dict("index"))
        g = pd.DataFrame({f"{a}/{b}": geo(ratios(w, model, a, b)) - 1
                          for a, b in (("clip", "raw"), ("log", "raw"), ("rule", "raw"),
                                       ("oracle", "raw"), ("rule", "log"), ("rule", "clip"))})
        print("geometric mean over tables, minus one:")
        print(g.map("{:+.1%}".format).to_string())
        worst = pd.DataFrame({f"{a}/raw": ratios(w, model, a, "raw").max() - 1
                              for a in ("clip", "log", "rule")})
        print("worst table against raw:")
        print(worst.map("{:+.1%}".format).to_string())
        diff = differing(w, model)
        print(f"tables where the rule leaves the log ({len(diff)}), rule/log minus one:")
        print(ratios(w, model, "rule", "log").loc[diff].sub(1).map("{:+.1%}".format)
              .to_string())
    if part == "test":
        verdicts(w)
    if part == "gpu":
        verdicts_gpu(w)


def verdicts(w):
    print("\n=== verdicts ===")
    m = "TabICLv2"
    diff = differing(w, m)
    rl, rr, rc = (ratios(w, m, "rule", b) for b in ("log", "raw", "clip"))
    lr = ratios(w, m, "log", "raw")
    verdict("T1", len(diff) >= 5, f"the rule leaves the log on {len(diff)} of {len(rl)} tables")
    d = rl.loc[diff, "clean"]
    verdict("T2", len(diff) > 0 and d.max() <= 1.05 and d.min() < 0.9,
            f"clean, rule/log on those tables from {d.min() - 1:+.1%} to {d.max() - 1:+.1%}")
    g = geo(rl)
    verdict("T3", g.clean < 1 and g.visible < 1,
            f"rule/log clean {g.clean - 1:+.1%}, visible {g.visible - 1:+.1%}, "
            f"random {g.random - 1:+.1%}")
    g = geo(rr)
    verdict("T4", (g < 1).all(), "rule/raw " + ", ".join(f"{k} {v - 1:+.1%}"
                                                         for k, v in g.items()))
    g = geo(rc)
    verdict("T5", (g < 1).all(), "rule/clip " + ", ".join(f"{k} {v - 1:+.1%}"
                                                          for k, v in g.items()))
    verdict("T6", rr.clean.max() < lr.clean.max() and int((rr.clean > 1.05).sum()) <= 2,
            f"clean, worst rule/raw {rr.clean.max() - 1:+.1%} against log/raw "
            f"{lr.clean.max() - 1:+.1%}; rule above +5% on {int((rr.clean > 1.05).sum())}")
    g = geo(ratios(w, "GBM", "rule", "log"))
    verdict("G1", abs(g.clean - 1) <= 0.02, f"GBM clean rule/log {g.clean - 1:+.1%}")
    verdict("G2", g.visible > 1, f"GBM visible rule/log {g.visible - 1:+.1%}")


def verdicts_gpu(w):
    """F1 to F5 for the TabPFN configurations and I1 for TabICLv2 at eight members; a
    configuration that was not run is skipped."""
    print("\n=== verdicts ===")
    have = set(w.model.unique())
    pfn = [m for m in ("TabPFN-V3 x1", "TabPFN-V3 x8", "TabPFN-v3.5 x1", "TabPFN-v3.5 x8")
           if m in have]
    rise = {}
    for m in pfn:
        rl, rr, rc = (geo(ratios(w, m, "rule", b)) for b in ("log", "raw", "clip"))
        n = len(ratios(w, m, "rule", "raw"))
        verdict("F1", rl.clean < 1 and rl.visible < 1,
                f"{m}, {n} tables: rule/log clean {rl.clean - 1:+.1%}, "
                f"visible {rl.visible - 1:+.1%}")
        verdict("F2", abs(rr.clean - 1) <= 0.01 and rr.visible < 1 and rr.random < 1,
                f"{m}: rule/raw " + ", ".join(f"{k} {v - 1:+.1%}" for k, v in rr.items()))
        verdict("F3", rc.visible >= 0.99, f"{m}: rule/clip visible {rc.visible - 1:+.1%}")
        worst = [ratios(w, m, a, "raw").clean.max() for a in ("rule", "log")]
        verdict("F4", worst[0] < worst[1],
                f"{m}: clean, worst rule/raw {worst[0] - 1:+.1%}, log/raw {worst[1] - 1:+.1%}")
        r = w[w.model == m].groupby(["dataset", "context"]).raw.mean().unstack("context")
        rise[m] = geo(r.visible / r.clean)
    if {"TabPFN-V3 x1", "TabPFN-v3.5 x8"} <= set(rise):
        a, b = rise["TabPFN-v3.5 x8"], rise["TabPFN-V3 x1"]
        verdict("F5", a < b, f"raw visible/clean: TabPFN-v3.5 x8 {a - 1:+.1%}, "
                             f"TabPFN-V3 x1 {b - 1:+.1%}")
    if "TabICLv2 x8" in have:
        rl, rc = (geo(ratios(w, "TabICLv2 x8", "rule", b)) for b in ("log", "clip"))
        verdict("I1", rl.clean < 1 and rl.visible < 1 and rc.visible > 1,
                f"TabICLv2 x8: rule/log clean {rl.clean - 1:+.1%}, visible "
                f"{rl.visible - 1:+.1%}; rule/clip visible {rc.visible - 1:+.1%}")


if __name__ == "__main__":
    if sys.argv[1] == "rule":
        write_rule(sys.argv[2])
    else:
        report(sys.argv[1])
