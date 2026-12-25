# -*- coding: utf-8 -*-
"""Verdicts of predictions V1 to V6 of 25.12.2026: choosing the arm by cross-validation
inside the context, against the fixed arms and the rule of `transforms.choose`.

The tables, contexts, units and stored losses are those of `analysis/arm_choice.py`; the
choices come from the outputs of `run/arm_validation.sh`. Written before any of its runs.

    python -m analysis.arm_validation
"""
import pandas as pd

from analysis import arm_choice
from analysis.confirm_ensemble_log import verdict
from common import tables

KEY = ["model", "dataset", "repeat", "context"]
POLICIES = ["raw", "clip", "log", "rule", "cv95", "cv99", "oracle"]


def losses(level="pb99"):
    w = arm_choice.losses("test", level)
    files = sorted(arm_choice.DIR.glob("arm_validation_test_*.csv"))
    c = tables.ok_rows(pd.concat([pd.read_csv(f) for f in files], ignore_index=True))
    w = w.merge(c[KEY + ["choice95", "choice99"]], on=KEY)
    for t in ("95", "99"):
        w[f"cv{t}"] = [r[r[f"choice{t}"]] for _, r in w.iterrows()]
    return w


def ratio(w, a, b):
    m = w.groupby(["dataset", "context"])[POLICIES].mean()
    return (m[a] / m[b]).unstack("context")[list(arm_choice.CONTEXTS)]


def main():
    pd.set_option("display.width", 200)
    for level in ("pb99", "pb999"):
        full = losses(level)
        for model, w in full.groupby("model"):
            print(f"\n=== {model}, {w.dataset.nunique()} tables, {level} ===")
            if level == "pb99":
                print("choices at 0.99:", w.groupby("context").choice99.value_counts()
                      .unstack(fill_value=0).to_dict("index"))
            g = pd.DataFrame({f"{a}/{b}": arm_choice.geo(ratio(w, a, b)) - 1 for a, b in (
                ("cv99", "raw"), ("cv99", "clip"), ("cv99", "log"), ("cv99", "rule"),
                ("cv95", "cv99"), ("rule", "raw"), ("oracle", "raw"))})
            print(g.map("{:+.1%}".format).to_string())
            print("worst table against raw, cv99:",
                  (ratio(w, "cv99", "raw").max() - 1).map("{:+.1%}".format).to_dict())
    full = losses()
    print("\n=== verdicts, 0.99 ===")

    def say(name, holds, g):
        verdict(name, holds, ", ".join(f"{k} {v - 1:+.1%}" for k, v in g.items()))

    w = full[full.model == "TabICLv2"]
    if len(w):
        g = {b: arm_choice.geo(ratio(w, "cv99", b)) for b in ("raw", "log", "rule", "clip")}
        say("V1", (g["raw"] < 1).all(), g["raw"])
        say("V2", g["log"].clean < 1 and g["log"].visible < 1, g["log"])
        say("V3", g["rule"].visible < 1 and abs(g["rule"].clean - 1) <= 0.01, g["rule"])
        say("V4", g["clip"].visible >= 0.99, g["clip"])
        h = arm_choice.geo(ratio(w, "cv95", "cv99"))
        say("V5", abs(h.clean - 1) <= 0.01, h)
    w = full[full.model == "GBM"]
    if len(w):
        g = arm_choice.geo(ratio(w, "cv99", "rule"))
        say("V6", g.visible < 1 and g.random < 1, g)


if __name__ == "__main__":
    main()
