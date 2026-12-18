# -*- coding: utf-8 -*-
"""Exceeding a threshold: Laya against the predictive distributions of TabPFN and TabICL.

On 2.11.2026 the mentor asked whether a System One model, an open one such as Laya,
belongs in the comparison. Such a model has no numeric output: it answers a yes/no
question with a probability. The one tail question it can be asked is "is the target
above t?", and a model with a predictive distribution answers the same question as
1 - F(t). This script puts both on that question, with t a level of the context target.

For each dataset, seed and level, on N_FIT context rows and N_TEST test rows:

    t    the LEVELS quantile of the context target; 0.9 and 0.99 give base rates of
         10% and 1%
    p    P(y > t) per test row, from
           TabPFN-V3, TabICLv2   1 - F(t), F read from a 999-level quantile grid
           GBM                   a classifier on the indicator, fitted to the context
           Laya zero_shot        the English base checkpoint, one row per question
           Laya platt            zero_shot mapped by a logistic fit on N_CALIB context
                                 rows; the weights are not touched
           Laya few_shot         the multilingual checkpoint with K_SHOT labelled context
                                 rows in the state; slow, so asked for through VARIANTS
    score  Brier score, its skill against the context base rate, log loss and AUC

Laya reads the raw columns as text with their names; the other models read the integer
codes of `datasets.prepare`. Both views come from one row order, checked on the target.
Five seeds on one table are one unit (rule 6), so the seeds describe spread, not evidence.

Predictions, written on 2.11.2026 before any run, drafted with Claude; to be changed
before the first run, not after it:

  1. Laya zero_shot: AUC between 0.45 and 0.58 at both levels and Brier skill below 0.
     Its model card puts zero-shot accuracy below the majority class and calls the
     checkpoint over-confident.
  2. Laya platt: Brier skill within +-0.01 of 0. A monotone map cannot move the AUC.
  3. Laya few_shot: AUC below 0.60.
  4. TabPFN-V3 and TabICLv2: AUC above Laya zero_shot at both levels and Brier skill of
     at least 0 at 0.9. At 0.99 the skill is within +-0.02 of 0, with about ten context
     rows above t.
  5. GBM: Brier skill at 0.9 not above the better of the two foundation models.

Outcome, 2.11.2026, five seeds at N_FIT = N_TEST = 1000 (`exceedance_tfm.csv`,
`exceedance_laya.csv`). Median over seeds, Brier skill / AUC:

                    level 0.9          level 0.99
    TabPFN-V3       -0.003 / 0.590     -0.001 / 0.569
    TabICLv2        -0.005 / 0.568     -0.034 / 0.528
    GBM             -0.128 / 0.529     -0.066 / 0.423
    Laya zero_shot  -0.210 / 0.445     -3.324 / 0.459
    Laya platt      +0.002 / 0.555     -0.004 / 0.459

  1. Holds for the skill, fails narrowly for the AUC at 0.9: 0.407 to 0.448, below 0.5
     in all five seeds. Laya's mean P(yes) is 0.16 to 0.21 at t near 3,000 EUR and 0.13
     to 0.25 at t of 11,500 to 30,000 EUR, so the amount in the question barely moves
     the answer.
  2. Holds, every seed within 0.005 of 0. The second sentence was wrong: the logistic
     fit may take a negative slope, and at 0.9 it did in every seed, so there platt's AUC
     is 1 minus zero_shot's. Recalibrated, Laya says the base rate.
  3. Not run.
  4. Holds for the AUC, fails for the skill: both are just below 0 at 0.9, and TabICLv2
     is at -0.034 at 0.99. No model is clearly above the base rate on this table.
  5. Holds.

One table, so the seeds are one unit; at 0.99 each AUC rests on about ten test rows
above t.

Laya lives in its own venv, so each group of models writes its own file (rule 1):

    MODELS=TabPFN-V3,TabICLv2,GBM OUTPUT=exceedance_tfm.csv \
      .venvs/tfm/Scripts/python -u experiments/side/exceedance_laya.py
    MODELS=Laya OUTPUT=exceedance_laya.csv \
      .venvs/laya/Scripts/python -u experiments/side/exceedance_laya.py
    MODELS=Laya VARIANTS=few_shot K_SHOT=50 OUTPUT=exceedance_laya_few.csv \
      .venvs/laya/Scripts/python -u experiments/side/exceedance_laya.py
"""
import time

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import append, datasets, env, models, paths, quiet, tables
from common.adapters import laya as laya_text

quiet.silence()

DATASETS = env.names("DATASETS", "freMTPL2sev")
MODELS = env.models("TabPFN-V3,TabICLv2,GBM")
SEEDS = env.seeds(env.integer("SEEDS", 5))
LEVELS = env.floats("LEVELS", [0.9, 0.99])
N_FIT = env.integer("N_FIT", 1000)
N_TEST = env.integer("N_TEST", 1000)
N_EST = env.integer("N_EST", 1)
N_CALIB = env.integer("N_CALIB", 1000)
K_SHOT = env.integer("K_SHOT", 50)
VARIANTS = env.names("VARIANTS", "zero_shot,platt")
OUTPUT = env.text("OUTPUT", "exceedance_laya.csv")

# The yes/no question for each dataset, its target in words and its unit.
QUESTIONS = {
    "freMTPL2sev": ("Is the total claim amount of this motor insurance policy above "
                    "{t:,.0f} EUR?", "claim amount", "EUR"),
}

COLUMNS = ["dataset", "model", "arm", "seed", "level", "n_est", "n_fit", "n_test",
           "n_calib", "k_shot", "threshold", "n_pos", "base_rate", "mean_p", "brier",
           "brier_ref", "bss", "logloss", "auc", "seconds", "reason"]
KEY = ["dataset", "model", "arm", "seed", "level", "n_est", "n_fit", "n_test",
       "n_calib", "k_shot"]


def arms(model):
    """The arms of one model; every key column carries a value (rule 2)."""
    if model == "Laya":
        return VARIANTS
    return ["classifier"] if model == "GBM" else ["distribution"]


def score(p, o, p_ref):
    p, o = np.asarray(p, float), np.asarray(o, int)
    brier = float(np.mean((p - o) ** 2))
    ref = float(np.mean((p_ref - o) ** 2))
    pc = np.clip(p, 1e-4, 1 - 1e-4)
    return dict(n_pos=int(o.sum()), base_rate=p_ref, mean_p=float(p.mean()),
                brier=brier, brier_ref=ref, bss=1 - brier / ref if ref > 0 else np.nan,
                logloss=float(-np.mean(o * np.log(pc) + (1 - o) * np.log(1 - pc))),
                auc=float(roc_auc_score(o, p)) if 0 < o.sum() < len(o) else np.nan)


def main():
    t0 = time.time()
    done = append.done(OUTPUT, KEY)
    if done:
        print(f"resuming, {len(done)} cells already measured", flush=True)
    for name in DATASETS:
        X, y = datasets.load(name)
        text = None
        if "Laya" in MODELS:
            raw, y_raw = datasets.frame(name)
            if not np.array_equal(y_raw, y):
                raise RuntimeError(f"{name}: the raw frame and the coded table differ")
            text = np.array([laya_text.describe(r) for _, r in raw.iterrows()], dtype=object)
        question, target_name, unit = QUESTIONS[name]
        rows = np.flatnonzero(np.isfinite(y) & (y > 0))

        for seed in SEEDS:
            idx = np.random.default_rng(seed).choice(rows, N_FIT + N_TEST, replace=False)
            fit, te = idx[:N_FIT], idx[N_FIT:]
            for level in LEVELS:
                t = float(np.quantile(y[fit], level))
                o = (y[te] > t).astype(int)
                p_ref = float((y[fit] > t).mean())
                for model in MODELS:
                    for arm in arms(model):
                        k = dict(dataset=name, model=model, arm=arm, seed=seed, level=level,
                                 n_est=N_EST, n_fit=N_FIT, n_test=N_TEST,
                                 n_calib=N_CALIB if arm == "platt" else 0,
                                 k_shot=K_SHOT if arm == "few_shot" else 0)
                        if append.key(k, KEY) in done:
                            continue
                        t1 = time.time()
                        if model == "Laya":
                            kw = dict(arm=arm, instructions=question.format(t=t),
                                      target_name=target_name, unit=unit,
                                      n_calib=N_CALIB, k_shot=K_SHOT)
                            Xa, Xb = list(text[fit]), list(text[te])
                        else:
                            kw, Xa, Xb = {}, X[fit], X[te]
                        row = dict(k, threshold=t)
                        try:
                            p = models.exceedance(model, Xa, y[fit], Xb, t, seed=seed,
                                                  n_est=N_EST, **kw)
                            row.update(score(p, o, p_ref), reason="")
                        except Exception as e:
                            row["reason"] = f"{type(e).__name__}: {e}"[:110]
                        row["seconds"] = round(time.time() - t1, 1)
                        append.write(OUTPUT, row, COLUMNS)
                        print(f"  {name[:14]:14s} {model:10s} {arm:12s} seed={seed} "
                              f"level={level:g}  " + (row["reason"] or
                              f"bss={row['bss']:+.3f} auc={row['auc']:.3f} "
                              f"mean_p={row['mean_p']:.3f} (base {p_ref:.3f})")
                              + f"  [{row['seconds']}s]", flush=True)
    report()
    print(f"\ntotal {time.time() - t0:.0f}s -> {OUTPUT}")


def report():
    """Median over seeds of every exceedance file next to OUTPUT."""
    out = paths.result(OUTPUT)
    files = sorted(set(out.parent.glob("exceedance_*.csv")) | ({out} if out.exists() else set()))
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else None
    if d is None or d.empty:
        return
    d = tables.ok_rows(d)
    for col in ("bss", "auc"):
        print(f"\n=== {col}, median over seeds ===")
        print(d.pivot_table(index=["dataset", "n_fit", "model", "arm"], columns="level",
                            values=col,
                            aggfunc="median").round(3).to_string())


if __name__ == "__main__":
    main()
