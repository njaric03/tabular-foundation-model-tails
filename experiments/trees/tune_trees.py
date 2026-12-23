# -*- coding: utf-8 -*-
"""Tune the tree controls once per setting of the synthetic generator.

The protocol is in `common/tuned.py`. Every trial goes to OUTPUT, one row each; trial -1 is
the model's fixed configuration on the same folds, kept for reference and never chosen.
When every trial is in, the best combination of each (model, setting) goes to
`tuned.PARAMS`, which the tuned models read. The trials run in parallel, one thread each,
and only the parent process writes.

    OMP_NUM_THREADS=1 MODELS=GBM-tuned python -u experiments/trees/tune_trees.py
"""
import concurrent.futures
import os
import time

import pandas as pd

from common import append, env, models, paths, quiet, tuned

quiet.silence()

MODELS = env.models("GBM-tuned")
OUTPUT = env.text("OUTPUT", "hiperparametri_pretraga.csv")

COLUMNS = (["model", "xi", "n_train", "trial"] + tuned.PARAM_COLUMNS
           + ["trees_kept", "cv_pinball99", "seconds"])
KEY = ["model", "xi", "n_train", "trial"]


def trial(cell):
    t0 = time.time()
    name, (xi, n), p = cell["model"], cell["setting"], cell["params"]
    loss, trees = tuned.score(tuned.base(name), p, xi, n)
    return dict(model=name, xi=tuned._label(xi), n_train=n, trial=cell["trial"], **(p or {}),
                trees_kept=trees or "", cv_pinball99=loss, seconds=round(time.time() - t0, 1))


def choose():
    """Write the best trial of every finished search, with the trees early stopping kept."""
    d = pd.read_csv(paths.result(OUTPUT), dtype={"xi": str})
    best = []
    for _, g in d.groupby(["model", "xi", "n_train"], sort=False):
        if len(g[g.trial >= 0]) < tuned.N_TRIALS:
            continue
        r = g[g.trial >= 0].sort_values(["cv_pinball99", "trial"]).iloc[0].copy()
        r["n_estimators"] = r.trees_kept
        fixed = g[g.trial < 0].cv_pinball99
        r["cv_pinball99_fixed"] = fixed.iloc[0] if len(fixed) else float("nan")
        best.append(r)
    f = pd.DataFrame(best)
    ints = ["n_train", "trial", "n_estimators", "max_depth", "min_samples_leaf"]
    f = f.astype({c: int for c in ints})
    append.replace(paths.result(OUTPUT).with_name(tuned.PARAMS),
                   f[KEY + tuned.PARAM_COLUMNS + ["cv_pinball99", "cv_pinball99_fixed"]])
    print(f.drop(columns=["seconds", "trees_kept"]).to_string(index=False))


def main():
    wrong = set(MODELS) - set(tuned.NAMES)
    if wrong:
        raise SystemExit(f"MODELS takes {tuned.NAMES}, not {sorted(wrong)}")
    done = append.done(OUTPUT, KEY)
    trials = list(enumerate(tuned.combinations()))
    cells = [dict(model=m, setting=s, trial=i, params=p) for m in MODELS for s in tuned.SETTINGS
             for i, p in ([(-1, None)] if tuned.base(m) in models.SUPPORTED else []) + trials]
    cells = [c for c in cells if append.key(
        dict(model=c["model"], xi=tuned._label(c["setting"][0]), n_train=c["setting"][1],
             trial=c["trial"]), KEY) not in done]
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        for f in concurrent.futures.as_completed([pool.submit(trial, c) for c in cells]):
            r = f.result()
            append.write(OUTPUT, r, COLUMNS)
            print(f"  {r['model']}  xi={r['xi']}  n={r['n_train']}  trial {r['trial']:>2}  "
                  f"pb99 {r['cv_pinball99']:.4f}  [{r['seconds']}s, total "
                  f"{time.time() - t0:.0f}s]", flush=True)
    choose()


if __name__ == "__main__":
    main()
