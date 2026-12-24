# -*- coding: utf-8 -*-
"""Tune the tree controls once per setting of the generator, or once per real table.

The protocol is in `common/tuned.py`. Every trial goes to OUTPUT, one row each; trial -1 is
the model's fixed configuration on the same folds, kept for reference and never chosen.
When every trial is in, the best combination of each (model, setting) goes to
`tuned.PARAMS`, which the tuned models read. DATASETS names real tables, or `all`, whose
parameters go to `tuned.REAL_PARAMS`; a table that does not load is reported and left out.
The trials run in parallel, one thread each, and only the parent process writes.

    OMP_NUM_THREADS=1 MODELS=GBM-tuned python -u experiments/trees/tune_trees.py
    OMP_NUM_THREADS=1 MODELS=GBM-tuned DATASETS=all python -u experiments/trees/tune_trees.py
"""
import concurrent.futures
import os
import time

import pandas as pd

from common import append, env, models, paths, quiet, runner, tuned

quiet.silence()

MODELS = env.models("GBM-tuned")
DATASETS = env.names("DATASETS", "")
if DATASETS == ["all"]:
    DATASETS = tuned.DATASETS
OUTPUT = env.text("OUTPUT", "hiperparametri_stvarni_pretraga.csv" if DATASETS
                  else "hiperparametri_pretraga.csv")
PARAMS = tuned.REAL_PARAMS if DATASETS else tuned.PARAMS

SETTING = ["dataset"] if DATASETS else ["xi", "n_train"]
KEY = ["model"] + SETTING + ["trial"]
COLUMNS = (KEY + tuned.PARAM_COLUMNS
           + ["trees_kept", "cv_pinball99", "seconds"])


def settings():
    """(the setting's columns, its context) for every setting that is asked for."""
    if not DATASETS:
        for xi, n in tuned.SETTINGS:
            data = tuned.context(xi, n)
            yield dict(xi=tuned._label(xi), n_train=n), (data.X, data.y)
    for name in DATASETS:
        try:
            yield dict(dataset=name), tuned.real_context(name)
        except Exception as e:
            print(f"  {name}: skipped, {runner.reason(e)}", flush=True)


def trial(cell):
    t0 = time.time()
    p = cell["_params"]
    loss, trees = tuned.score(tuned.base(cell["model"]), p, *cell["_context"])
    return dict({k: cell[k] for k in KEY}, **(p or {}),
                trees_kept=trees or "", cv_pinball99=loss, seconds=round(time.time() - t0, 1))


def choose():
    """Write the best trial of every finished search, with the trees early stopping kept."""
    d = pd.read_csv(paths.result(OUTPUT), dtype={"xi": str})
    best = []
    for _, g in d.groupby(["model"] + SETTING, sort=False):
        if len(g[g.trial >= 0]) < tuned.N_TRIALS:
            continue
        r = g[g.trial >= 0].sort_values(["cv_pinball99", "trial"]).iloc[0].copy()
        r["n_estimators"] = r.trees_kept
        fixed = g[g.trial < 0].cv_pinball99
        r["cv_pinball99_fixed"] = fixed.iloc[0] if len(fixed) else float("nan")
        best.append(r)
    if not best:
        return
    f = pd.DataFrame(best)
    ints = ["n_train", "trial", "n_estimators", "max_depth", "min_samples_leaf"]
    f = f.astype({c: int for c in ints if c in f})
    append.replace(paths.result(OUTPUT).with_name(PARAMS),
                   f[KEY + tuned.PARAM_COLUMNS + ["cv_pinball99", "cv_pinball99_fixed"]])
    print(f.drop(columns=["seconds", "trees_kept"]).to_string(index=False))


def main():
    wrong = set(MODELS) - set(tuned.NAMES)
    if wrong:
        raise SystemExit(f"MODELS takes {tuned.NAMES}, not {sorted(wrong)}")
    done = append.done(OUTPUT, KEY)
    trials = list(enumerate(tuned.combinations()))
    cells = [dict(s, model=m, trial=i, _context=context, _params=p)
             for s, context in settings() for m in MODELS
             for i, p in ([(-1, None)] if tuned.base(m) in models.SUPPORTED else []) + trials]
    cells = [c for c in cells if append.key(c, KEY) not in done]
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(os.cpu_count()) as pool:
        for f in concurrent.futures.as_completed([pool.submit(trial, c) for c in cells]):
            r = f.result()
            append.write(OUTPUT, r, COLUMNS)
            setting = "  ".join(f"{k}={r[k]}" for k in SETTING)
            print(f"  {r['model']}  {setting}  trial {r['trial']:>2}  "
                  f"pb99 {r['cv_pinball99']:.4f}  [{r['seconds']}s, total "
                  f"{time.time() - t0:.0f}s]", flush=True)
    choose()


if __name__ == "__main__":
    main()
