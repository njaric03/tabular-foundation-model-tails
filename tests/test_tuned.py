# -*- coding: utf-8 -*-
"""The tuned tree controls: one frozen parameter set per setting, never a silent default."""
import numpy as np
import pandas as pd
import pytest

from common import models, tuned


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(tuned, "_setting", None)
    tuned._table.cache_clear()
    yield
    tuned._table.cache_clear()


def params_file(path, monkeypatch, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    monkeypatch.setattr(tuned, "PARAMS", str(path))


ROW = dict(model="GBM-tuned", xi="0.7", n_train=200, n_estimators=20, max_depth=2,
           learning_rate=0.1, min_samples_leaf=5, subsample=0.8)


def test_every_tuned_name_is_a_canonical_model():
    assert models.parse_list(",".join(tuned.NAMES)) == tuned.NAMES


def test_a_tuned_model_without_a_setting_raises():
    with pytest.raises(RuntimeError):
        tuned.frozen("GBM-tuned")


def test_the_parameters_follow_the_setting(tmp_path, monkeypatch):
    params_file(tmp_path / "p.csv", monkeypatch,
                [ROW, dict(ROW, xi="xi(x)", max_depth=5)])
    tuned.use(xi=0.7, n_train=200)
    assert tuned.frozen("GBM-tuned")["max_depth"] == 2
    tuned.use(xi="xi(x)", n_train=200)
    assert tuned.frozen("GBM-tuned")["max_depth"] == 5
    tuned.use(xi=0.9, n_train=200)
    with pytest.raises(KeyError):
        tuned.frozen("GBM-tuned")


def test_a_real_table_reads_its_own_file(tmp_path, monkeypatch):
    params_file(tmp_path / "p.csv", monkeypatch, [ROW])
    real = {k: v for k, v in ROW.items() if k not in ("xi", "n_train")}
    pd.DataFrame([dict(real, dataset="diamonds", max_depth=7)]).to_csv(tmp_path / "r.csv",
                                                                       index=False)
    monkeypatch.setattr(tuned, "REAL_PARAMS", str(tmp_path / "r.csv"))
    tuned.use(dataset="diamonds")
    assert tuned.frozen("GBM-tuned")["max_depth"] == 7
    tuned.use(dataset="houses")
    with pytest.raises(KeyError):
        tuned.frozen("GBM-tuned")
    tuned.use(xi=0.7, n_train=200)
    assert tuned.frozen("GBM-tuned")["max_depth"] == 2


def test_a_setting_is_the_generator_or_a_table_and_never_both():
    for bad in (dict(), dict(xi=0.7), dict(xi=0.7, n_train=200, dataset="diamonds")):
        with pytest.raises(ValueError):
            tuned.use(**bad)


def test_two_rows_for_one_setting_are_refused(tmp_path, monkeypatch):
    params_file(tmp_path / "p.csv", monkeypatch, [ROW, dict(ROW, max_depth=3)])
    tuned.use(xi=0.7, n_train=200)
    with pytest.raises(ValueError):
        tuned.frozen("GBM-tuned")


def test_the_combinations_are_fixed_and_inside_the_space():
    c = tuned.combinations()
    assert c == tuned.combinations() and len(c) == tuned.N_TRIALS
    d = pd.DataFrame(c)
    for name, lo, hi in [("n_estimators", 100, 1000), ("max_depth", 2, 8),
                         ("learning_rate", 0.01, 0.3), ("min_samples_leaf", 1, 100),
                         ("subsample", 0.6, 1.0)]:
        assert d[name].between(lo, hi).all(), name
    assert set(d.max_depth) == set(range(2, 9))


def test_every_row_is_validated_once_and_never_fitted_in_its_own_fold():
    parts = tuned.folds(100)
    assert sorted(np.concatenate([v for _, v in parts])) == list(range(100))
    assert all(not set(a) & set(v) and len(a) + len(v) == 100 for a, v in parts)


def test_early_stopping_keeps_the_best_step_within_the_patience(monkeypatch):
    monkeypatch.setattr(tuned, "PATIENCE", 2)
    assert tuned._stop([3, 2, 1, 5, 5, 0]) == 3
    assert tuned._stop([3, 2, 1, 5, 0]) == 5


@pytest.mark.parametrize("b, package", [("GBM", "sklearn"), ("XGB", "xgboost"),
                                        ("CB", "catboost"), ("LGBM", "lightgbm")])
def test_each_library_fits_and_scores(b, package):
    pytest.importorskip(package)
    p = dict(n_estimators=30, max_depth=3, learning_rate=0.1, min_samples_leaf=5,
             subsample=0.8)
    data = tuned.context(0.7, 200)
    q = tuned.quantiles(b, data.X, data.y, data.X[:20], 0, [0.5, 0.9, 0.99], p)
    assert q.shape == (20, 3) and np.isfinite(q).all()
    assert np.median(q[:, 2]) > np.median(q[:, 0])
    a, v = tuned.folds(200)[0]
    q99, n = tuned.fold_prediction(b, p, data.X[a], data.y[a], data.X[v], data.y[v])
    assert q99.shape == v.shape and 1 <= n <= 30
    if b in models.SUPPORTED:
        assert np.isfinite(tuned.score(b, None, data.X, data.y)[0])
