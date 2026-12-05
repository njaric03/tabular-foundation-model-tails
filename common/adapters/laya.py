# -*- coding: utf-8 -*-
"""Laya adapter: the probability that a row's target exceeds a threshold.

Laya (`convaiinnovations/laya`, Apache 2.0) is a 421M ModernBERT decision model. It reads
text and answers typed questions; a yes/no question (`noul`) returns P(yes). It has no
numeric output, so it takes part only in `experiments/side/exceedance_laya.py`. Rows
reach it as text with their column names, from the raw frame rather than the integer
codes the other models see.

The English base checkpoint answers one row per question (512 tokens). The few-shot arm
puts labelled context rows into the state and needs the multilingual checkpoint, the only
one that reads up to 8192 tokens. Nothing is fine-tuned here. Laya lives in its own venv
(`python -m pip install laya`); the first call downloads the weights from Hugging Face.
"""
from __future__ import annotations

import numpy as np

from common import env

REPO = "convaiinnovations/laya"
SUBFOLDER = {"english": None, "multilingual": "multilingual"}

_agents: dict = {}


def load(checkpoint: str = "english"):
    """One checkpoint, loaded on the first call and reused after it."""
    if checkpoint in _agents:
        return _agents[checkpoint]
    import laya
    kw = dict(device=env.text("LAYA_DEVICE", "cpu"))
    if SUBFOLDER[checkpoint]:
        kw["subfolder"] = SUBFOLDER[checkpoint]
    _agents[checkpoint] = laya.load(REPO, **kw)
    return _agents[checkpoint]


def describe(row) -> str:
    """One row of a frame as `name: value` pairs; numbers without trailing zeros."""
    parts = []
    for k, v in row.items():
        if isinstance(v, (float, np.floating)):
            v = f"{v:g}"
        parts.append(f"{k}: {v}")
    return "; ".join(parts)


_answers: dict = {}


def p_yes(states, instructions: str, checkpoint: str, max_len: int | None = None):
    """(n,) P(yes) of one yes/no question asked of every state.

    Answers are kept for the process, so the platt arm does not ask again what zero_shot
    asked on the same test rows. Laya rounds P(yes) to four decimals.
    """
    agent = load(checkpoint)
    question = {"q": {"type": "noul", "instructions": instructions}}
    kw = {"max_len": max_len} if max_len else {}
    out = []
    for s in states:
        key = (checkpoint, max_len, instructions, s)
        if key not in _answers:
            _answers[key] = float(agent.predict(s, question, **kw)["answers"]["q"]["noul"])
        out.append(_answers[key])
    return np.array(out, dtype=float)


def platt(p_fit, o_fit, p_new):
    """A logistic map from logit(p) to the outcome, fitted on context rows only.

    With one class in `o_fit` there is nothing to fit, and the context rate is returned.
    """
    from sklearn.linear_model import LogisticRegression

    def logit(p):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    o_fit = np.asarray(o_fit, int)
    if o_fit.min() == o_fit.max():
        return np.full(len(p_new), float(o_fit.mean()))
    m = LogisticRegression(C=1e6).fit(logit(p_fit), o_fit)
    return m.predict_proba(logit(p_new))[:, 1]


def exceedance(text_tr, ytr, text_te, threshold: float, seed: int, arm: str = "zero_shot",
               instructions: str = "", target_name: str = "target", unit: str = "",
               n_calib: int = 1000, k_shot: int = 50):
    """(n_test,) P(y > threshold) from Laya, for one arm.

    zero_shot  the English checkpoint, one row per question
    platt      zero_shot recalibrated on `n_calib` context rows drawn with `seed`
    few_shot   the multilingual checkpoint; the state holds `k_shot` context rows,
               drawn with `seed`, each with its target, then the row in question
    """
    ytr = np.asarray(ytr, float)
    rng = np.random.default_rng(seed)
    if arm == "zero_shot":
        return p_yes(text_te, instructions, "english")
    if arm == "platt":
        idx = rng.choice(len(text_tr), min(n_calib, len(text_tr)), replace=False)
        p_cal = p_yes([text_tr[i] for i in idx], instructions, "english")
        return platt(p_cal, ytr[idx] > threshold, p_yes(text_te, instructions, "english"))
    if arm == "few_shot":
        idx = rng.choice(len(text_tr), min(k_shot, len(text_tr)), replace=False)
        shown = "\n".join(f"{text_tr[i]}; {target_name}: {ytr[i]:,.0f} {unit}".rstrip()
                          for i in idx)
        states = [f"Known cases:\n{shown}\n\nNew case:\n{t}" for t in text_te]
        return p_yes(states, instructions, "multilingual", max_len=8192)
    raise ValueError(f"unknown Laya arm {arm!r}: expected zero_shot, platt or few_shot")
