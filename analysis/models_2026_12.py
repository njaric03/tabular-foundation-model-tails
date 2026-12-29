# -*- coding: utf-8 -*-
"""The models TabArena added by November 2026, measured 6 and 7.12.2026.

Kumo-Tabular, TabAbax and Causilo 1.5 went through the measurements of
`run/new_models.sh` at one member, Kumo-Tabular and TabAbax also through the dose curve at
one and eight members, and TabPFN-4 through the dose curve only, at eight members over
Prior Labs' API (`run/models_2612.sh`). Xiaomi-TabLDM, on TabArena since September and
missed in that pass, was added 17.12.2026 and went through the same steps as Kumo-Tabular,
on the GPU (RTX 2060) in float32 where every other model ran on the CPU; its bfloat16
default moved Q(0.999) by up to 37% against the CPU. No prediction was recorded for any
of them, so every count here is descriptive. The aggregation is that of `analysis/models_2026_09.ipynb`
and `analysis/dose_ensemble.py`; LimiX-2, Causilo 1.0 and the main models stand beside the
new ones for comparison, each from its own stored file.

Prints the tables and writes the body of the appendix table to
thesis/figures/tabela_c_modeli_2612.tex with its values in tabela_c_modeli_2612.csv
(not tracked, as every derived table of the thesis).

    python -m analysis.models_2026_12
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.dose_ensemble import arm, generator_law, rise, wide
from common import paths, stats, tables

ROOT = Path(__file__).resolve().parents[1]
# File tag of run/new_models.sh -> model name, the September models first.
TAGS = {"causilo": "Causilo", "limix2": "LimiX-2", "tabpfn35": "TabPFN-v3.5",
        "kumo": "Kumo-Tabular", "tababax": "TabAbax", "causilo15": "Causilo-1.5",
        "tabldm": "Xiaomi-TabLDM"}
# TabPFN-4 last: it has the dose curve only, so the other measurements take DECEMBER[:-1].
DECEMBER = ["Kumo-Tabular", "TabAbax", "Causilo-1.5", "Xiaomi-TabLDM", "TabPFN-4"]
DOSE = {("TabPFN-V3", 1): "clip_context_dose_v3_nest1.csv",
        ("TabPFN-V3", 8): "clip_context_dose_v3_nest8.csv",
        ("TabPFN-v3.5", 1): "clip_context_dose_tabpfn35_nest1_fp32.csv",
        ("TabPFN-v3.5", 8): "clip_context_dose_tabpfn35_nest8_fp32.csv",
        ("Kumo-Tabular", 1): "clip_context_dose_kumo_nest1.csv",
        ("Kumo-Tabular", 8): "clip_context_dose_kumo_nest8.csv",
        ("TabAbax", 1): "clip_context_dose_tababax_nest1.csv",
        ("TabAbax", 8): "clip_context_dose_tababax_nest8.csv",
        ("Xiaomi-TabLDM", 1): "clip_context_dose_tabldm_nest1.csv",
        ("Xiaomi-TabLDM", 8): "clip_context_dose_tabldm_nest8.csv",
        ("TabPFN-4", 8): "clip_context_dose_tabpfn4_nest8.csv"}
# Rows of the appendix table: the new models, then Causilo 1.0 of September for comparison.
# LimiX-2 left the thesis on 19.12.2026.
ROWS = [("Kumo-Tabular", "Kumo-Tabular"), ("TabAbax", "TabAbax"),
        ("Causilo-1.5", "Causilo 1.5"), ("Xiaomi-TabLDM", "Xiaomi-TabLDM"),
        ("TabPFN-4", "TabPFN-4 (API)"),
        ("Causilo", "Causilo 1.0")]

# Measured on MEPS before its correction of 1.10.2026 (other sd shifts than every later
# file), so their MEPS rows are left out of the unit error.
OLD_MEPS = ("Causilo", "LimiX-2")


def R(name):
    return tables.ok_rows(pd.read_csv(paths.result(name), low_memory=False))


def tagged(sub, stem, base=()):
    """The shared files in `base` and the per-model file of every tag."""
    return pd.concat([R(f"{sub}/{b}") for b in base]
                     + [R(f"{sub}/{stem}_{t}.csv") for t in TAGS], ignore_index=True)


def arm_c(d):
    return np.where(d.arm == "clip", "clip_" + d.clip_c.map("{:g}".format), d.arm)


def h1():
    """Share of the true change followed in the scale and in the tail shape, one member in
    both files, and the seeds where the scale is the closer of the two."""
    # As in analysis/thesis_numbers.py: TabPFN-V3 has the scale at one member only in the
    # reseed file, and GBM has no members, so its rows of the four-member file stand.
    four = R("h1_shape_vs_scale/scale_of_x.csv")
    one = R("h1_shape_vs_scale/shape_of_x_nest1.csv")
    scale = pd.concat([tagged("h1_shape_vs_scale", "scale_of_x",
                              ["scale_of_x_tabpfn_reseed_nest1.csv"]),
                       four[four.model == "GBM"]], ignore_index=True)
    shape = pd.concat([tagged("h1_shape_vs_scale", "shape_of_x"),
                       one[one.model.isin(["TabPFN-V3", "GBM"])]], ignore_index=True)
    t = pd.DataFrame({"scale": tables.scale_share_by_model(scale).share,
                      "shape": tables.slope_by_model(shape).share})
    for m, g in tables.share_by_run(shape, scale).groupby("model"):
        r = stats.paired_by_cluster(g, "scale_share", "shape_share", cluster="seed")
        t.loc[m, "seeds"] = f"{r['cluster_wins']}/{r['clusters']}"
    return t.sort_values("scale", ascending=False)


def influence_max(xi=0.7, dose=100):
    """One row dosed on the maximum: the local change of Q(0.99) and of the implied xi."""
    d = tagged("h2_leverage", "influence", ["influence.csv"])
    g = d[(d.xi == xi) & (d.dose == dose)].groupby("model")
    return pd.DataFrame({"q99": g.local_q99.median(), "q99_min": g.local_q99.min(),
                         "q99_max": g.local_q99.max(),
                         "dxi": g.apply(lambda s: (s.xi_with - s.xi_without).median()),
                         "sd_shift": g.sd_shift.median(), "n": g.size()})


def influence_sd(xi=0.7):
    """One row dosed on the sd shift: the implied xi, clean and by dose, and the local
    change of Q(0.99) by dose."""
    d = tagged("h2_leverage", "influence_sd", ["influence_sd.csv"])
    g = d[d.xi == xi]
    implied = g.pivot_table(index="model", columns="dose", values="xi_with", aggfunc="median")
    implied.insert(0, "clean", g.groupby("model").xi_without.median())
    return implied, g.pivot_table(index="model", columns="dose", values="local_q99",
                                  aggfunc="median")


def natural():
    """freMTPL2sev: Q(0.99) with the largest claim over without it at an sd shift of 4 and
    above, and clip_200 against raw at 2 and above."""
    d = tagged("h3_repair", "clip_context_real",
               ["clip_context_real.csv", "clip_context_real_v25v26.csv"])
    d = d.drop_duplicates(["dataset", "model", "bin", "repeat", "arm", "clip_c", "n_est",
                           "n_fit", "n_test"], keep="last").copy()
    d["arm_c"] = arm_c(d)
    x = d[(d.arm_c == "raw") & (d.bin == "4.0-inf")]
    t = x.groupby("model").d_q99.agg(kept=lambda s: np.median(1 + s),
                                     low=lambda s: 1 + s.min(), high=lambda s: 1 + s.max())
    idx = ["dataset", "model", "bin", "repeat", "n_est", "n_fit", "n_test"]
    raw = d[d.arm_c == "raw"].set_index(idx)
    cap = d[(d.arm_c == "clip_200") & d.bin.isin(["2.0-4.0", "4.0-inf"])].set_index(idx)
    for lv in ("pb99", "pb999"):
        rel = (cap[lv] / raw[lv].reindex(cap.index) - 1).groupby("model")
        t[lv] = rel.median()
        t[f"{lv}_wins"] = rel.apply(lambda s: int((s < 0).sum()))
        t[f"{lv}_n"] = rel.size()
    return t.sort_values("kept")


def unit_error():
    """A unit error on seven tables, 70 runs per model: what it costs at 0.99, what is left
    after clip_200, and the cap against the error at 0.999, with the runs on each side. The
    models of OLD_MEPS have six tables and 60 runs."""
    u = tagged("h3_repair", "unit_error_real", ["unit_error_real.csv"])
    u = u[~(u.model.isin(OLD_MEPS) & (u.dataset == "MEPS_2016_TOTEXP"))]
    u = u.assign(arm_c=arm_c(u))
    idx = ["model", "dataset", "repeat"]
    clean = u[(u.arm_c == "raw") & (u.factor == 1)].set_index(idx)
    err = u[(u.arm_c == "raw") & (u.factor == 100)].set_index(idx).reindex(clean.index)
    cap = u[(u.arm_c == "clip_200") & (u.factor == 100)].set_index(idx).reindex(clean.index)
    r = pd.DataFrame({"err99": err.pb99 / clean.pb99 - 1, "cap99": cap.pb99 / clean.pb99 - 1,
                      "cap999": cap.pb999 / err.pb999 - 1}).dropna()
    g = r.groupby(level="model")
    t = g.median()
    t["runs"] = g.size()
    t["err99_up"] = g.err99.apply(lambda s: int((s > 0).sum()))
    for name, f in (("lower", lambda s: s < 0), ("equal", lambda s: s == 0),
                    ("higher", lambda s: s > 0)):
        t[f"cap999_{name}"] = g.cap999.apply(lambda s: int(f(s).sum()))
    t["doubled999"] = g.cap999.apply(lambda s: int((s > 1).sum()))
    return t, r.groupby(level=["model", "dataset"]).median()


def dose():
    """The dose curve under the generator's law: raw at an sd shift of 50 over the clean
    context and clip_200 over raw at 50, per (model, members), over 40 tasks."""
    rows = []
    for (m, n), f in DOSE.items():
        g = generator_law(R(f"h3_repair/{f}"))
        w99, w999 = wide(g, "epb99"), wide(g, "epb999")
        r = rise(w999, 50.0)
        rows.append(dict(model=m, members=n, tasks=len(r), rises=int((r > 0).sum()),
                         rise999=r.median(), rise99=rise(w99, 50.0).median(),
                         clip999=arm(w999, 50.0, "clip", "raw").median(),
                         clip99=arm(w99, 50.0, "clip", "raw").median(),
                         raw999_clean=w999[(1.0, "raw")].median(),
                         raw999_50=w999[(50.0, "raw")].median()))
    return pd.DataFrame(rows).set_index(["model", "members"])


# One member against eight on the same cells, the new pairs beside those measured before.
PAIRS = {"TabAbax": ("clip_context_dose_tababax_nest1.csv", "clip_context_dose_tababax_nest8.csv"),
         "Kumo-Tabular": ("clip_context_dose_kumo_nest1.csv", "clip_context_dose_kumo_nest8.csv"),
         "Xiaomi-TabLDM": ("clip_context_dose_tabldm_nest1.csv",
                           "clip_context_dose_tabldm_nest8.csv"),
         "TabICLv2": ("clip_context_dose_tabicl_nest1.csv",
                      "clip_context_dose_tabicl_nest8.csv"),
         "TabPFN-V3": ("clip_context_dose_v3_nest1.csv", "clip_context_dose_v3_nest8.csv"),
         "TabPFN-v3.5": ("clip_context_dose_tabpfn35_nest1_fp32.csv",
                         "clip_context_dose_tabpfn35_nest8_fp32.csv")}


def members_gap():
    """How far eight members are from one on the same cell (xi, arm, shift, seed): the
    median and largest absolute relative difference of the stored median quantile and of
    the expected loss, and the cells where the two files hold the same number."""
    key = ["xi", "variant", "clip_c", "sd_shift_target", "seed"]
    rows = []
    for m, (one, eight) in PAIRS.items():
        a = R(f"h3_repair/{one}").set_index(key)
        b = R(f"h3_repair/{eight}").set_index(key)
        idx = a.index.intersection(b.index)
        row = dict(model=m, cells=len(idx))
        for col in ("q50", "q99", "q999", "epb999"):
            r = (b.loc[idx, col] / a.loc[idx, col] - 1).abs()
            row[col] = r.median()
            row[f"{col}_max"] = r.max()
        row["identical"] = int((a.loc[idx, "q999"] == b.loc[idx, "q999"]).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def summary():
    """One row per model of the appendix table; a measurement that was not made is NaN."""
    a, n, (u, _), d = h1(), natural(), unit_error(), dose()
    out = []
    for m, label in ROWS:
        row = dict(model=m, label=label)
        if m in a.index:
            row.update(scale=a.scale[m], shape=a["shape"][m])
        for k in (1, 8):
            if (m, k) in d.index:
                x = d.loc[(m, k)]
                row.update({f"rises_{k}": f"{int(x.rises)}/{int(x.tasks)}",
                            f"rise999_{k}": x.rise999, f"clip999_{k}": x.clip999})
        if m in n.index:
            row.update(pb99=n.pb99[m], pb99_wins=f"{n.pb99_wins[m]}/{n.pb99_n[m]}")
        if m in u.index:
            row.update(err99=u.err99[m])
        out.append(row)
    cols = ["model", "label", "scale", "shape", "rises_1", "rise999_1", "clip999_1",
            "rises_8", "rise999_8", "clip999_8", "pb99", "pb99_wins", "err99"]
    return pd.DataFrame(out).reindex(columns=cols)


def pc(v, digits=1):
    """Percent as LaTeX with a decimal comma, a dash where nothing was measured."""
    return "---" if pd.isna(v) else "$" + f"{100 * v:+.{digits}f}".replace(".", ",") + "$"


def share(v):
    return "---" if pd.isna(v) else f"{100 * v:.0f}"


def dash(v):
    return "---" if pd.isna(v) else v


def latex(t, out):
    lines = [r"\begin{tabular}{@{}l r r r r r r r r r r@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{Praćeni udeo, \%} & \multicolumn{3}{c}{Kriva doze,"
             r" 1 član} & \multicolumn{3}{c}{Kriva doze, 8 članova}"
             r" & \multicolumn{2}{c}{Stvarni podaci} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(l){10-11}",
             r"Model & skala & oblik & raste & rast & ods. & raste & rast & ods."
             r" & ods. 0,99 & greška \\", r"\midrule"]
    for r in t.itertuples():
        if r.model == "Causilo":
            lines.append(r"\addlinespace[4pt]")
        wins = "---" if pd.isna(r.pb99) else f"{pc(r.pb99)} ({r.pb99_wins})"
        lines.append(" & ".join([r.label, share(r.scale), share(r.shape),
                                 dash(r.rises_1), pc(r.rise999_1), pc(r.clip999_1, 0),
                                 dash(r.rises_8), pc(r.rise999_8), pc(r.clip999_8, 0),
                                 wins, pc(r.err99) + ("$^{a}$" if r.model in OLD_MEPS else "")])
                     + r" \\")
    lines += [r"\bottomrule",
              r"\multicolumn{11}{@{}l}{\footnotesize $^{a}$ Šest skupova podataka, bez MEPS,"
              r" koji je za ovaj model meren pre ispravke od 1.10.2026.} \\",
              r"\end{tabular}"]
    (out / "tabela_c_modeli_2612.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print("=== H1, one member: share of the true change followed, seeds with the scale closer")
    print(h1().round(3).to_string())
    for xi in (0.7, 0.3):
        t = influence_max(xi)
        print(f"\n=== H2, one row at dose 100 on the maximum, xi {xi} "
              f"(median sd shift {t.sd_shift.median():.0f}): local Q(0.99), implied xi")
        print(t.drop(columns="sd_shift").round(3).to_string())
    for xi in (0.7, 0.3):
        implied, q99 = influence_sd(xi)
        print(f"\n=== H2, one row dosed on the sd shift, true xi {xi}: implied xi")
        print(implied.round(3).to_string())
        print("local Q(0.99), median change")
        print(q99.round(3).to_string())
    print("\n=== H3, freMTPL2sev: Q(0.99) kept over removed; clip_200 against raw, shift >= 2")
    print(natural().round(3).to_string())
    u, by_table = unit_error()
    print("\n=== H3, unit error on seven tables: medians over runs; counts of runs")
    print(u.round(4).to_string())
    print("per-table medians, December models")
    print(by_table.loc[DECEMBER[:-1]].round(4).to_string())
    print("\n=== dose curve under the generator's law, shift 50 (no prediction; descriptive)")
    print(dose().round(4).to_string())
    print("\n=== eight members against one on the same cells, absolute relative difference")
    print(members_gap().round(4).to_string())
    t = summary()
    out = ROOT / "thesis/figures"
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "tabela_c_modeli_2612.csv", index=False)
    latex(t, out)
    print(f"\n=== appendix table -> {out / 'tabela_c_modeli_2612.tex'}")
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
