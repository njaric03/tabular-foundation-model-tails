"""The claim ledger: every number the thesis quotes, recomputed from results/ in one run.

One row per claim: the value, the file and the condition it holds under. Writing from this
ledger, not from memory or old notes, is what keeps a stale number out of the text; +83%
and +19% both survived for days in places nobody recomputed. Writes
thesis/notes/knjiga_tvrdnji.md, which is not tracked, and prints the same table.

    python -m analysis.thesis_numbers
"""
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.dose_ensemble import by_seed, generator_law
from analysis.h3_table import error_cost, regime
from analysis.h3_table import rows as h3_rows
from analysis.nest8_2212 import parts, rise
from common import paths, tables

ROOT = Path(__file__).resolve().parents[1]
LEDGER = []


def R(name):
    return tables.ok_rows(pd.read_csv(paths.result(name), low_memory=False))


def claim(part, text, value, source, caveat=""):
    LEDGER.append(dict(part=part, claim=text, value=value, source=source, caveat=caveat))


def pct(v, digits=1):
    return f"{100 * v:+.{digits}f}%"


def h1():
    # The main models at one and at eight members, from the float32 runs of 23.12.2026;
    # GBM has no members, so its rows of the first files stand.
    files = {("TabPFN-V3", n): f"{{}}_of_x_TabPFN-V3_nest{n}_gpu_fp32.csv" for n in (1, 8)}
    files |= {("TabICLv2", n): f"{{}}_of_x_TabICLv2_nest{n}_gpu_fp32.csv" for n in (1, 8)}
    files |= {("TabPFN-v3.5", 1): "{}_of_x_tabpfn35_fp32.csv",
              ("TabPFN-v3.5", 8): "{}_of_x_tabpfn35_nest8_fp32.csv",
              ("GBM", 0): "{}_of_x.csv"}
    for (m, n), f in files.items():
        sc_file, sh_file = f.format("scale"), f.format("shape").replace("shape_of_x.csv",
                                                                       "shape_of_x_20.csv")
        sc = tables.scale_share_by_model(R(sc_file)).share[m]
        sh = tables.slope_by_model(R(sh_file)).share[m]
        members = {0: "", 1: ", one member", 8: ", eight members"}[n]
        claim("H1", f"share of the true change tracked, {m}{members}: scale / shape",
              f"{sc:.3f} / {sh:.3f}", f"{sc_file}, {sh_file}",
              "GBM is the control" if m == "GBM" else "GPU, float32")
    o = R("oracle_xi_of_x.csv")
    g = o[o.n == 2000]
    t = (g.true_2 - g.true_0).mean()
    claim("H1", "EVT oracle on the same 2000 rows, share of the shape change",
          f"{(g.oracle_r_2 - g.oracle_r_0).mean() / t:.3f}", "oracle_xi_of_x.csv",
          "the oracle knows the shape feature; it does not rule out sample size")
    ks = pd.concat([R(f"dissociation_real_slope_kshare_{s}.csv") for s in ("tabicl", "tabpfn")])
    for m in ("TabPFN-V3", "TabICLv2"):
        v = ks[ks.model == m].groupby("k_share").slope_shape_corrected.median()
        claim("H1", f"real data, corrected shape slope across Hill k 0.05-0.20, {m}",
              f"{v.min():.2f} to {v.max():.2f}", "dissociation_real_slope_kshare_*.csv",
              "direction holds at every k; the number does not, so it is qualitative")


def h2():
    pv = R("prevalence_data.csv")
    col = next(c for c in ("max_shift", "sd_shift_max", "shift_max") if c in pv)
    claim("H2", "public datasets whose subsamples reach an sd shift of 4 / 10",
          f"{int((pv[col] >= 4).sum())} / {int((pv[col] >= 10).sum())} of {len(pv)}",
          "prevalence_data.csv", "sampled contexts, not a rate of data errors")
    files = {("V3", 1): "clip_context_dose_v3_nest1.csv", ("V3", 8): "clip_context_dose_v3_nest8.csv",
             ("3.5", 1): "clip_context_dose_tabpfn35_nest1_fp32.csv",
             ("3.5", 8): "clip_context_dose_tabpfn35_nest8_fp32.csv"}
    for (m, n), f in files.items():
        d = generator_law(R(f"h3_repair/{f}"))
        raw = d[d.variant == "raw"]
        r, up = {}, {}
        for col in ("epb99", "epb999", "pb999"):
            w = raw.pivot_table(index=["xi", "seed"], columns="sd_shift_target", values=col)
            r[col] = (w[50.0] / w[1.0] - 1).median()
            up[col] = by_seed(w[50.0] / w[1.0] - 1)
        claim("H2", f"one added row, sd shift 50, TabPFN-{m} at {n} member(s): rise at 0.99 / 0.999",
              f"{pct(r['epb99'])} / {pct(r['epb999'])}", f"h3_repair/{f}",
              f"expected loss under the generator's law; seeds that rise {up['epb99']} and "
              f"{up['epb999']}" + (
                  f"; drawn test {pct(r['pb999'], 0)} at 0.999" if (m, n) == ("V3", 1) else ""))
        if m == "V3":
            w = raw.pivot_table(index=["xi", "seed"], columns="sd_shift_target", values="epb99")
            r20 = w[20.0] / w[1.0] - 1
            by_xi = r20.groupby(level="xi").median()
            claim("H2", f"one added row, sd shift 20, TabPFN-V3 at {n} member(s), 0.99: both xi "
                  "/ xi 0.7 / xi 0.9",
                  f"{pct(r20.median())} / {pct(by_xi[0.7])} / {pct(by_xi[0.9])}",
                  f"h3_repair/{f}",
                  "the dose figure pools both xi, the target-transform figure has xi 0.7 only")
    nat = R("h3_repair/clip_context_real.csv")
    nat = pd.concat([nat, R("h3_repair/clip_context_real_tabpfn35_fp32.csv"),
                     R("h3_repair/clip_context_real_causilo.csv"),
                     R("h3_repair/clip_context_real_v25v26.csv")])
    raw = nat[(nat.arm == "raw") & (nat.bin == "4.0-inf")]
    ratio = (1 + raw.d_q99).groupby(raw.model).median()
    claim("H2", "freMTPL2sev, Q(0.99) with the largest claim over without it, sd shift >= 4",
          ", ".join(f"{m} {v:.2f}" for m, v in ratio.sort_values().items()),
          "clip_context_real*.csv", "5 subsamples sharing few distinct largest claims; one member")
    cv = R("h1_shape_vs_scale/coverage.csv")
    clean = cv[cv.dose == cv.dose.min()].groupby("model").cov99.median()
    claim("H2", "empirical coverage at 0.99 on a clean context",
          ", ".join(f"{m} {v:.4f}" for m, v in clean.items()), "coverage.csv", "")


def h3():
    nat = pd.concat([R("h3_repair/clip_context_real.csv"),
                     R("h3_repair/clip_context_real_tabpfn35_fp32.csv")])
    nat = nat[nat.bin.isin(["2.0-4.0", "4.0-inf"])]
    w = nat.pivot_table(index=["model", "bin", "repeat"], columns=["arm", "clip_c"], values="pb99")
    g = (w[("clip", 200.0)] / w[("raw", 0.0)] - 1) < 0
    counts = g.groupby(level="model").sum().astype(int)
    claim("H3", "freMTPL2sev, sd shift >= 2: subsamples where clip_200 lowers the 0.99 loss",
          ", ".join(f"{m} {v}/10" for m, v in counts.items()), "clip_context_real*.csv",
          "development result; the cap was chosen after it")
    u = R("h3_repair/unit_error_confirm.csv")
    w = u[u.context == "visible"].pivot_table(index=["model", "dataset", "repeat"], columns="arm",
                                              values="pb99")
    lower = ((w["clip"] / w["raw"] - 1).groupby(level=["model", "dataset"]).median() < 0)
    claim("H3", "unit error (visible row): tables where clip_200 lowers the 0.99 loss, one member",
          ", ".join(f"{m} {v}/5" for m, v in lower.groupby(level="model").sum().astype(int).items()),
          "unit_error_confirm.csv", "confirmation of 1.10.2026 on fresh draws")
    v = u[(u.context == "visible") & (u.arm == "raw") & (u.model == "GBM")].sd_shift
    claim("H3", "unit error (visible row): sd shift of the context, median / 75% / largest",
          f"{v.median():.1f} / {v.quantile(.75):.1f} / {v.max():.1f}", "unit_error_confirm.csv",
          "100 contexts, 20 per table; a visible row reaches 2 by construction")
    cost = error_cost()
    for (label, cx), g in cost.groupby(["config", "context"], sort=False):
        claim("H3", f"unit error ({cx} row), raw against clean at 0.99, {label}: median over "
              "tables (lowest to highest)",
              f"{pct(g.rise.median())} ({pct(g.rise.min())} to {pct(g.rise.max())})",
              "unit_error_confirm*.csv via analysis/h3_table.py",
              "median of 20 repeats per table, five insurance tables")
    none, default = (rise(parts(f"unit_error_confirm_{k}_*.csv")) for k in ("ynone", "raw8_TabPFN-V3"))
    claim("H3", "unit error (visible row), TabPFN-V3 at 8 members, 0.99: rise by default / "
          "without the target transform",
          "; ".join(f"{t} {pct(default[t])} / {pct(none[t])}" for t in default.index),
          "unit_error_confirm_raw8_TabPFN-V3_*.csv, unit_error_confirm_ynone_*.csv",
          "the transform does not lower the cost here, unlike on the generator")
    one = R("h3_repair/unit_error_confirm_log.csv")
    arms = {"one": one[one.model == "TabPFN-V3"], "eight": parts("unit_error_confirm_raw8_TabPFN-V3_*.csv"),
            "none": parts("unit_error_confirm_ynone_*.csv")}
    for col, level in (("pb99", "0.99"), ("pb999", "0.999")):
        r = {}
        for k, d in arms.items():
            w = d[d.arm == "raw"].pivot_table(index=["dataset", "repeat"], columns="context",
                                              values=col)
            r[k] = w.visible / w.clean - 1
        nearer = int(((r["none"] - r["one"]).abs() < (r["eight"] - r["one"]).abs()).sum())
        claim("H3", f"unit error (visible row), TabPFN-V3 at {level}: correlation over contexts of "
              "the rise at one member with eight by default / eight without the target transform",
              f"{r['eight'].corr(r['one']):.2f} / {r['none'].corr(r['one']):.2f}",
              "unit_error_confirm_{log,raw8,ynone}*.csv",
              f"without the transform eight are nearer to one member in {nearer} of {len(r['one'])} "
              "contexts; read after the outcome of 22.12.2026")
    for n, pattern in ((1, "unit_error_confirm_log.csv"),
                       (8, "unit_error_confirm_nest8_TabICLv2_*.csv")):
        d = parts(pattern)
        w = d[d.model == "TabICLv2"].pivot_table(index=["dataset", "repeat"],
                                                 columns=["context", "arm"], values="pb999")
        for cx in ("clean", "visible", "random"):
            g = (w[(cx, "log")] / w[(cx, "raw")] - 1).groupby(level="dataset")
            claim("H3", f"log against raw at 0.999, TabICLv2 at {n} member(s), {cx} context",
                  "; ".join(f"{t} {pct(x.median())} ({int((x < 0).sum())}/20)" for t, x in g),
                  pattern, "in brackets the repeats where the log is lower; about one expected "
                  "exceedance per repeat")
        for cx in ("random", "visible"):
            out = []
            for t, g in w.groupby(level="dataset"):
                m = g.mean()
                kind, p = regime(*(m[(c, "log")] - m[(c, "raw")] for c in ("clean", cx)))
                out.append(f"{t} {kind}" + ("" if np.isnan(p) else f" {p:.2f}"))
            claim("H3", f"log against raw at 0.999, TabICLv2 at {n} member(s): share of contexts "
                  f"with a {cx} error at which the log pays", "; ".join(out), pattern,
                  "mean loss, the rule of the p* table; read after the outcome")
        d = generator_law(R(f"h3_repair/clip_context_dose_tabicl_nest{n}.csv"))
        w = d.pivot_table(index=["xi", "seed"], columns=["sd_shift_target", "variant"],
                          values="epb999")
        claim("H3", f"log against raw at 0.999, TabICLv2 at {n} member(s), generator, sd shift "
              "1 / 4 / 20 / 50",
              " / ".join(pct((w[(s, "log")] / w[(s, "raw")] - 1).median())
                         for s in (1.0, 4.0, 20.0, 50.0)),
              f"clip_context_dose_tabicl_nest{n}.csv", "expected loss under the generator's law")
    t = h3_rows()
    for arm in ("clip", "log"):
        a = t[t.arm == arm]
        claim("H3", f"{arm}: worst repeat on a clean context, over tables and configurations",
              pct(a.clean_worst.max()), "unit_error_confirm*.csv via analysis/h3_table.py",
              f"at {a.loc[a.clean_worst.idxmax(), 'config']}, "
              f"{a.loc[a.clean_worst.idxmax(), 'table']}")
    s = R("h3_repair/legit_segment.csv")
    c = s[(s.variant == "clip") & (s.seg_scale == 20) & (s.sd_shift_target == 1)]
    claim("H3", "segment x20, clean: clipped context rows / of them in the segment, median",
          f"{c.n_clipped.median():.0f} / {c.n_clipped_seg.median():.0f}", "legit_segment.csv", "")
    for f, m, label in (("legit_segment_log.csv", "TabPFN-V3", "TabPFN-V3, 1"),
                        ("legit_segment_nest8.csv", "TabPFN-V3", "TabPFN-V3, 8"),
                        ("legit_segment_tabpfn35_nest8_fp32.csv", "TabPFN-v3.5", "TabPFN-3.5, 8"),
                        ("legit_segment_log.csv", "TabICLv2", "TabICLv2, 1")):
        s = R(f"h3_repair/{f}")
        s = s[(s.model == m) & (s.seg_scale == 20) & (s.sd_shift_target == 1)]
        q = s.groupby("variant").qratio999_seg.median()
        claim("H3", f"segment x20, clean, predicted / true Q(0.999) in the segment, {label}: "
              "raw / clip / log", f"{q['raw']:.2f} / {q['clip']:.2f} / {q['log']:.2f}",
              f"h3_repair/{f}", "the log's overshoot of a legitimate segment")
    rc = R("h3_repair/recalibration.csv")
    rc = rc[(rc.model == "TabPFN-V3") & (rc.seg_scale == 1) & (rc.sd_shift_target == 20)]
    gaps = []
    for col in ("epb99_all_none", "epb99_all_mul"):
        w = rc.pivot_table(index="seed", columns="variant", values=col)
        gaps.append((w["clip"] / w["raw"] - 1).median())
    claim("H3", "recalibration K2: cap against raw at M = 1, shift 20, TabPFN-V3, without / with",
          f"{pct(gaps[0])} / {pct(gaps[1])}", "recalibration.csv",
          "the calibration rows are new clean information")


def december():
    """The models TabArena added by November 2026 (analysis/models_2026_12.py). A part of
    its own, so no number of the three parts above moves."""
    from analysis import models_2026_12 as dec
    part = "Modeli iz decembra 2026"
    new = dec.DECEMBER[:-1]

    def note(m):
        if m == "Xiaomi-TabLDM":
            return ("one member; measured 17-18.12.2026 on the GPU in float32, "
                    "no prediction recorded")
        return "one member; measured 6-7.12.2026, no prediction recorded"
    a = dec.h1()
    for m in new:
        claim(part, f"{m}: scale / shape share, seeds with the scale closer",
              f"{a.scale[m]:.3f} / {a['shape'][m]:.3f}, {a.seeds[m]}",
              "scale_of_x_*.csv, shape_of_x_*.csv", note(m))
    mx = dec.influence_max(0.7)
    implied, q99 = dec.influence_sd(0.7)
    for m in new + ["Causilo"]:
        claim(part, f"{m}: one row at dose 100 on the maximum, xi 0.7, local Q(0.99)",
              pct(mx.q99[m], 0), "h2_leverage/influence_*.csv",
              f"5 seeds, from {pct(mx.q99_min[m], 0)} to {pct(mx.q99_max[m], 0)}")
        claim(part, f"{m}: sd dose, true xi 0.7, implied xi clean / at shift 50; "
              "local Q(0.99) at shift 50",
              f"{implied.clean[m]:.2f} / {implied[50.0][m]:.2f}; {pct(q99[50.0][m], 0)}",
              "h2_leverage/influence_sd_*.csv", "5 seeds, one member")
    n = dec.natural()
    for m in new:
        claim(part, f"{m}: freMTPL2sev, Q(0.99) kept over removed; clip_200 at 0.99 / 0.999",
              f"{n.kept[m]:.2f}; {pct(n.pb99[m])} ({n.pb99_wins[m]}/{n.pb99_n[m]}) / "
              f"{pct(n.pb999[m])} ({n.pb999_wins[m]}/{n.pb999_n[m]})",
              "h3_repair/clip_context_real_*.csv",
              "subsamples sharing few distinct largest claims; " + note(m))
    u, _ = dec.unit_error()
    for m in new:
        claim(part, f"{m}: unit error, 0.99 cost / after clip_200; 0.999 clip against error",
              f"{pct(u.err99[m], 2)} / {pct(u.cap99[m], 2)}; {pct(u.cap999[m])}",
              "h3_repair/unit_error_real_*.csv",
              f"{u.runs[m]} runs on seven tables; the error raises the 0.99 loss in "
              f"{u.err99_up[m]}; at 0.999 the cap is below in {u.cap999_lower[m]}, equal in "
              f"{u.cap999_equal[m]}, above in {u.cap999_higher[m]}")
    d = dec.dose()
    for (m, k), r in d.iterrows():
        if m not in dec.DECEMBER:
            continue
        claim(part, f"{m} at {k} member(s), sd shift 50: tasks where the 0.999 loss rises; "
              "rise at 0.99 / 0.999; clip_200 against raw at 0.99 / 0.999",
              f"{int(r.rises)}/{int(r.tasks)}; {pct(r.rise99)} / {pct(r.rise999)}; "
              f"{pct(r.clip99)} / {pct(r.clip999)}", f"h3_repair/{dec.DOSE[(m, k)]}",
              "expected loss under the generator's law; no prediction, the count is "
              "descriptive" + ("; hosted v4_default over the API, 6.12.2026, no log arm"
                               if m == "TabPFN-4" else ""))
    g = dec.members_gap()
    for m in g.index:
        claim(part, f"{m}: eight members against one on the same cells, median absolute "
              "difference of Q(0.999) / of the expected 0.999 loss",
              f"{pct(g.q999[m], 2)} / {pct(g.epb999[m], 2)}".replace("+", ""),
              ", ".join(dec.PAIRS[m]),
              f"{int(g.cells[m])} cells, none identical" if g.identical[m] == 0
              else f"{int(g.cells[m])} cells, {int(g.identical[m])} identical")


def main():
    h1()
    h2()
    h3()
    december()
    led = pd.DataFrame(LEDGER)
    out = ROOT / "thesis/notes"
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# Knjiga tvrdnji", "",
             "Generisano skriptom `analysis/thesis_numbers.py`; ne menjati rukom. Svaki broj u "
             "tekstu teze treba da postoji ovde.", ""]
    for part, g in led.groupby("part", sort=False):
        lines += [f"## {part}", "", "| Tvrdnja | Vrednost | Izvor | Uslov |", "|---|---|---|---|"]
        lines += [f"| {r.claim} | {r.value} | `{r.source}` | {r.caveat} |" for r in g.itertuples()]
        lines.append("")
    (out / "knjiga_tvrdnji.md").write_text("\n".join(lines), encoding="utf-8")
    with pd.option_context("display.max_colwidth", 70, "display.width", 250):
        print(led[["part", "claim", "value"]].to_string(index=False))
    print(f"\n{len(led)} claims -> {out / 'knjiga_tvrdnji.md'}")


if __name__ == "__main__":
    main()
