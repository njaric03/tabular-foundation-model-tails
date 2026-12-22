# Predictions and outcomes of 22.12.2026

Two sets of runs on Linux cloud machines, CPU only. The predictions were written before the
runs in copies of the repository, as sections of PREREGISTRATION.md, and are copied here
unchanged; "this section" and "every outcome above" refer to that file.

What differs from those copies:

- There `TABICL_Y=half` was a knob in `common/models.py`. Here the same fit is
  `experiments/h3_repair/unit_error_yhalf.py`, which repeats the first three cells of
  AutoClaims with equal losses.
- The files of `unit_error_confirm.py` had two more columns, the target setting and the share
  of values outside the inverse. They are kept only in `unit_error_confirm_yhalf_*.csv`; in
  the `ynone` files the setting is TABPFN_Y=none in every row.
- `unit_error_confirm_raw1_*.csv` is one member on AutoClaims, run to compare this machine with
  the stored rows; no verdict uses it.
- The provenance rows of these runs are in `results/provenance_2212.csv`.

## Capping, log and the target transform at eight members, 22.12.2026

Written in a copy of the repository on a cloud machine (Linux, four cores), before any run
there. TabICLv2 has been measured on the segment generator and under the unit error at one
member only, and the conditional cap for neither model at eight. The outcome of 28.10.2026
says that the power transform in half of TabPFN-V3's members accounts for most of what its
ensemble does on the generator; on the insurance tables it has not been tested, and
TabICLv2 has not been tried with such a transform.

Runner `run/nest8_2212.sh`, verdicts from `python -m analysis.nest8_2212`. Draws and seeds
are those of 1.10.2026. The segment is split into one file per shift and the unit error
into one per table, each part a process of its own. Every comparison stays within this
machine; a stored row from the other machine is used for reading, never for a verdict.
Thread counts differ from the earlier runs and are in `results/provenance.csv`.

1. `legit_segment.py` and `unit_error_confirm.py`, TabICLv2, eight members, raw, clip_200
   and log.
2. `unit_error_confirm.py`, eight members, raw arm: TabICLv2 with TABICL_Y=half, TabPFN-V3
   with TABPFN_Y=none, and TabPFN-V3 at the default as the reference on this machine.
3. If time allows, raw, clip_200 and cclip at eight members for both models on both
   designs, the insurance tables first.

TABICL_Y=half (`common/adapters/tabicl_y.py`) keeps TabICLv2's eight views of the features.
In each feature normalisation every second member is fitted on the "safepower" transform
of the standardised target, the one TabPFN uses; its quantiles are mapped back and then
averaged with the others, as TabICL averages members. TabPFN averages distributions and
TabICL quantiles, so this is a counterpart of TabPFN's default and not a copy of it. A
value outside the range of the inverse, or beyond 1000 sd, is left out of the average;
`yj_broken` records the share.

Read before the predictions were written: every outcome above, in particular TabICLv2 at
one member on these draws and at eight on `clip_context.py`, and TabPFN-V3 at one and
eight members. N1 to N7 therefore mostly ask whether one-member results survive the
ensemble. Units as on 20.10.2026.

TabICLv2 at eight members, the segment generator.

N1. M = 1, shift 20: log's expected pinball at 0.99 is below raw's in at least 18 of 20
    seeds.
N2. M = 20, clean: clip_200 raises the segment's expected pinball at 0.999 over raw's in
    at least 14 of 20 seeds (20 of 20 at one member).
N3. M = 20, shift 20: clip_200 raises the expected pinball at 0.99 over the whole test set
    over raw's in at least 11 of 20 seeds (median +9.6% at one member).
N4. M = 1, clean: log's expected pinball at 0.999 is below raw's in at least 15 of 20
    seeds.

TabICLv2 at eight members, the unit error, the visible row at 0.99.

N5. clip_200 is below raw in at most 2 of 5 tables (1 of 5 at one member).
N6. log is below raw in at least 4 of 5 tables.
N7. log is below clip_200 in at least 3 of 5 tables.

The target transform. A table's rise is the median over repeats of raw's pinball at 0.99
under the visible row over the clean context, less one. On these tables eight default
members of TabPFN-V3 rose more than one member on 4 of 5, the reverse of the generator, so
the predictions say that here the transform adds to the cost.

Z1. TabICLv2's rise is larger with the transform in half of the members than at the
    default in at least 3 of 5 tables.
Z2. On the clean context the transform lowers TabICLv2's pinball at 0.99 in at least 3 of
    5 tables, as log did.
Z3. TabPFN-V3's rise is smaller without the transform than at the default in at least 3 of
    5 tables.

If Z1 and Z3 both fail with the transform lowering the rise in at least 4 of 5 tables for
both models, the generator's explanation carries over to the insurance tables. If the two
models disagree, the transform's effect depends on the model and no general claim is made.

The conditional cap at eight members, if it is run.

V1. M = 20, clean: the segment's expected pinball at 0.999 is lower under cclip than under
    clip_200 in at least 14 of 20 seeds for each model.
V2. Shift 20: cclip lowers the added row in at least 18 of 20 seeds at M = 1 and at M = 20
    for each model.
V3. M = 1, shift 20: cclip's expected pinball at 0.99 is below raw's in at least 18 of 20
    seeds for TabPFN-V3.
V4. Under the visible unit error cclip's pinball at 0.99 is within 1% of clip_200's in at
    least 8 of 10 (table, model) units.

Reported without a rule: M = 5, the random row, the 0.999 level outside the rules, the
predicted over the true quantile in the segment, the run times.

Before any run of a foundation model the code of the transform was tested without a model
(`tests/test_tabicl_y.py`) and the unit-error script ran once with GBM on two repeats of
AutoClaims, written outside the results.

Added during the runs, before any loss with the half transform was read: the first attempt
at TABICL_Y=half wrote no prediction. TFM_STRICT=1 turned the expected warning of the inverse
outside its range into an error in every cell of the first four tables. The warning is now
silenced around the inverse, where the values are counted, and those tables were run again
from the start. The TabPFN runs go without TFM_STRICT for the same reason. On this processor
tabpfn picks bfloat16 autocast by itself; on nine cells of AutoClaims at one member float32
came no closer to the stored rows, so the default stays for every TabPFN run here.

## Capping, log and the target transform at eight members, outcome, 22.12.2026

1260 TabICLv2 cells with raw, clip_200 and log, 300 with the half transform and 600 of
TabPFN-V3, none failed, `python -m analysis.nest8_2212`. N1 to N7, Z2 and Z3 hold, Z1 fails.
V1 to V4 were not run: the conditional cap at eight members needs about 20 more hours on four
cores and stays open. The machine restarted twice during the runs; finished cells were kept
and the rest were resumed by key, so no cell was run twice.

TabICLv2 at eight members, the segment generator, 20 seeds.

N1  Holds, log below raw in 20 of 20, median -3.8%.
N2  Holds, clip_200 above raw in 20 of 20, median +15.8%.
N3  Holds, clip_200 above raw in 17 of 20, median +10.0%.
N4  Holds, log below raw in 20 of 20, median -14.7%.

The unit error, the visible row at 0.99, medians over 20 repeats in %.

    table              clip/raw   log/raw   log/clip
    AutoClaims           +1.8      -7.2       -8.7
    ausprivauto0405      +4.5      -4.1       -7.4
    beMTPL97             +0.1      -1.0       +0.6
    freMTPL2sev          -2.2      -2.4       +0.2
    norauto              +3.8      -4.1      -11.5

N5  Holds, clip_200 below raw in 1 of 5.
N6  Holds, log below raw in 5 of 5.
N7  Holds, log below clip_200 in 3 of 5, exactly at the bar.

The one-member conclusions survive the ensemble: for TabICLv2 the cap costs on legitimate
large amounts and does not pay for itself under the unit error, while log helps in both. Two
limits. With 20 legitimate large rows and a shift of 20, log costs +3.3% at 0.99 over the
whole test set. At 0.999 under the visible row log is above raw on beMTPL97 (+16.2%) and
ausprivauto0405 (+4.3%).

The target transform, the rise of raw's loss at 0.99 under the visible row in %.

    table              TabICLv2 default   half   TabPFN-V3 default   none
    AutoClaims               +7.1         +5.1         +2.9          +2.3
    ausprivauto0405          +0.1         +1.4         +8.5          +3.1
    beMTPL97                 +4.2         -1.4         +7.4          +7.4
    freMTPL2sev              +1.1         +1.1         +0.1          -0.4
    norauto                  +5.2         +3.9         +1.4          +1.3

Z1  Fails, larger with the transform in 2 of 5.
Z2  Holds, the clean loss is lower in 3 of 5, exactly at the bar (-1.5% to +4.3%).
Z3  Holds, smaller without the transform in 5 of 5, but by more than one point only on
    ausprivauto0405; elsewhere by 0.1 to 0.6 points.

The two models disagree, so by the rule written above no general claim is made about the
transform. The generator's explanation does not carry over to the insurance tables: there the
transform lowered the cost for TabPFN-V3, here it does not. Not predicted: paired within a
repeat, the transform lowers TabICLv2's rise on the median in 5 of 5 tables (68 of 100
repeats), while for TabPFN-V3 removing it lowers the rise in 4 of 5 (72 of 100).

The half transform is a weak instrument. The median share of transformed values outside the
range of the inverse, and so left out of the average, is 25% on the clean context and 33%
under the visible row, at most 50% in one cell; on beMTPL97, where the clean loss rises most,
it is 35% on the clean context. Z1 and Z2 are about this construction, not about a TabICL
trained with such a transform.

## The dose curve of TabICLv2, and TabPFN-V3 under tabpfn 10.0.0, 22.12.2026

Two gaps before the paper on one extreme context target. TabICLv2 has the generator's loss
only at xi 0.7, a shift of 20 and ten seeds; TabPFN-V3's dose curve comes from tabpfn 8.4.0,
and 10.0.0 changed how the regression target is normalised (per member) and in what order
the power transform and the standardisation act. Runner `run/dose_2212.sh`, verdicts from
`python -m analysis.dose_2212`, both written with this section, drafted with Claude, before
any row of either run.

Design of 22.10.2026: `clip_context.py`, xi 0.7 and 0.9, 20 seeds (40 tasks), shifts 1, 4,
20 and 50, 2000 context and 900 test rows, one and eight members, two threads, on a Linux
cloud machine, CPU only.

1. TabICLv2 (tabicl 2.1.1), raw, clip_200 and log
   (`clip_context_dose_tabicl_nest{1,8}.csv`).
2. TabPFN-V3 (tabpfn 10.0.0, the pinned v3_default checkpoint), raw only
   (`clip_context_dose_v3_tabpfn10_nest{1,8}.csv`).

Expected pinball under the generator's law, paired within a task; "rise" is raw at a shift
over raw on the clean context, less one. Seen before: the TabICLv2 rows of 28.10.2026, ten
of these forty tasks at one shift (rise at 0.99 +1.9% and +2.0% at one and eight members,
at 0.999 -8.4% and -8.6%, median Q(0.99) -19% at both), and every TabPFN-V3 row under 8.4.0.
C1 to C4 at a shift of 20 are therefore partly a check on new tasks, not blind predictions.

C1. TabICLv2's cost at 0.99 survives the ensemble: at shifts 20 and 50 separately the
    median rise at eight members is positive and at least half the one-member rise.
C2. The ensemble does not damp it: at shifts 20 and 50 separately the rise at 0.99 is
    smaller at eight members than at one in fewer than 30 of 40 tasks (TabPFN-V3: 40 of 40,
    rule D2).
C3. The quantile moves the same way: at shifts 20 and 50 the median change of the median
    predicted Q(0.99) at eight members is negative and at least half the one-member change.
C4. At 0.999 the row lowers the loss of TabICLv2: at eight members and a shift of 20 raw is
    below its clean context in at least 24 of 40 tasks, with a negative median.
C5. The cap at 0.99, eight members: at a shift of 50 clip_200 is below raw in at least 28
    of 40 tasks, and on a clean context its median over raw is at most +2%.
V1. The version does not move TabPFN-V3's headline: under 10.0.0 the median rise at 0.999
    and a shift of 50 is within one percentage point of the 8.4.0 value, +23.0% at one
    member and +6.9% at eight.
V2. The same at 0.99: +8.2% and +0.8%.
V3. D2 again: the rise at 0.99 is smaller at eight members in at least 30 of 40 tasks, at
    shifts 20 and 50 separately.

V1 and V2 compare a median of paired ratios across machines, which rule-bound comparisons
avoid. If either fails, 8.4.0 is run on this machine before the difference is put down to
the version. Without a rule: the shift of 4, log, clip_200 at 0.999, the run times.

Added before the runs: a smoke test of one cell (raw, xi 0.7, seed 7000, shift 20) at one and
eight members was compared with the stored rows. TabICLv2's expected pinball equals the stored
one to five decimals; TabPFN-V3 under 10.0.0 is lower by 0.6% and 0.2% at 0.99 and by 0.6% and
0.4% at 0.999 (one and eight members). No clean-context cell was run, so no rise was read.

## The dose curve of TabICLv2, and TabPFN-V3 under tabpfn 10.0.0, outcome, 22.12.2026

960 TabICLv2 and 320 TabPFN-V3 cells, none failed, `python -m analysis.dose_2212`. The last
120 TabICLv2 cells at eight members (xi 0.9, shifts 20 and 50) ran as a second process into
their own file and were joined afterwards; no cell was run twice.

C1 to C5 hold, V2 and V3 hold, V1 holds at eight members and fails at one. Median change
over 40 tasks against the clean context in %, shift 4 / 20 / 50 (tasks that rise, of 40):

    raw                    loss at 0.99                      loss at 0.999
    TabICLv2, 1     +3.7 / +2.0 / +2.3 (40/33/31)    -2.8 / -4.0 / -4.8  (2/2/4)
    TabICLv2, 8     +3.7 / +2.2 / +2.2 (40/34/32)    -2.7 / -3.9 / -4.7  (2/2/4)
    TabPFN-V3, 1    +1.8 / +6.8 / +8.2 (38/37/39)    +1.9 / +5.9 / +24.2 (31/39/36)
    TabPFN-V3, 8    +0.8 / +0.7 / +0.8 (31/30/25)    +2.9 / +4.2 / +7.1  (32/33/33)

C1  +2.2% at eight members against +2.0% at one at a shift of 20, +2.2% against +2.3% at 50.
C2  Smaller at eight in 15 and 20 of 40. The paired difference is at most 0.1 points on the
    median: for TabICLv2 the ensemble changes nothing, for TabPFN-V3 it is smaller in 40 of 40.
C3  The median predicted Q(0.99) falls by 31.1% and 44.5% at eight, 29.8% and 43.8% at one.
C4  Below the clean context in 38 of 40 tasks, -3.9%.
C5  Below raw in 35 of 40 tasks, -2.5%; on a clean context -1.5%.
V1  Fails at one member, +24.2% against +23.0%, by 0.2 points over the bar; +7.1% against
    +6.9% at eight.
V2  +8.2% and +0.8%, as stored. V3: 40 of 40 at both shifts.

The control the section asks for: 8.4.0 on this machine, same 320 cells
(`clip_context_dose_v3_tabpfn84_nest{1,8}.csv`), gives +24.2% at one member and +7.1% at
eight. The paired difference in the rise between the two versions is at most 0.02 points on
the median at every shift and level. The gap to the stored +23.0% belongs to the machine, not
to the version. It is not bf16 either: on this CPU 8.4.0 picks bfloat16 autocast by itself,
and TABPFN_PRECISION=fp32 gives the same +24.2%
(`clip_context_dose_v3_tabpfn84_fp32_nest1.csv`, one member, shifts 1 and 50). Single tasks
still move between versions (up to 68% in the median Q(0.999)).

On the 30 tasks not seen before, TabICLv2 at eight members and a shift of 20 gives +2.5% at
0.99 (26 of 30 rise) and -3.6% at 0.999 (1 of 30).

Not predicted. The fall at 0.999 is not robustness. On a clean context TabICLv2's median
Q(0.999) is about 0.47 (xi 0.7) and 0.36 (xi 0.9) of the true one at the median scale; the
row raises it by 53% at a shift of 20 and 84% at 50, towards the truth, in 40 of 40 tasks.
clip_200 undoes that and costs +6% there; log lowers the loss at both levels at every shift,
the clean context included (-2.7% at 0.99, -7.5% at 0.999). The cap's gain at 0.99 is
4.7 / 2.8 / 2.5% at shifts 4 / 20 / 50. The dose is not monotone at 0.99 for TabICLv2: the
cost is largest at a shift of 4. Single tasks rise by up to 63% at eight members.
A median fit takes 2.2 s and 18.3 s for TabICLv2, 1.8 s and 16.2 s for TabPFN-V3 (10.0.0).
