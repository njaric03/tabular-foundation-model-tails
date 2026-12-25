# Upper-tail predictions in tabular foundation models

Experiments for my master's thesis on how tabular foundation models predict
large target values, how one extreme value in the context changes their predictions
and whether capping that value improves accuracy. The full write-up, with every check
and limitation, is in [docs/results.md](docs/results.md).

## Main results

- **Scale is tracked, tail shape is not.** TabPFN-3 with one ensemble member reproduces
  88% of the true change in the conditional scale and 42% of the change in the tail
  shape; gradient boosting has the same gap (87% and 45%), so it is not specific to
  foundation models.
- **One extreme context target costs, depending on the configuration.** On 40 synthetic
  tasks it raised TabPFN-3's expected loss at one member by 23% at the 99.9th percentile
  and 8% at the 99th. At the default of eight members the cost falls to 7% at the 99.9th,
  mostly through a power transform of the target; TabICLv2 keeps the effect at eight.
- **The benefit of capping depends on the model.** On ten samples of freMTPL2sev
  insurance claims, capping lowered the 99th-percentile loss in 7 to 10 of 10 samples
  for every model measured by October. Under a unit error a log of the target beats the
  cap at the 99th percentile on most insurance tables, but places a legitimate
  segment's 99.9th percentile at 1.9 times the truth.
- **A cap conditioned on the model's own scale spares a legitimate segment** in 19 of 20
  seeds for TabPFN-3, while still lowering the added error row in every seed.
- **Models from late 2026 differ.** TabPFN-4 is more sensitive at the 99.9th percentile
  (median +46%, in all 20 seeds at both tail indices); for Kumo-Tabular, TabAbax and Xiaomi-TabLDM the row
  costs about nothing there in expectation.

![Effect of one extreme context target by model and ensemble size](figures/dose_by_configuration.png)

## Scope

TabPFN-3 (`TabPFN-V3` in the result files) and TabICLv2 are the main models, with
gradient boosting (`GBM`) as the tree control; the 99th percentile is the main level and
the 99.9th secondary. The cap is `clip_200`: the context median plus 200 robust standard
deviations. The other models are supplementary checks, and pre-training and fine-tuning
are outside the thesis. A changed prediction is not necessarily a worse one, and a lower
loss after capping does not show that the capped value was an error.

## Code

| Part | Main scripts in `experiments/` | Notebook |
|---|---|---|
| Scale and tail shape | `h1_shape_vs_scale/`: `shape_of_x`, `scale_of_x`, `oracle_xi_of_x`, `sample_complexity`; checks `tail_families`, `vincentization`, `xi_residual`, `reference_instrument`, `instrument_ceiling`, `dissociation_real_slope` (with `K_SHARES`) | [h1_shape_vs_scale](analysis/h1_shape_vs_scale.ipynb) |
| Extreme context target | `h2_leverage/`: `influence` (with `POSITION`), `influence_real`, `grid_occupancy`, `prevalence_data`, `prevalence_models`; coverage in `h1_shape_vs_scale/empirical_coverage`; output heads in `side/head_tail_family`, `side/head_tail_tabicl` | [h2_leverage](analysis/h2_leverage.ipynb), which calls `analysis/dose_ensemble.py`; the ensemble checks in `analysis/tabicl8.py` and `tabpfn_y.py` |
| Capping | `h3_repair/`: `clip_context`, `clip_context_real`, `unit_error_real`; confirmation `unit_error_confirm`, `legit_segment`, `recalibration`; the conditional cap `cclip` in `common/transforms.py` | [h3_repair](analysis/h3_repair.ipynb), which calls `analysis/confirm_ensemble_log.py`, `confirm_tabpfn35.py`, `h3_table.py` and `sample_selection.py`; `analysis/loss10k.py` and `conditional_cap.py`; predictions and outcomes in [PREREGISTRATION.md](PREREGISTRATION.md) |

Explored and left outside the thesis: pre-training and fine-tuning
(`h3_repair/prior_pretraining_*`, `h3_repair/tabicl_prior_finetune`), other repairs
(`evt_graft`, `graft_gate`, `tail_splice`, `robust_scale`, `repair*`, `mean_correction`),
the conditional mean (`mean_attainability`, `truncated_support`, `architecture_*`,
`mean_exaone`) and `side/coherence`, `side/credibility`.

- `analysis/thesis_numbers.py` recomputes every number the thesis quotes into one ledger.
- `analysis/coverage_table.py` writes the clean-context coverage table of chapter 4.
- `analysis/models_2026_12.py` prints the tables of the models measured in December 2026
  (`run/models_2612.sh`).
- `common/`: data loading, the generator, model adapters and metrics. Models are built
  only in `common/models.py`.
- `run/`: the batch commands behind the result files.
- `results/`: one folder per part, as in `experiments/`. A suffix after the experiment
  name marks a separate run: a model (`_exaone`), one ensemble member (`_nest1`) or a
  context size (`_n200`). `results/provenance.csv` records the commit, package versions
  and settings of every run. The commits are from the development history, which is not
  published in full.
- `data/`: dataset selections and sources.
- `requirements/`: one frozen environment per group of models, whose torch versions
  conflict. Each lives in `.venvs/<name>`, which `run/freeze_envs.sh` freezes into
  `requirements/<name>.txt`: `tfm` (TabPFN 8.4, TabICL 2.1), `tfm9` (TabPFN 9.0, Causilo),
  `tfm9cu` (TabPFN 9.0 with CUDA torch, for TabPFN-3.5 on the GPU), `limix`, `tabdpt`,
  `tabfm`, `laya` (Laya, for `side/exceedance_laya.py`), `kumo` (Kumo-Tabular), `tababax`,
  `tabldm` (Xiaomi-TabLDM), `causilo15` (Causilo 1.5) and `tabpfn4` (tabpfn-client, for
  TabPFN-4 over the API).

## Reproduce the figures

From the repository root:

```bash
python -m pip install -e ".[analysis]"
python -m analysis.supplement_figures
python -m analysis.thesis_figures
```

This uses stored results and needs no model weights, data download or GPU.
Plotted values are written to `_lokalno/supplement/` and `thesis/figures/`, which are not
tracked; README images go to `figures/`.

[Measurement rules](RULES.md) · [Predictions and outcomes](PREREGISTRATION.md)
