"""The model-by-experiment matrix of the thesis (outline 3.1), read from results/.

For every result file with a `model` column, which models it measures and with how many
ensemble members. Writes the matrix to thesis/figures/matrica_modela.csv, the body of
table 3.1 (role, models, where the results are) to tabela_modela.tex and the library
versions for the appendix to tabela_verzija.tex (none tracked) and prints them. Pre-training
and fine-tuning arms are left out, as the thesis does.

    python -m analysis.model_matrix
"""
from pathlib import Path

import pandas as pd

from common.models import SYNONYMS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'thesis/figures'
SKIP = ('nanoTabPFN', 'TabICLv2-FT')
# Table 3.1 of the thesis: one row per role, with the models of that role and where their
# results are shown. Each model is (label, name in results/).
TABLE = [
    ('Glavni modeli', r'poglavlja \ref{pog:skala-oblik} do \ref{pog:korekcija}',
     [('TabPFN-3', 'TabPFN-V3'), ('TabICLv2', 'TabICLv2'),
      ('TabPFN-3.5 (novija verzija)', 'TabPFN-v3.5')]),
    # LightGBM added 22.12.2026; on the real data sets since 24.12.2026.
    ('Referentne metode', r'poglavlja \ref{pog:skala-oblik} do \ref{pog:korekcija}',
     [('GBM (glavna)', 'GBM'), ('XGBoost', 'XGB'), ('LightGBM', 'LGBM'), ('CatBoost', 'CB')]),
    ('Drugi modeli opšte namene', r'dodatak~\ref{dod:tabele}',
     [('TabPFN-2.5', 'TabPFN-v2.5'), ('TabPFN-2.6', 'TabPFN-v2.6'), ('EXAONE-Tabular', 'EXAONE'),
      ('TabDPT', 'TabDPT'), ('Causilo', 'Causilo')]),
    # Added to TabArena from September to November 2026, measured in December
    # (run/models_2612.sh). TabPFN-4 has no weights to download: the hosted model, one day.
    ('Noviji modeli', r'odeljak~\ref{sek:novi-modeli} i dodatak~\ref{dod:novi-modeli}',
     [('Kumo-Tabular', 'Kumo-Tabular'), ('TabAbax', 'TabAbax'), ('Causilo 1.5', 'Causilo-1.5'),
      ('Xiaomi-TabLDM', 'Xiaomi-TabLDM'), ('TabPFN-4', 'TabPFN-4')]),
]
PACKAGE = {'TabPFN-V3': 'tabpfn', 'TabPFN-v3.5': 'tabpfn', 'TabPFN-v2.5': 'tabpfn',
           'TabPFN-v2.6': 'tabpfn', 'TabICLv2': 'tabicl', 'GBM': 'scikit_learn',
           'XGB': 'xgboost', 'CB': 'catboost', 'EXAONE': 'exaone_tabular',
           'TabDPT': 'tabdpt', 'LGBM': 'lightgbm', 'Causilo': 'causilo',
           'Kumo-Tabular': 'structured_data_models', 'TabAbax': 'tababax',
           'Causilo-1.5': 'causilo', 'Xiaomi-TabLDM': 'Xiaomi_TabLDM',
           'TabPFN-4': 'tabpfn_client'}
TREES = ('GBM', 'XGB', 'LGBM', 'CB')
# The three parts of the thesis by results/ folder; side checks and rechecks are left out.
CHAPTERS = {'h1_shape_vs_scale': '4', 'h2_leverage': '5', 'h3_repair': '6'}


# The thesis reports one member and the default eight (decision of 19.12.2026). Older files
# at four members stay in results/ and are left out here.
REPORTED = {1, 8}


def latex(data):
    """Table 3.1 (role, models, where the results are) to tabela_modela.tex and the library
    versions of the appendix to tabela_verzija.tex, both for \\input."""
    prov = pd.concat([pd.read_csv(ROOT / 'results' / name, low_memory=False)
                      for name in ('provenance.csv', 'provenance_tfmp.csv')])
    prov['stem'] = prov.output.astype(str).str.split('/').str[-1].str.replace(
        r'\.csv$', '', regex=True)
    lines = [r'\begin{tabular}{@{}l >{\raggedright\arraybackslash}p{6.4cm} l@{}}', r'\toprule',
             r'Uloga & Modeli & Rezultati \\', r'\midrule']
    versions = [r'\begin{tabular}{@{}l l l@{}}', r'\toprule',
                r'Model & Biblioteka & Verzija \\', r'\midrule']
    for i, (role, shown, models) in enumerate(TABLE):
        if i:
            lines.append(r'\addlinespace[3pt]')
        lines.append(f'{role} & {", ".join(label for label, _ in models)} & {shown} \\\\')
        for label, m in models:
            h = data[(data.model == m) & data.part.isin(CHAPTERS)]
            if h.empty:
                raise SystemExit(f'{m} is in table 3.1 and has no result file')
            pkg = PACKAGE[m]
            # Most used version first.
            v = prov[prov.stem.isin(h.file)][f'v_{pkg}'].dropna().astype(str)
            text = ', '.join(v.value_counts().index) or 'bez zapisa'
            versions.append(f'{label.split(" (")[0]} & {pkg.replace("_", "-")} & {text} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}']
    versions += [r'\bottomrule', r'\end{tabular}']
    (OUT / 'tabela_modela.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    (OUT / 'tabela_verzija.tex').write_text('\n'.join(versions) + '\n', encoding='utf-8')
    print('\n'.join(lines + [''] + versions))


def main():
    records = []
    for path in sorted((ROOT / 'results').glob('*/*.csv')):
        try:
            d = pd.read_csv(path, low_memory=False)
        except Exception:
            continue
        if 'model' not in d:
            continue
        if 'reason' in d:
            d = d[d.reason.fillna('') == '']
        members = d.groupby('model').n_est.unique() if 'n_est' in d else None
        for m in d.model.dropna().unique():
            if str(m).startswith(SKIP):
                continue
            n = [x for x in members[m] if pd.notna(x)] if members is not None else []
            if m not in TREES and len(n) and not REPORTED & {int(x) for x in n}:
                continue
            # Older files carry a synonym, `XGBoost` in prevalence_models.csv.
            records.append(dict(part=path.parent.name, file=path.stem,
                                model=SYNONYMS.get(m, m),
                                members='/'.join(str(int(x)) for x in sorted(n))))
    data = pd.DataFrame(records)
    matrix = data.pivot_table(index='model', columns='part', values='file', aggfunc='count',
                              fill_value=0)
    matrix['total'] = matrix.sum(axis=1)
    matrix = matrix.sort_values('total', ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUT / 'matrica_modela.csv', index=False)
    print('result files per model and part of the thesis')
    print(matrix.to_string())
    eight = data[data.members.str.contains('8')]
    print('\nfiles with eight members:', ', '.join(sorted(set(eight.file))))
    latex(data)


if __name__ == '__main__':
    main()
