"""Collect *_plasma.json in this folder into dft_vs_ml.csv / dft_vs_ml.md.

ML values: v2-R unlabelled predictions (Predicted Px/Py) or, for labelled
materials, the C2DB label. Both x and y are compared component by component
(C2DB convention: x = smaller, y = larger eigenvalue of the in-plane tensor).
Usage: python update_table.py PRED_CSV C2DB_INDEX_CSV
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
UID = {'HfSi2As4': '1HfSi2As4-1', 'NbSe2': '1NbSe2-1', 'VSi2N4': '1VSi2N4-1',
       'Hf4Cl2C3': '1Cl2C3Hf4-1', 'NiTa2S6': '1NiTa2S6-1',
       'NiNb2S6': '1NiNb2S6-1', 'Sr4Mn2Cl2O6': '2ClMnSr2O3-1',
       'Sr4Ni2Br2O6': '2BrNiSr2O3-1', 'Sr4Mn2Br2O6': '2BrMnSr2O3-1',
       'Na4O8': '4NaO2-1'}
LABELLED = {'NbSe2': (5.411, 5.411)}  # C2DB plasmafrequency_x/y

pred = pd.read_csv(sys.argv[1])
idx = pd.read_csv(sys.argv[2], low_memory=False).set_index('C2DB UID')
rows = []
for tag, uid in UID.items():
    f = HERE / f'{tag}_plasma.json'
    if tag in LABELLED:
        refx, refy = LABELLED[tag]
        ref = 'C2DB label'
    else:
        p = pred[pred['C2DB UID'] == uid].iloc[0]
        refx, refy = p['Predicted Px [eV Å0.5]'], p['Predicted Py [eV Å0.5]']
        ref = 'ML v2-R'
    row = {'material': tag, 'C2DB UID': uid, 'compared with': ref,
           'ref x': round(refx, 3), 'ref y': round(refy, 3),
           'E_hull': idx.loc[uid, 'Energy above hull [eV/atom]'],
           'dyn. stable': idx.loc[uid, 'Dynamically stable'],
           'C2DB magnetic': idx.loc[uid, 'Magnetic']}
    if f.is_file():
        d = json.loads(f.read_text())
        dx, dy = d['plasmafrequency_x'], d['plasmafrequency_y']
        row.update({'DFT x': round(dx, 3), 'DFT y': round(dy, 3),
                    'ref-DFT x': round(refx - dx, 3),
                    'ref-DFT y': round(refy - dy, 3),
                    'rel err x %': round(100 * (refx - dx) / dx, 1),
                    'rel err y %': round(100 * (refy - dy) / dy, 1),
                    'spin-polarised': d['settings'].get('spinpol', False),
                    'status': 'done'})
    else:
        row['status'] = 'pending'
    rows.append(row)
df = pd.DataFrame(rows)
df.to_csv(HERE / 'dft_vs_ml.csv', index=False)
cols = ['material', 'compared with', 'ref x', 'DFT x', 'ref y', 'DFT y',
        'rel err x %', 'rel err y %', 'E_hull', 'dyn. stable', 'status']
md = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
for _, r in df.iterrows():
    md.append('| ' + ' | '.join('' if pd.isna(r.get(c)) else str(r.get(c))
                                for c in cols) + ' |')
(HERE / 'dft_vs_ml.md').write_text('\n'.join(md) + '\n')
print(df.to_string(index=False))
