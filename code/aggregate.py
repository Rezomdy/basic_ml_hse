from pathlib import Path
import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import os
os.chdir(Path(__file__).resolve().parents[1])
Path('results/tables').mkdir(parents=True, exist_ok=True)
Path('results/figures').mkdir(parents=True, exist_ok=True)
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

CFGS = ['full', 'no_fbam', 'no_scln']
LABELS = {'full': 'FBAM+SCLN', 'no_fbam': 'SCLN only', 'no_scln': 'FBAM only'}
rows = []
for name in CFGS:
    ckpt = torch.load(f'checkpoints/adftd_{name}.pt', map_location='cpu', weights_only=True)
    val = float(ckpt['best_val_acc'])
    npar = int(ckpt['n_params'])
    with np.load(f'results/zero_shot_{name}.npz') as data:
        y, pred = data['ys'].ravel(), data['preds'].ravel()
        if name == CFGS[0]:
            reference = y.copy()
            majority = np.unique(y, return_counts=True)[1].max() / len(y)
        np.testing.assert_array_equal(reference, y)
        zs_acc = accuracy_score(y, pred)
        zs_f1 = f1_score(y, pred, average='macro', zero_division=0)
        np.testing.assert_allclose([zs_acc, zs_f1], [data['acc'], data['f1']])
        np.testing.assert_array_equal(confusion_matrix(y, pred), data['cm'])
    rows.append({'config': name, 'label': LABELS[name], 'n_params': npar,
                 'val_acc_source': val, 'zs_acc_target': zs_acc, 'zs_f1_target': zs_f1})
    print(f'{name:10s}: params={npar:,} | val={val:.4f} | zs={zs_acc:.4f} (f1={zs_f1:.4f})')

df = pd.DataFrame(rows)
df['delta_zs_vs_full'] = df['zs_acc_target'] - df.loc[df['config']=='full','zs_acc_target'].iloc[0]
df.to_csv('results/tables/zero_shot.csv', index=False)
print('\nSaved: results/tables/zero_shot.csv')


fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(df)); w = 0.35
ax.bar(x - w/2, df['val_acc_source'], w, label='ADFTD (validation)', color='#4C72B0')
ax.bar(x + w/2, df['zs_acc_target'], w, label='APAVA (target, zero-shot)', color='#DD8452')
ax.set_xticks(x); ax.set_xticklabels(df['label'])
ax.axhline(majority, color='gray', linestyle='--', alpha=0.7, label=f'APAVA majority ({majority:.2%})')
ax.set_ylabel('Accuracy'); ax.set_ylim(0, 0.85)
ax.set_title('BioFormer: ADFTD→APAVA zero-shot (FBAM/SCLN ablation)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5,-0.08), ncol=3, fontsize=8); ax.grid(axis='y', alpha=0.3)
for i, (s, t) in enumerate(zip(df['val_acc_source'], df['zs_acc_target'])):
    ax.text(i-w/2, s+0.01, f'{s:.3f}', ha='center', fontsize=9)
    ax.text(i+w/2, t+0.01, f'{t:.3f}', ha='center', fontsize=9)
plt.tight_layout(); plt.savefig('results/figures/zero_shot.png', dpi=150); plt.close()


fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, name in zip(axes, CFGS):
    z = np.load(f'results/zero_shot_{name}.npz')
    cm = z['cm']
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks([0,1]); ax.set_yticks([0,1])
    ax.set_xticklabels(['pred HC','pred AD']); ax.set_yticklabels(['true HC','true AD'])
    ax.set_title(f'{LABELS[name]}\nacc={z["acc"]:.4f}')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i,j]), ha='center', va='center',
                    color='white' if cm[i,j] > (cm.max()+cm.min())/2 else 'black', fontsize=14)
plt.tight_layout(); plt.savefig('results/figures/confusion_matrices.png', dpi=150); plt.close()
print('Saved: results/figures/{zero_shot,confusion_matrices}.png')
