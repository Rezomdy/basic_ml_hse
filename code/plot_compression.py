import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import os

os.makedirs('results/validation/figures', exist_ok=True)
df = pd.read_csv('results/validation/tables/compression.csv').rename(columns={'val_acc':'acc'})

base_acc = df[df['strategy']=='none']['acc'].iloc[0]


fig, ax = plt.subplots(figsize=(8, 5))
uni = df[df['strategy']=='uniform'].copy()
uni['avg_rank'] = uni['avg_rank'].astype(float)
ax.plot(uni['avg_rank'], uni['acc'], 'o-', label='uniform', linewidth=2, markersize=8)

for _, r in df[df['strategy'].isin(['flow','inverse'])].iterrows():
    color = '#55A868' if r['strategy']=='flow' else '#C44E52'
    marker = '*' if r['strategy']=='flow' else 'X'
    ax.scatter(float(r['avg_rank']), r['acc'], s=200, color=color,
               marker=marker, label=f"{r['strategy']} ({r['rank_desc']})",
               edgecolors='black', linewidth=0.5, zorder=5)
    ax.annotate(f"{r['acc']:.4f}", (float(r['avg_rank']), r['acc']),
                textcoords='offset points', xytext=(8, 6), fontsize=10)

ax.axhline(base_acc, color='gray', linestyle='--', alpha=0.6,
           label=f'baseline ({base_acc:.4f})')
ax.set_xlabel('Average rank')
ax.set_ylabel('Validation accuracy')
ax.set_title('PEMS-SF: сжатие attention — uniform vs flow-of-ranks')
ax.legend(fontsize=9); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('results/validation/figures/accuracy_vs_rank.png', dpi=150); plt.close()


fig, ax = plt.subplots(figsize=(10, 5))
labels = df['strategy'] + ' ' + df['rank_desc']
colors = ['#888888' if s=='none' else '#4C72B0' if s=='uniform'
          else '#55A868' if s=='flow' else '#C44E52'
          for s in df['strategy']]
bars = ax.bar(range(len(df)), df['acc'], color=colors)
ax.set_xticks(range(len(df)))
ax.set_xticklabels(labels, rotation=30, ha='right', fontsize=8)
ax.set_ylabel('Validation accuracy')
ax.set_title('PEMS-SF: все стратегии сжатия')
ax.axhline(base_acc, color='gray', linestyle='--', alpha=0.5)
for b, v in zip(bars, df['acc']):
    ax.text(b.get_x()+b.get_width()/2, v+0.003, f'{v:.3f}', ha='center', fontsize=8)
ax.set_ylim(0, 1.06); ax.grid(axis='y', alpha=0.3)
plt.tight_layout(); plt.savefig('results/validation/figures/compression_summary.png', dpi=150); plt.close()

print("Saved 2 figures")
