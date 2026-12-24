import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.makedirs('results/pems_sf/figures', exist_ok=True)
df = pd.read_csv('results/pems_sf/all_results.csv')
bl = pd.read_csv('results/pems_sf/baseline_itransformer.csv')
bl_mean = bl['acc'].mean()
bl_std = bl['acc'].std()


fig, ax = plt.subplots(figsize=(10, 5))
best_per_config = df.groupby('config')['acc'].max()
labels = ['iTransformer\n(baseline)'] + list(best_per_config.index)
values = [bl_mean] + list(best_per_config.values)
colors = ['#DD8452'] + ['#4C72B0'] * len(best_per_config)
bars = ax.bar(range(len(labels)), values, color=colors,
              yerr=[bl_std] + [0]*len(best_per_config), capsize=4)
ax.set_xticks(range(len(labels)))
ax.set_xticklabels(labels, fontsize=9)
ax.set_ylabel('Accuracy')
ax.set_title('PEMS-SF: iTransformer (с нуля) vs Mantis (frozen)')
ax.axhline(bl_mean, color='gray', linestyle='--', alpha=0.5)
for b, v in zip(bars, values):
    ax.text(b.get_x() + b.get_width()/2, v + 0.005, f'{v:.4f}',
            ha='center', fontsize=9)
ax.set_ylim(0.7, 0.9)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('results/pems_sf/figures/main_comparison.png', dpi=150)
plt.close()


fig, ax = plt.subplots(figsize=(8, 5))
piv = df[df['type']=='layer'].pivot_table(index='key', columns='config', values='acc')
for config in piv.columns:
    ax.plot(piv.index, piv[config], 'o-', label=config, linewidth=1.5)
ax.set_xlabel('Layer')
ax.set_ylabel('Accuracy (combined)')
ax.set_title('PEMS-SF: перебор слоёв Mantis')
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('results/pems_sf/figures/layers.png', dpi=150)
plt.close()


fig, ax = plt.subplots(figsize=(9, 5))
piv = df[df['type']=='token'].pivot_table(index='key', columns='config', values='acc')
piv.plot(kind='bar', ax=ax, color=['#4C72B0','#DD8452','#55A868','#8172B2'])
ax.set_ylabel('Accuracy')
ax.set_title('PEMS-SF: абляция output_token')
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('results/pems_sf/figures/tokens.png', dpi=150)
plt.close()

print("Saved 3 figures to results/pems_sf/figures/")
