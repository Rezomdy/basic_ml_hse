from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent / 'results'
data = pd.read_csv(root / 'tables/missing.csv')
fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
for ax, metric in zip(axes, ['cmae', 'cmse']):
    for model, rows in data.groupby('model'):
        ax.plot(100*rows.ratio, rows[metric], 'o-', label=model)
    ax.set(xlabel='Доля скрытых измерений, %', ylabel=metric.upper())
    ax.grid(alpha=0.25)
    ax.legend()
fig.suptitle('METR-LA · Случайные пропуски отдельных измерений')
fig.savefig(root / 'figures/missing_sensors.png', dpi=150)
