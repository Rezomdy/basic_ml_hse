import re
import pandas as pd

RUNS = [
    ('160_pca_5',   'results_pems_final.log'),
    ('512_pca_5',   'results_pems_512.log'),
    ('160_svd_5',   'results_pems_svd.log'),
    ('160_pca_10',  'results_pems_ch10.log'),
]

rows = []
for config, path in RUNS:
    try:
        with open(path, encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print(f"SKIP {path}")
        continue


    if "Selection split: validation" in text:
        raise ValueError("Validation runs are stored separately in results/pems_sf/validation")
    for m in re.finditer(r'layer=(\d+): acc=([\d.]+)', text):
        rows.append({'config': config, 'type': 'layer',
                     'key': int(m.group(1)), 'acc': float(m.group(2))})

    for m in re.finditer(r'token=(\w+): acc=([\d.]+)', text):
        rows.append({'config': config, 'type': 'token',
                     'key': m.group(1), 'acc': float(m.group(2))})


df = pd.DataFrame(rows)
df.to_csv('results/pems_sf/all_results.csv', index=False)


print("=== Слои (combined) ===")
piv = df[df['type']=='layer'].pivot_table(index='key', columns='config', values='acc')
print(piv.to_string())

print("\n=== Токены ===")
piv = df[df['type']=='token'].pivot_table(index='key', columns='config', values='acc')
print(piv.to_string())

print("\n=== Лучший по конфигурации ===")
for config in df['config'].unique():
    sub = df[df['config']==config]
    best = sub.loc[sub['acc'].idxmax()]
    print(f"  {config}: {best['type']}={best['key']} -> {best['acc']:.4f}")


try:
    bl = pd.read_csv('results/pems_sf/baseline_itransformer.csv')
    print(f"\n=== iTransformer baseline ===")
    print(f"  mean ± std: {bl['acc'].mean():.4f} ± {bl['acc'].std():.4f}")
except FileNotFoundError:
    print("\nBaseline CSV не найден")

print("\nSaved: results/pems_sf/all_results.csv")
