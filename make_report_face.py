#!/usr/bin/env python

import glob
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DATASET = 'FaceDetection'
N_CHANNELS = 144
SEQ_LEN = 62
N_CLASSES = 2
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 4712, 1178, 3524


ROOT = Path(__file__).resolve().parent / 'results/face_detection'
LOGS_DIR   = os.path.join(ROOT, 'logs')
TABLES_DIR = os.path.join(ROOT, 'tables')
FIG_DIR    = os.path.join(ROOT, 'figures')
REPORT_DIR = os.path.join(ROOT, 'reports')
for d in (TABLES_DIR, FIG_DIR, REPORT_DIR):
    os.makedirs(d, exist_ok=True)


VARIANT_ORDER = ['full_K13', 'cnn1d', 'no_imp', 'no_multiscale', 'K5', 'K47']
VARIANT_LABEL = {
    'full_K13':      'EdgeMTSC (K=13)',
    'cnn1d':         'CNN1D (baseline)',
    'no_imp':        'EdgeMTSC -IMP',
    'no_multiscale': 'EdgeMTSC -MultiScale',
    'K5':            'EdgeMTSC (K=5)',
    'K47':           'EdgeMTSC (K=47)',
}
VARIANT_MODEL = {
    'full_K13': 'EdgeMTSC', 'no_imp': 'EdgeMTSC', 'no_multiscale': 'EdgeMTSC',
    'K5': 'EdgeMTSC', 'K47': 'EdgeMTSC', 'cnn1d': 'CNN1D',
}

LOG_PATTERNS = [
    (re.compile(r'^face_edgemtsc_k13_seed(\d+)\.log$'), 'full_K13'),
    (re.compile(r'^face_cnn1d_seed(\d+)\.log$'),        'cnn1d'),
    (re.compile(r'^face_abl_no_imp\.log$'),             'no_imp'),
    (re.compile(r'^face_abl_no_ms\.log$'),              'no_multiscale'),
    (re.compile(r'^face_abl_k5\.log$'),                 'K5'),
    (re.compile(r'^face_abl_k47(?:_s(\d+))?\.log$'),     'K47'),
]


def classify_log(name):
    for pat, variant in LOG_PATTERNS:
        m = pat.match(name)
        if not m:
            continue

        if m.groups() and m.group(1):
            try:
                return variant, int(m.group(1))
            except (ValueError, TypeError):
                pass

        return variant, 42
    return None

def parse_log(path):
    try:
        with open(path, encoding='utf-8', errors='ignore') as f:
            content = f.read()
    except Exception:
        return None
    valid = [ln for ln in content.splitlines() if '"round": "valid-iter"' in ln]
    if not valid:
        return None
    last = valid[-1]
    metrics = {}
    for key in ('acc', 'bacc', 'f1_macro', 'f1_micro', 'loss'):
        m = re.search(r'"' + key + r'":\s*([-\d.]+|nan)', last)
        if m:
            try:
                metrics[key] = float(m.group(1))
            except ValueError:
                metrics[key] = float('nan')
    np_match = re.search(r'n_params:\s*([\d,]+)', content)
    n_params = int(np_match.group(1).replace(',', '')) if np_match else None
    tests = [ln for ln in content.splitlines() if '"round": "test-final"' in ln]
    if tests:
        import json
        test = json.loads(tests[-1])
        metrics.update({f'test_{key}': test[key] for key in ('acc', 'f1_macro')})
    return {**metrics, 'n_params': n_params}


def build_tables():
    log_paths = sorted(glob.glob(os.path.join(LOGS_DIR, '*.log')))
    if not log_paths:
        raise SystemExit('Нет логов в ' + LOGS_DIR)
    rows = []
    for path in log_paths:
        name = os.path.basename(path)
        cls = classify_log(name)
        if cls is None:
            continue
        variant, seed = cls
        m = parse_log(path)
        if m is None:
            print('WARN: ' + name + ' — нет valid-iter, пропуск')
            continue
        rows.append({'variant': variant, 'model': VARIANT_MODEL[variant], 'seed': seed, **m})
    if not rows:
        raise SystemExit('Ни один лог не содержит метрик')
    df = pd.DataFrame(rows).sort_values(['variant', 'seed']).reset_index(drop=True)
    df.to_csv(os.path.join(TABLES_DIR, 'main.csv'), index=False)

    if 'test_acc' in df:
        df.dropna(subset=['test_acc'])[['variant','seed','test_acc','test_f1_macro']].to_csv(
            os.path.join(TABLES_DIR, 'test.csv'), index=False)
    agg = (df.groupby(['variant', 'model'])
             .agg(n_seeds=('seed', 'count'),
                  acc_mean=('acc', 'mean'),
                  acc_std=('acc', 'std'),
                  f1_macro_mean=('f1_macro', 'mean'),
                  loss_mean=('loss', 'mean'),
                  n_params=('n_params', 'first'))
             .reset_index())
    agg['order'] = agg['variant'].apply(lambda v: VARIANT_ORDER.index(v) if v in VARIANT_ORDER else 99)
    agg = agg.sort_values('order').drop(columns='order').reset_index(drop=True)
    agg.to_csv(os.path.join(TABLES_DIR, 'main_agg.csv'), index=False)

    ref = df.loc[df.variant == 'full_K13', ['seed', 'acc']].rename(columns={'acc':'reference'})
    paired = df[df.variant != 'cnn1d'].merge(ref, on='seed', validate='many_to_one')
    paired['delta'] = paired.acc - paired.reference
    stats = paired.groupby('variant').agg(
        paired_seeds=('seed', lambda values: ','.join(map(str, sorted(values)))),
        paired_acc=('acc', 'mean'), reference_acc=('reference', 'mean'),
        delta_acc_vs_full=('delta', 'mean'))
    abl = agg.join(stats, on='variant', how='inner')
    abl.to_csv(os.path.join(TABLES_DIR, 'ablations.csv'), index=False)

    print('OK: ' + str(len(df)) + ' прогонов -> main.csv')
    print('OK: ' + str(len(agg)) + ' вариантов -> main_agg.csv')
    print('OK: ' + str(len(abl)) + ' абляций -> ablations.csv')
    return df, agg, abl


def plot_main(agg, out_path):
    sub = agg[agg['variant'].isin(['full_K13', 'cnn1d'])]
    if sub.empty:
        print('WARN: plot_main — нет данных')
        return
    labels = [VARIANT_LABEL[v] for v in sub['variant']]
    acc    = sub['acc_mean'].values
    acc_s  = sub['acc_std'].fillna(0).values
    f1     = sub['f1_macro_mean'].values
    params = sub['n_params'].values

    x = np.arange(len(sub))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.bar(x - w/2, acc, w, yerr=acc_s, capsize=4, label='Accuracy', color='#4C72B0')
    ax.bar(x + w/2, f1,  w,                label='F1 (macro)', color='#DD8452')
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Score')
    ax.set_title(DATASET + ': EdgeMTSC vs baseline')
    ax.set_ylim(0, 1.05)
    ax.legend(loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    for i, (a, p) in enumerate(zip(acc, params)):
        p_str = ''
        if pd.notna(p):
            p_str = ' (' + '{:.1f}'.format(p / 1000) + 'K)'
        ax.text(x[i], max(acc[i], f1[i]) + 0.05, '{:.3f}'.format(a) + p_str,
                ha='center', fontsize=9)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print('OK: ' + out_path)


def plot_ablations(abl, out_path):
    if abl.empty:
        print('WARN: plot_ablations — нет данных'); return
    labels = [VARIANT_LABEL[v] for v in abl['variant']]
    y = np.arange(len(abl))
    fig, ax = plt.subplots(figsize=(9, 4))
    delta = abl.delta_acc_vs_full.to_numpy() * 100
    bars = ax.barh(y, delta, color=np.where(delta < 0, '#b65242', '#247b79'))
    ax.set_yticks(y, [f"{label}  (n={len(seeds.split(','))})" for label,seeds in zip(labels,abl.paired_seeds)])
    ax.axvline(0, color='gray', linewidth=1)
    ax.bar_label(bars, fmt='%+.2f', padding=4)
    ax.set_xlim(min(delta)-2, max(delta)+2)
    ax.set_xlabel('Разница точности с K=13 на общих seed, п. п.')
    ax.set_title(DATASET)
    ax.invert_yaxis()
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print('OK: ' + out_path)


def plot_params_vs_acc(agg, out_path):
    sub = agg.dropna(subset=['n_params', 'acc_mean'])
    if sub.empty:
        print('WARN: plot_params_vs_acc — нет данных'); return
    fig, ax = plt.subplots(figsize=(7, 5))
    for _, r in sub.iterrows():
        marker = 's' if r['variant'] == 'cnn1d' else 'o'
        color = '#DD8452' if r['variant'] == 'cnn1d' else '#4C72B0'
        ax.scatter(r['n_params'], r['acc_mean'], s=120, marker=marker, color=color,
                   edgecolors='black', linewidth=0.5, zorder=3)
        ax.annotate(VARIANT_LABEL[r['variant']], (r['n_params'], r['acc_mean']),
                    textcoords='offset points', xytext=(8, 4), fontsize=8)
    ax.set_xlabel('Число параметров')
    ax.set_ylabel('Accuracy')
    ax.set_title(DATASET + ': качество vs размер')
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)
    print('OK: ' + out_path)



def make_report(agg, abl, out_path):
    lines = [f'# {DATASET} — сводка по журналам', '',
             'Метрики валидации. Разности рассчитаны только по общим seed.', '',
             '| Модель | Запуски | Точность | Macro-F1 | Δ, п. п. | Общие seed |',
             '|---|---:|---:|---:|---:|---|']
    pairs = abl.set_index('variant')
    for row in agg.itertuples():
        delta, seeds = '—', '—'
        if row.variant in pairs.index:
            pair = pairs.loc[row.variant]
            delta, seeds = f'{100*pair.delta_acc_vs_full:+.2f}', pair.paired_seeds
        lines.append(f'| {VARIANT_LABEL[row.variant]} | {row.n_seeds} | {row.acc_mean:.2%} | {row.f1_macro_mean:.4f} | {delta} | {seeds} |')
    lines.extend(['', '![Сравнение](../figures/ablations.png)', '', '[Подробный отчёт](report.md)'])
    Path(out_path).write_text(chr(10).join(lines) + chr(10), encoding='utf8')


def main():
    print('Читаю логи из ' + LOGS_DIR)
    df, agg, abl = build_tables()
    print('')
    print('Строю графики...')
    plot_main(agg,             os.path.join(FIG_DIR, 'main_metrics.png'))
    plot_ablations(abl,        os.path.join(FIG_DIR, 'ablations.png'))
    plot_params_vs_acc(agg,    os.path.join(FIG_DIR, 'params_vs_acc.png'))
    print('')
    print('Генерирую report_auto.md...')
    make_report(agg, abl, os.path.join(REPORT_DIR, 'report_auto.md'))
    print('')
    print('Готово.')


if __name__ == '__main__':
    main()
