import sys, os, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from sktime.datasets import load_UCR_UEA_dataset
from iTransformer_local import Model as ITModel
import pandas as pd

TARGET_LEN = 160
TARGET_NAMES = {'query_projection', 'key_projection', 'value_projection', 'out_projection'}


def df_to_numpy(df):
    n, c = df.shape
    L = len(df.iloc[0, 0].values)
    out = np.zeros((n, c, L), dtype=np.float32)
    for i in range(n):
        for j in range(c):
            out[i, j, :] = df.iloc[i, j].values[:L]
    return out


def resize(X, target_len):
    return F.interpolate(torch.tensor(X, dtype=torch.float32),
                         size=target_len, mode='linear', align_corners=False).numpy()


def find_attn_linears(model):
    targets = {}
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear):
            continue
        short = name.split('.')[-1]
        if short not in TARGET_NAMES:
            continue
        m_layer = re.search(r'attn_layers\.(\d+)\.', name)
        layer_idx = int(m_layer.group(1)) if m_layer else -1
        targets.setdefault(layer_idx, []).append((name, m))
    return targets


def evaluate(model, X_te, y_te, dev):
    model.eval()
    with torch.no_grad():
        out = model(torch.tensor(X_te).to(dev).permute(0, 2, 1), None, None, None)
    return accuracy_score(y_te, out.argmax(1).cpu().numpy())


@torch.no_grad()
def factorize(model, rank_map):
    targets = find_attn_linears(model)
    ranks = []
    for layer_idx, items in targets.items():
        rank = rank_map.get(layer_idx, rank_map.get('default'))
        for name, linear in items:
            weight = linear.weight
            u, values, vh = torch.linalg.svd(weight.float(), full_matrices=False)
            r = min(rank, len(values))
            if r < 1:
                raise ValueError(rank)
            left = nn.Linear(linear.in_features, r, bias=False).to(weight)
            right = nn.Linear(r, linear.out_features, bias=linear.bias is not None).to(weight)
            left.weight.copy_(vh[:r])
            right.weight.copy_(u[:, :r] * values[:r])
            if linear.bias is not None:
                right.bias.copy_(linear.bias)
            parent, key = name.rsplit('.', 1)
            setattr(model.get_submodule(parent), key, nn.Sequential(left, right))
            ranks.append(r)
    if not ranks:
        raise RuntimeError("Attention projections not found")
    return sum(ranks) / len(ranks)


def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load('checkpoints/itransformer_pems_sf.pt', map_location='cpu')
    cfg = SimpleNamespace(**ckpt['config'])
    state_dict = ckpt['state_dict']

    X_tr_df, y_tr = load_UCR_UEA_dataset('PEMS-SF', split='train', return_X_y=True)
    X_te_df, y_te = load_UCR_UEA_dataset('PEMS-SF', split='test',  return_X_y=True)
    X_tr = resize(df_to_numpy(X_tr_df), TARGET_LEN)
    X_te = resize(df_to_numpy(X_te_df), TARGET_LEN)
    le = LabelEncoder()
    _ = le.fit_transform(np.asarray(y_tr)); y_te = le.transform(np.asarray(y_te)).astype(np.int64)
    X_val, y_val = X_tr[ckpt['val_idx']], le.transform(np.asarray(y_tr))[ckpt['val_idx']]
    X_tr = X_tr[ckpt['train_idx']]
    scaler = StandardScaler()
    scaler.fit(X_tr.transpose(0, 2, 1).reshape(-1, X_tr.shape[1]))
    n_te = X_te.shape[0]
    X_te = scaler.transform(X_te.transpose(0, 2, 1).reshape(-1, X_te.shape[1]))
    X_te = X_te.reshape(n_te, TARGET_LEN, -1).transpose(0, 2, 1).astype(np.float32)

    X_val = scaler.transform(X_val.transpose(0, 2, 1).reshape(-1, X_val.shape[1]))
    X_val = X_val.reshape(len(y_val), TARGET_LEN, -1).transpose(0, 2, 1).astype(np.float32)

    def build(ranks):
        model = ITModel(cfg).to(dev)
        model.load_state_dict(state_dict)
        avg = factorize(model, ranks) if ranks else 0
        return model, avg

    plans = [('none', '-', None)]
    plans.extend(('uniform', f'r={r}', {'default': r}) for r in (4, 8, 16, 32, 64))
    plans.extend([('flow', '64->8', {0:64, 1:8}), ('inverse', '8->64', {0:8, 1:64})])
    rows = []
    for strategy, desc, ranks in plans:
        model, avg = build(ranks)
        rows.append(dict(strategy=strategy, rank_desc=desc, avg_rank=avg,
                         n_params=sum(p.numel() for p in model.parameters()),
                         val_acc=evaluate(model, X_val, y_val, dev)))
    winner = max(range(1, len(rows)), key=lambda i: rows[i]['val_acc'])
    for i in (0, winner):
        model, _ = build(plans[i][2])
        rows[i]['test_acc'] = evaluate(model, X_te, y_te, dev)
    os.makedirs('results/validation/tables', exist_ok=True)
    table = pd.DataFrame(rows)
    table.to_csv('results/validation/tables/compression.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
