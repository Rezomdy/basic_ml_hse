from sklearn.model_selection import train_test_split
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset
from sktime.datasets import load_UCR_UEA_dataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

from iTransformer_local import Model as ITModel

TARGET_LEN = 160
N_CLASSES = 7
SEEDS = (42, 123, 2024)
EPOCHS = 50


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


def build_model(seq_len, C, n_classes,
                d_model=128, n_heads=8, e_layers=2, d_ff=256, dropout=0.1):

    cfg = SimpleNamespace(
        task_name='classification', features='M',
        seq_len=seq_len, pred_len=seq_len, use_norm=0,
        enc_in=C, dec_in=C, c_out=C,
        d_model=d_model, n_heads=n_heads,
        e_layers=e_layers, d_layers=1, d_ff=d_ff,
        dropout=dropout, embed='timeF', freq='t',
        activation='gelu', factor=1, output_attention=False,
        distil=True, moving_avg=25,
        num_class=n_classes,
    )
    return ITModel(cfg)


def train_one(seed, X_tr, y_tr, X_val, y_val, X_te, y_te):
    torch.manual_seed(seed); np.random.seed(seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = build_model(X_tr.shape[2], X_tr.shape[1], N_CLASSES).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)),
                    batch_size=32, shuffle=True)
    best_acc = -1.0
    for epoch in range(EPOCHS):
        model.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            out = model(xb.permute(0, 2, 1), None, None, None)
            crit(out, yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            out = model(torch.tensor(X_val).to(dev).permute(0, 2, 1), None, None, None)
            pred = out.argmax(1).cpu().numpy()
        acc = accuracy_score(y_val, pred)
        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(best_state)
    with torch.no_grad():
        out = model(torch.tensor(X_te).to(dev).permute(0, 2, 1), None, None, None)
    return accuracy_score(y_te, out.argmax(1).cpu().numpy()), best_acc


def main():
    print(f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}")
    X_tr_df, y_tr = load_UCR_UEA_dataset('PEMS-SF', split='train', return_X_y=True)
    X_te_df, y_te = load_UCR_UEA_dataset('PEMS-SF', split='test',  return_X_y=True)

    X_tr = resize(df_to_numpy(X_tr_df), TARGET_LEN)
    X_te = resize(df_to_numpy(X_te_df), TARGET_LEN)
    le = LabelEncoder()
    y_tr = le.fit_transform(np.asarray(y_tr)).astype(np.int64)
    y_te = le.transform(np.asarray(y_te)).astype(np.int64)
    print(f"classes: {le.classes_}")
    print(f"train {X_tr.shape}  test {X_te.shape}")

    train_idx, val_idx = train_test_split(
        np.arange(len(y_tr)), stratify=y_tr, test_size=0.2, random_state=42)
    X_val, y_val = X_tr[val_idx], y_tr[val_idx]
    X_tr, y_tr = X_tr[train_idx], y_tr[train_idx]
    scaler = StandardScaler()
    X_tr_flat = X_tr.transpose(0, 2, 1).reshape(-1, X_tr.shape[1])
    scaler.fit(X_tr_flat)
    X_val = scaler.transform(X_val.transpose(0, 2, 1).reshape(-1, X_val.shape[1]))
    X_val = X_val.reshape(len(y_val), TARGET_LEN, -1).transpose(0, 2, 1).astype(np.float32)
    X_tr = scaler.transform(X_tr_flat).reshape(X_tr.shape[0], TARGET_LEN, -1)\
                  .transpose(0, 2, 1).astype(np.float32)
    X_te_flat = X_te.transpose(0, 2, 1).reshape(-1, X_te.shape[1])
    X_te = scaler.transform(X_te_flat).reshape(X_te.shape[0], TARGET_LEN, -1)\
                  .transpose(0, 2, 1).astype(np.float32)

    accs, val_accs = [], []
    for seed in SEEDS:
        acc, val_acc = train_one(seed, X_tr, y_tr, X_val, y_val, X_te, y_te)
        print(f"seed={seed}: acc={acc:.4f}")
        accs.append(acc)
        val_accs.append(val_acc)

    print(f"\niTransformer baseline: {np.mean(accs):.4f} +- {np.std(accs):.4f}")
    print(f"per seed: {[round(a,4) for a in accs]}")

    os.makedirs('results/pems_sf/validation', exist_ok=True)
    import pandas as pd
    pd.DataFrame({'seed': list(SEEDS), 'test_acc': accs, 'val_acc': val_accs}).to_csv(
        'results/pems_sf/validation/baseline_itransformer.csv', index=False)
    print("Saved: results/pems_sf/validation/baseline_itransformer.csv")


if __name__ == '__main__':
    main()
