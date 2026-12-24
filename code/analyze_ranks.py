import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from torch.nn import ModuleList
from sklearn.preprocessing import StandardScaler
from sktime.datasets import load_UCR_UEA_dataset
from iTransformer_local import Model as ITModel
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

TARGET_LEN = 160
EPSILONS = [1e-1, 1e-2, 1e-3]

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

def numerical_rank(H, eps):
    M = H.reshape(-1, H.shape[-1]).float()
    S = torch.linalg.svdvals(M)
    S_rel = (S / S[0]).cpu().numpy()
    return int((S_rel >= eps).sum()), S_rel

def _unwrap(o):
    return o[0] if isinstance(o, (tuple, list)) else o

def main():
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load('checkpoints/itransformer_pems_sf.pt', map_location='cpu')
    cfg = SimpleNamespace(**ckpt['config'])
    model = ITModel(cfg).to(dev)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"loaded checkpoint, val_acc={ckpt['val_acc']:.4f}")


    X_tr_df, _ = load_UCR_UEA_dataset('PEMS-SF', split='train', return_X_y=True)
    X_tr = resize(df_to_numpy(X_tr_df), TARGET_LEN)
    X_val = X_tr[ckpt['val_idx']]
    X_tr = X_tr[ckpt['train_idx']]
    scaler = StandardScaler()
    n_te = X_val.shape[0]
    scaler.fit(X_tr.transpose(0, 2, 1).reshape(-1, X_tr.shape[1]))
    X_val = scaler.transform(X_val.transpose(0, 2, 1).reshape(-1, X_val.shape[1]))
    X_val = X_val.reshape(n_te, TARGET_LEN, -1).transpose(0, 2, 1).astype(np.float32)
    xb = torch.tensor(X_val).to(dev).permute(0, 2, 1)


    module_list = None
    for m in model.encoder.modules():
        if isinstance(m, ModuleList) and len(m) > 0:
            module_list = m
            break
    if module_list is None:
        raise RuntimeError("ModuleList не найден в model.encoder")
    print(f"encoder layers: {len(module_list)}")


    emb_out = []
    layer_outs = []
    hooks = []
    hooks.append(model.enc_embedding.register_forward_hook(
        lambda m, i, o: emb_out.append(_unwrap(o).detach())))
    for layer in module_list:
        hooks.append(layer.register_forward_hook(
            lambda m, i, o: layer_outs.append(_unwrap(o).detach())))

    with torch.no_grad():
        _ = model(xb, None, None, None)
    for h in hooks:
        h.remove()

    inter = emb_out + layer_outs
    print(f"captured {len(inter)} tensors: emb + {len(layer_outs)} layers")
    for i, t in enumerate(inter):
        print(f"  [{i}] shape={tuple(t.shape)}")


    rows, spectra = [], {}
    print("\nlayer  " + "  ".join(f"r({e:g})" for e in EPSILONS))
    for l, H in enumerate(inter):
        row = {'layer': l}
        for e in EPSILONS:
            r, _ = numerical_rank(H, e)
            row[f'r_{e:g}'] = r
        rows.append(row)
        _, s = numerical_rank(H, 0)
        spectra[l] = s[:60]
        print(f"  {l:2d}    " + "  ".join(f"{row[f'r_{e:g}']:5d}" for e in EPSILONS))

    os.makedirs('results/validation/tables', exist_ok=True)
    pd.DataFrame(rows).to_csv('results/validation/tables/rank_structure.csv', index=False)

    os.makedirs('results/validation/figures', exist_ok=True)
    L = len(inter) - 1
    fig, ax = plt.subplots(figsize=(8, 5))
    for l in [0, 1, max(0, L-1), L]:
        if l in spectra:
            ax.plot(range(1, len(spectra[l])+1), spectra[l], 'o-',
                    label=f'layer {l}', markersize=3)
    ax.set_xlabel('singular value index'); ax.set_ylabel('S/S[0]')
    ax.set_title('PEMS-SF: нормированные сингулярные спектры')
    ax.set_yscale('log'); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig('results/validation/figures/singular_spectra.png', dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    df = pd.DataFrame(rows)
    for e in EPSILONS:
        ax.plot(df['layer'], df[f'r_{e:g}'], 'o-', label=f'epsilon={e:g}')
    ax.set_xlabel('layer'); ax.set_ylabel('numerical rank')
    ax.set_title('PEMS-SF: численный ранг vs глубина')
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig('results/validation/figures/rank_vs_layer.png', dpi=150); plt.close()

    print("\nSaved: results/validation/tables/rank_structure.csv, results/validation/figures/*.png")

if __name__ == '__main__':
    main()
