import os
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sktime.datasets import load_UCR_UEA_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from mantis.architecture import MantisV1
from mantis.trainer import MantisTrainer
from mantis.adapters import MultichannelProjector

CKPT = "./models/Mantis-8M"
TARGET_LEN = 160
NEW_CHANNELS = 10
NUM_PATCHES = 32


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


def build_network(layer, token):
    return MantisV1(
        device='cuda',
        seq_len=TARGET_LEN,
        num_patches=NUM_PATCHES,
        return_transf_layer=layer,
        output_token=token,
    ).from_pretrained(CKPT)


def evaluate(Z_tr, Z_te, y_tr, y_te):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    clf.fit(Z_tr, y_tr)
    return clf.score(Z_te, y_te)


def main():
    print(f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}")

    print("Loading PEMS-SF...")
    X_tr_df, y_tr = load_UCR_UEA_dataset('PEMS-SF', split='train', return_X_y=True)
    X_te_df, y_te = load_UCR_UEA_dataset('PEMS-SF', split='test',  return_X_y=True)

    X_tr = resize(df_to_numpy(X_tr_df), TARGET_LEN)
    X_te = resize(df_to_numpy(X_te_df), TARGET_LEN)
    y_tr, y_te = np.asarray(y_tr), np.asarray(y_te)
    print(f"train {X_tr.shape}  test {X_te.shape}")

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr, y_tr, test_size=0.2, random_state=42, stratify=y_tr)
    print(f"Adapter (PCA {X_tr.shape[1]}->{NEW_CHANNELS})...")
    adapter = MultichannelProjector(new_num_channels=NEW_CHANNELS,
                                    patch_window_size=1, base_projector='pca')
    adapter.fit(X_tr)
    X_tr_a = adapter.transform(X_tr)
    X_val_a = adapter.transform(X_val)
    print(f"after adapter: {X_tr_a.shape} -> {X_val_a.shape}")

    print("Selection split: validation")
    results = []
    print("\n=== Layers (combined) ===")
    for layer in range(6):
        try:
            net = build_network(layer, 'combined')
            trainer = MantisTrainer(device='cuda', network=net)
            Z_tr = trainer.transform(X_tr_a)
            Z_val = trainer.transform(X_val_a)
            acc = evaluate(Z_tr, Z_val, y_tr, y_val)
            print(f"layer={layer}: acc={acc:.4f}")
            results.append({'layer': layer, 'token': 'combined', 'acc': acc})
        except Exception as e:
            print(f"layer={layer}: [FAIL] {type(e).__name__}: {e}")

    best = max(results, key=lambda r: r['acc']) if results else None
    if best:
        print(f"\n=== Token ablation on best layer {best['layer']} ===")
        for token in ('cls_token', 'mean_token'):
            try:
                net = build_network(best['layer'], token)
                trainer = MantisTrainer(device='cuda', network=net)
                Z_tr = trainer.transform(X_tr_a)
                Z_val = trainer.transform(X_val_a)
                acc = evaluate(Z_tr, Z_val, y_tr, y_val)
                print(f"token={token}: acc={acc:.4f}")
                results.append({'layer': best['layer'], 'token': token, 'acc': acc})
            except Exception as e:
                print(f"token={token}: [FAIL] {type(e).__name__}: {e}")

    if len(results) != 8:
        raise RuntimeError("Incomplete validation sweep")
    winner = max(results, key=lambda row: row['acc'])
    trainer = MantisTrainer(device='cuda', network=build_network(winner['layer'], winner['token']))
    test_acc = evaluate(trainer.transform(X_tr_a), trainer.transform(adapter.transform(X_te)), y_tr, y_te)
    folder = 'results/pems_sf/validation'
    os.makedirs(folder, exist_ok=True)
    table = pd.DataFrame(results).rename(columns={'acc':'val_acc'})
    table.loc[results.index(winner), 'test_acc'] = test_acc
    table.to_csv(f'{folder}/160_pca_10.csv', index=False)
    print(f"Selected {winner}, test accuracy={test_acc:.4f}")


if __name__ == '__main__':
    main()
