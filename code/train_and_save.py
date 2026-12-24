from sklearn.model_selection import train_test_split
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from types import SimpleNamespace
from torch.utils.data import DataLoader, TensorDataset
from sktime.datasets import load_UCR_UEA_dataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score
from iTransformer_local import Model as ITModel

TARGET_LEN = 160
N_CLASSES = 7
SEED = 42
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

def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    X_tr_df, y_tr = load_UCR_UEA_dataset('PEMS-SF', split='train', return_X_y=True)
    X_tr = resize(df_to_numpy(X_tr_df), TARGET_LEN)
    le = LabelEncoder()
    y_tr = le.fit_transform(np.asarray(y_tr)).astype(np.int64)

    train_idx, val_idx = train_test_split(
        np.arange(len(y_tr)), stratify=y_tr, test_size=0.2, random_state=42)
    X_val, y_val = X_tr[val_idx], y_tr[val_idx]
    X_tr, y_tr = X_tr[train_idx], y_tr[train_idx]
    scaler = StandardScaler()
    X_tr_flat = X_tr.transpose(0, 2, 1).reshape(-1, X_tr.shape[1])
    scaler.fit(X_tr_flat)
    X_val = scaler.transform(X_val.transpose(0, 2, 1).reshape(-1, X_val.shape[1]))
    X_val = X_val.reshape(len(y_val), TARGET_LEN, -1).transpose(0, 2, 1).astype(np.float32)
    X_tr = scaler.transform(X_tr_flat).reshape(X_tr.shape[0], TARGET_LEN, -1).transpose(0, 2, 1).astype(np.float32)

    cfg = SimpleNamespace(
        task_name='classification', features='M',
        seq_len=TARGET_LEN, pred_len=TARGET_LEN, use_norm=0,
        enc_in=X_tr.shape[1], dec_in=X_tr.shape[1], c_out=X_tr.shape[1],
        d_model=128, n_heads=8, e_layers=2, d_layers=1, d_ff=256,
        dropout=0.1, embed='timeF', freq='t', activation='gelu',
        factor=1, output_attention=False, distil=True, moving_avg=25,
        num_class=N_CLASSES,
    )
    model = ITModel(cfg).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    dl = DataLoader(TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr)), batch_size=32, shuffle=True)

    best_acc, best_state = -1.0, None
    for ep in range(EPOCHS):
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
            acc = accuracy_score(y_val, out.argmax(1).cpu().numpy())
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"epoch {ep+1}: new best acc={best_acc:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save({'state_dict': best_state, 'config': vars(cfg), 'val_acc': best_acc, 'train_idx': train_idx.tolist(), 'val_idx': val_idx.tolist()}, 'checkpoints/itransformer_pems_sf.pt')
    print(f"Best validation accuracy: {best_acc:.4f} -> checkpoints/itransformer_pems_sf.pt")

if __name__ == '__main__':
    main()
