import os, sys, argparse
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import torch
from types import SimpleNamespace
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from models.BioFormer import Model as BioFormer
from code.data_utils import load_dataset, make_loader

def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out', required=True)
    return p.parse_args()

def main():
    a = parse()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    ckpt = torch.load(a.ckpt, map_location='cpu')
    cfg = SimpleNamespace(**ckpt['config'])
    model = BioFormer(cfg).to(dev)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f'Loaded: {a.ckpt} (val_acc={ckpt["best_val_acc"]:.4f}, n_params={ckpt["n_params"]:,})')

    print('Loading APAVA (target)...')
    X, y, _ = load_dataset('dataset/APAVA')
    print(f'  target: {X.shape}, AD={int((y==1).sum())}, HC={int((y==0).sum())}')

    loader = make_loader(X, y, batch_size=64, shuffle=False)
    preds, ys = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(dev)
            out = model(xb, None, None, None)
            preds.append(out.argmax(1).cpu().numpy()); ys.append(yb.numpy())
    preds = np.concatenate(preds); ys = np.concatenate(ys)
    acc = accuracy_score(ys, preds)
    f1 = f1_score(ys, preds, average='macro', zero_division=0)
    cm = confusion_matrix(ys, preds, labels=[0, 1])
    print(f'\nZero-shot APAVA: acc={acc:.4f}  f1_macro={f1:.4f}')
    print(f'Confusion matrix (rows=true HC/AD, cols=pred HC/AD):\n{cm}')

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    np.savez(a.out, acc=acc, f1=f1, cm=cm, preds=preds, ys=ys)
    print(f'Saved: {a.out}.npz')

if __name__ == '__main__':
    main()
