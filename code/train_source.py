import os, sys, argparse, time
sys.path.insert(0, os.path.abspath('.'))

import numpy as np
import torch
import torch.nn as nn
from types import SimpleNamespace
from sklearn.metrics import accuracy_score, f1_score
from models.BioFormer import Model as BioFormer
from code.data_utils import (load_dataset, subject_split, subsample_per_subject,
                              make_loader)

def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--use_fbd', action='store_true')
    p.add_argument('--mag_learning', action='store_true')
    p.add_argument('--phase_learning', action='store_true')
    p.add_argument('--use_assln', type=float, default=0.0)
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--bs', type=int, default=32)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--max_per_subj', type=int, default=500)
    p.add_argument('--seq_len', type=int, default=256)
    p.add_argument('--num_class', type=int, default=2)
    p.add_argument('--out', required=True)
    return p.parse_args()

def main():
    a = parse()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(42); np.random.seed(42)

    print('Loading ADFTD...')
    X, y, subj = load_dataset('dataset/ADFTD')
    print(f'  raw: {X.shape}, AD={int((y==1).sum())}, HC={int((y==0).sum())}')
    X, y, subj = subsample_per_subject(X, y, subj, a.max_per_subj)
    print(f'  subsampled: {X.shape}')

    tr_mask, val_mask = subject_split(subj, val_frac=0.2, seed=42)
    print(f'  train {tr_mask.sum()} | val {val_mask.sum()}')
    tr_loader  = make_loader(X[tr_mask], y[tr_mask], a.bs, shuffle=True)
    val_loader = make_loader(X[val_mask], y[val_mask], a.bs, shuffle=False)

    cfg = SimpleNamespace(
        task_name='classification', seq_len=a.seq_len, enc_in=16,
        d_model=128, d_ff=256, e_layers=6, n_heads=8, dropout=0.1,
        factor=1, activation='gelu', output_attention=False,
        augmentations='scale0.1,drop0.25',
        use_FBD=a.use_fbd, mag_learning=a.mag_learning,
        phase_learning=a.phase_learning, use_ASSLN=a.use_assln,
        num_class=a.num_class,
    )
    model = BioFormer(cfg).to(dev)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  BioFormer params: {n_params:,}')

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    best_val, best_state = 0.0, None
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        tr_loss, n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            out = model(xb, None, None, None)
            loss = crit(out, yb)
            loss.backward(); opt.step()
            tr_loss += loss.item() * yb.size(0); n += yb.size(0)

        model.eval(); preds, ys = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(dev)
                out = model(xb, None, None, None)
                preds.append(out.argmax(1).cpu().numpy()); ys.append(yb.numpy())
        preds = np.concatenate(preds); ys = np.concatenate(ys)
        val_acc = accuracy_score(ys, preds)
        val_f1 = f1_score(ys, preds, average='macro', zero_division=0)
        marker = ''
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            marker = ' *'
        print(f'ep {ep:2d}: train_loss={tr_loss/n:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}{marker}')

    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    torch.save({'state_dict': best_state, 'config': vars(cfg),
                'best_val_acc': best_val, 'n_params': n_params}, a.out)
    print(f'\nBest val_acc={best_val:.4f}, time={time.time()-t0:.1f}s')
    print(f'Saved: {a.out}')

if __name__ == '__main__':
    main()
