import glob, os, re
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def normalize_windows(X, eps=1e-6):

    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True) + eps
    return (X - mean) / std

def load_dataset(root):

    lab = np.load(f'{root}/Label/label.npy')
    features = []
    for sid, y in zip(lab[:, 1], lab[:, 0]):
        matches = glob.glob(f'{root}/Feature/*{int(sid):02d}*_data.npy') or \
                  glob.glob(f'{root}/Feature/{sid:03d}_data.npy')
        if not matches:
            matches = glob.glob(f'{root}/Feature/sub-{int(sid):03d}_data.npy')
        if not matches:
            raise FileNotFoundError(f'no data for subject {sid} in {root}/Feature')
        X = np.load(matches[0]).astype(np.float32)
        y_subj = np.full(X.shape[0], int(y), dtype=np.int64)
        subj_ids = np.full(X.shape[0], int(sid), dtype=np.int64)
        features.append((X, y_subj, subj_ids))
    X = np.concatenate([f[0] for f in features], 0)
    y = np.concatenate([f[1] for f in features], 0)
    subj = np.concatenate([f[2] for f in features], 0)
    X = normalize_windows(X)
    return X, y, subj

def subject_split(subj_ids, val_frac=0.2, seed=42):

    rng = np.random.RandomState(seed)
    uniq = np.unique(subj_ids)
    rng.shuffle(uniq)
    n_val = max(1, int(len(uniq) * val_frac))
    val_subj = set(uniq[:n_val].tolist())
    train_mask = ~np.isin(subj_ids, list(val_subj))
    val_mask   =  np.isin(subj_ids, list(val_subj))
    return train_mask, val_mask

def subsample_per_subject(X, y, subj, max_per_subj=500, seed=42):

    rng = np.random.RandomState(seed)
    idx_keep = []
    for sid in np.unique(subj):
        idx = np.where(subj == sid)[0]
        if len(idx) > max_per_subj:
            idx = rng.choice(idx, max_per_subj, replace=False)
        idx_keep.append(idx)
    idx_keep = np.concatenate(idx_keep)
    return X[idx_keep], y[idx_keep], subj[idx_keep]

def make_loader(X, y, batch_size=32, shuffle=True):
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=0, drop_last=False)

def to_bioformer_input(x):

    return x
