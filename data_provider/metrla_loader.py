import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import StandardScaler


class Dataset_METRLA(Dataset):
    _scaler_cache = {}
    _channel_cache = {}

    def __init__(self, args, root_path, flag='train', size=None,
                 features='M', data_path='train.parquet',
                 target='speed', scale=True, timeenc=0, freq='t',
                 seasonal_patterns=None):
        self.args = args

        if size is None:
            self.seq_len, self.label_len, self.pred_len = 12, 0, 12
        else:
            self.seq_len, self.label_len, self.pred_len = size

        if self.label_len != 0:
            raise ValueError(
                f"METR-LA requires label_len=0, got label_len={self.label_len}. "
                f"Передайте --label_len 0 в bash-скрипте."
            )

        assert flag in ['train', 'test', 'val'], f"unknown flag: {flag}"
        self.flag = flag
        self.set_type = {'train': 0, 'val': 1, 'test': 2}[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
        self.root_path = root_path
        self.data_path = data_path

        self.channel_subset = getattr(args, 'channel_subset', 50)
        self.sample_subset  = getattr(args, 'sample_subset', 6000)
        self.subset_seed    = getattr(args, 'subset_seed', 0)

        self.__read_data__()

    @staticmethod
    def _read_parquet(path, seq_len, pred_len):

        df = pd.read_parquet(path)

        x_cols = sorted(
            [c for c in df.columns if c.startswith('x_t') and c.endswith('_d0')],
            key=lambda c: int(c.split('_d')[0].replace('x_t', '')),
        )
        y_cols = sorted(
            [c for c in df.columns if c.startswith('y_t') and c.endswith('_d0')],
            key=lambda c: int(c.split('_d')[0].replace('y_t', '')),
        )

        if len(x_cols) != seq_len:
            raise ValueError(
                f"expected {seq_len} history columns, got {len(x_cols)}: {x_cols}"
            )
        if len(y_cols) != pred_len:
            raise ValueError(
                f"expected {pred_len} target columns, got {len(y_cols)}: {y_cols}"
            )

        df = df.sort_values(['t0_timestamp', 'node_id']).reset_index(drop=True)

        n_ch = df['node_id'].nunique()
        sizes = df.groupby('t0_timestamp', sort=False).size()
        if (sizes != n_ch).any():
            good_ts = sizes[sizes == n_ch].index
            df = df[df['t0_timestamp'].isin(good_ts)].reset_index(drop=True)

        n_ts = df['t0_timestamp'].nunique()
        if len(df) != n_ts * n_ch:
            raise ValueError(
                f"reshape mismatch: {len(df)} rows, "
                f"{n_ts} timestamps, {n_ch} channels"
            )

        X = (df[x_cols].to_numpy(np.float32)
             .reshape(n_ts, n_ch, seq_len)
             .transpose(0, 2, 1))
        Y = (df[y_cols].to_numpy(np.float32)
             .reshape(n_ts, n_ch, pred_len)
             .transpose(0, 2, 1))
        return X, Y

    @staticmethod
    def _resolve_root(root_path):
        if os.path.isabs(root_path) and os.path.isdir(root_path):
            return root_path
        if os.path.isdir(root_path):
            return root_path
        here = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(os.path.dirname(here), root_path)
        if os.path.isdir(candidate):
            return candidate
        raise FileNotFoundError(
            f"root_path not found: {root_path}\n"
            f"tried: cwd-relative and {candidate}"
        )

    @staticmethod
    def _get_channel_idx(C, channel_subset, subset_seed):
        if channel_subset is None or channel_subset <= 0 or channel_subset >= C:
            return None
        key = (C, channel_subset, subset_seed)
        if key not in Dataset_METRLA._channel_cache:
            rng = np.random.RandomState(subset_seed)
            Dataset_METRLA._channel_cache[key] = np.sort(
                rng.choice(C, channel_subset, replace=False)
            )
        return Dataset_METRLA._channel_cache[key]

    def _get_scaler(self, root, X_train_for_fit, ch_idx):
        C_sub = len(ch_idx) if ch_idx is not None else X_train_for_fit.shape[-1]
        key = (C_sub, self.subset_seed, self.seq_len)

        if key in Dataset_METRLA._scaler_cache:
            return Dataset_METRLA._scaler_cache[key]

        scaler = StandardScaler()
        scaler.fit(X_train_for_fit.reshape(-1, X_train_for_fit.shape[-1]))
        Dataset_METRLA._scaler_cache[key] = scaler
        return scaler

    def __read_data__(self):
        root = self._resolve_root(self.root_path)
        path = os.path.join(root, f"{self.flag}.parquet")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"parquet not found: {path}\n"
                f"expected {self.flag}.parquet in {os.path.abspath(root)}"
            )

        X, Y = self._read_parquet(path, self.seq_len, self.pred_len)
        C_full = X.shape[-1]

        ch_idx = self._get_channel_idx(C_full, self.channel_subset, self.subset_seed)
        if ch_idx is not None:
            X = X[..., ch_idx]
            Y = Y[..., ch_idx]

        if self.scale:
            if self.flag == 'train':
                self.scaler = self._get_scaler(root, X, ch_idx)
            else:
                C_sub = len(ch_idx) if ch_idx is not None else C_full
                key = (C_sub, self.subset_seed, self.seq_len)
                if key not in Dataset_METRLA._scaler_cache:
                    train_path = os.path.join(root, 'train.parquet')
                    X_tr, _ = self._read_parquet(train_path, self.seq_len, self.pred_len)
                    if ch_idx is not None:
                        X_tr = X_tr[..., ch_idx]
                    self._get_scaler(root, X_tr, ch_idx)
                self.scaler = Dataset_METRLA._scaler_cache[key]

            X = self.scaler.transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)
            Y = self.scaler.transform(Y.reshape(-1, Y.shape[-1])).reshape(Y.shape)
        else:
            self.scaler = None

        stride = 1
        if self.flag == 'train' and self.sample_subset and 0 < self.sample_subset < len(X):
            stride = max(1, len(X) // self.sample_subset)
            X = X[::stride][:self.sample_subset]
            Y = Y[::stride][:self.sample_subset]

        self.data_x = X.astype(np.float32)
        self.data_y = Y.astype(np.float32)
        self.n_samples = len(X)
        self.stride = stride
        self.ch_idx = ch_idx

        n_mark_feats = 4
        self.data_stamp_x = np.zeros(
            (self.n_samples, self.seq_len, n_mark_feats), dtype=np.float32
        )
        self.data_stamp_y = np.zeros(
            (self.n_samples, self.pred_len, n_mark_feats), dtype=np.float32
        )

        subset_info = (
            f"channels={self.data_x.shape[-1]}/{C_full}"
            if ch_idx is not None else f"channels={C_full}"
        )
        print(
            f"[METRLA {self.flag:5s}] X={self.data_x.shape} Y={self.data_y.shape} "
            f"{subset_info} stride={stride}"
        )

    def __len__(self):
        return self.n_samples

    def __getitem__(self, index):
        return (
            self.data_x[index],
            self.data_y[index],
            self.data_stamp_x[index],
            self.data_stamp_y[index],
        )

    def inverse_transform(self, data):
        if self.scaler is None:
            return data
        shape = data.shape
        return self.scaler.inverse_transform(
            data.reshape(-1, shape[-1])
        ).reshape(shape)
