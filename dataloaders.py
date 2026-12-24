# @author: Hokyee Jau
# @date: 2025/11/16

import os.path as osp
import random
from functools import partial

import numpy as np
from sklearn import model_selection
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sktime.datasets import load_from_tsfile_to_dataframe
import torch
from torch.utils.data import Dataset

from conf import UCR_UEA_MULTIVARIATE_DATA_ROOT as MULTIVARIATE_ROOT


def mean_std(train_data):
    m_len = np.mean(train_data, axis=2)
    mean = np.mean(m_len, axis=0)

    s_len = np.std(train_data, axis=2)
    std = np.max(s_len, axis=0)

    return mean, std


def ucr_uea_multivariate_npy_loader(dataset_name: str, norm: bool = True, valid_ratio: float = 0.2):
    # Build data
    data = {}

    path_generator = partial(osp.join, MULTIVARIATE_ROOT, dataset_name)
    npy_path = path_generator(f'{dataset_name}_{valid_ratio}.npy')

    if osp.exists(npy_path):
        data_npy = np.load(npy_path, allow_pickle=True)

        data['max_len'] = data_npy.item().get('max_len')
        data['All_train_data'] = data_npy.item().get('All_train_data')
        data['All_train_label'] = data_npy.item().get('All_train_label')
        data['train_data'] = data_npy.item().get('train_data')
        data['train_label'] = data_npy.item().get('train_label')
        data['val_data'] = data_npy.item().get('val_data')
        data['val_label'] = data_npy.item().get('val_label')
        data['test_data'] = data_npy.item().get('test_data')
        data['test_label'] = data_npy.item().get('test_label')

    else:
        train_file = path_generator(f"{dataset_name}_TRAIN.ts")
        test_file = path_generator(f"{dataset_name}_TEST.ts")
        print(train_file)
        train_df, y_train = load_from_tsfile_to_dataframe(train_file)
        test_df, y_test = load_from_tsfile_to_dataframe(test_file)

        y_train = LabelEncoder().fit_transform(y_train)
        y_test = LabelEncoder().fit_transform(y_test)

        train_lengths = train_df.applymap(lambda x: len(x)).values
        test_lengths = test_df.applymap(lambda x: len(x)).values
        train_max_seq_len = int(np.max(train_lengths[:, 0]))
        test_max_seq_len = int(np.max(test_lengths[:, 0]))
        max_seq_len = np.max([train_max_seq_len, test_max_seq_len])

        X_train = process_ts_data(train_df, max_seq_len, normalise=False)
        X_test = process_ts_data(test_df, max_seq_len, normalise=False)

        if norm:
            mean, std = mean_std(X_train)
            mean = np.repeat(mean, max_seq_len).reshape(X_train.shape[1], max_seq_len)
            std = np.repeat(std, max_seq_len).reshape(X_train.shape[1], max_seq_len)
            X_train = mean_std_transform(X_train, mean, std)
            X_test = mean_std_transform(X_test, mean, std)

        data['max_len'] = max_seq_len
        data['All_train_data'] = X_train
        data['All_train_label'] = y_train

        if valid_ratio > 0:
            train_data, train_label, val_data, val_label = split_dataset(X_train, y_train, valid_ratio)
        else:
            val_data = None
            val_label = None
            # val_data, val_label = [None, None]
            train_data = X_train
            train_label = y_train

        data['train_data'] = train_data
        data['train_label'] = train_label
        data['val_data'] = val_data
        data['val_label'] = val_label
        data['test_data'] = X_test
        data['test_label'] = y_test

        np.save(npy_path, data, allow_pickle=True)

    return data


def split_dataset(data, label, validation_ratio):
    splitter = model_selection.StratifiedShuffleSplit(n_splits=1, test_size=validation_ratio, random_state=1234)
    train_indices, val_indices = zip(*splitter.split(X=np.zeros(len(label)), y=label))
    train_data = data[train_indices]
    train_label = label[train_indices]
    val_data = data[val_indices]
    val_label = label[val_indices]
    return train_data, train_label, val_data, val_label


def fill_missing(x: np.array, max_len: int, vary_len: str = "suffix-noise", normalise: bool = True):
    if vary_len == "zero":
        if normalise:
            x = StandardScaler().fit_transform(x)
        x = np.nan_to_num(x)
    elif vary_len == 'prefix-suffix-noise':
        for i in range(len(x)):
            series = list()
            for a in x[i, :]:
                if np.isnan(a):
                    break
                series.append(a)
            series = np.array(series)
            seq_len = len(series)
            diff_len = int(0.5 * (max_len - seq_len))

            for j in range(diff_len):
                x[i, j] = random.random() / 1000

            for j in range(diff_len, seq_len):
                x[i, j] = series[j - seq_len]

            for j in range(seq_len, max_len):
                x[i, j] = random.random() / 1000

            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]
    elif vary_len == 'uniform-scaling':
        for i in range(len(x)):
            series = list()
            for a in x[i, :]:
                if np.isnan(a):
                    break
                series.append(a)
            series = np.array(series)
            seq_len = len(series)

            for j in range(max_len):
                scaling_factor = int(j * seq_len / max_len)
                x[i, j] = series[scaling_factor]
            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]
    else:
        for i in range(len(x)):
            for j in range(len(x[i])):
                if np.isnan(x[i, j]):
                    x[i, j] = random.random() / 1000

            if normalise:
                tmp = StandardScaler().fit_transform(x[i].reshape(-1, 1))
                x[i] = tmp[:, 0]

    return x


def process_ts_data(x, max_len, vary_len: str = "suffix-noise", normalise: bool = False):
    """
    This is a function to process the data, i.e. convert dataframe to numpy array
    :param X:
    :param normalise:
    :return:
    """
    num_instances, num_dim = x.shape
    columns = x.columns
    # max_len = np.max([len(X[columns[0]][i]) for i in range(num_instances)])
    output = np.zeros((num_instances, num_dim, max_len), dtype=np.float64)
    for i in range(num_dim):
        for j in range(num_instances):
            lengths = len(x[columns[i]][j].values)
            end = min(lengths, max_len)
            output[j, i, :end] = x[columns[i]][j].values
        output[:, i, :] = fill_missing(output[:, i, :], max_len, vary_len, normalise)
    return output


def mean_std_transform(train_data, mean, std):
    return (train_data - mean) / std


class UCRUEAMultivariateDataset(Dataset):

    def __init__(self, data, label):
        super().__init__()

        self.data = data
        self.label = label.astype(np.int32)

    def __getitem__(self, index):
        return dict(
            X=torch.tensor(self.data[index].astype(np.float32)),
            y=torch.tensor(self.label[index])
        )

    def __len__(self):
        return len(self.label)