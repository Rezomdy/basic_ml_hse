import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import remove_weight_norm, weight_norm





def get_conv1d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias):
    return nn.Conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size, stride=stride,
                     padding=padding, dilation=dilation, groups=groups, bias=bias)


def get_bn(channels):
    return nn.BatchNorm1d(channels)


def conv_bn(in_channels, out_channels, kernel_size, stride, padding, groups, dilation=1, bias=False):
    if padding is None:
        padding = kernel_size // 2
    result = nn.Sequential()
    result.add_module('conv', get_conv1d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                                         stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias))
    result.add_module('bn', get_bn(out_channels))
    return result


def fuse_bn(conv, bn):
    running_mean = bn.running_mean
    kernel = conv.weight
    kernel = kernel.to(bn.running_mean.device)
    running_var = bn.running_var
    gamma = bn.weight
    beta = bn.bias
    eps = bn.eps
    std = (running_var + eps).sqrt()
    t = (gamma / std).reshape(-1, 1, 1)
    return kernel * t, beta - running_mean * gamma / std


def convert_dilated_to_nondilated(kernel, dilate_rate):
    identity_kernel = torch.ones((1, 1, 1)).to(kernel.device)
    if kernel.size(1) == 1:
        dilated = F.conv_transpose1d(kernel, identity_kernel, stride=dilate_rate).to(kernel.device)
        return dilated
    else:
        slices = []
        for i in range(kernel.size(1)):
            dilated = F.conv_transpose1d(kernel[:, i:i + 1, :], identity_kernel, stride=dilate_rate).to(kernel.device)
            slices.append(dilated)
        return torch.cat(slices, dim=1).to(kernel.device)


def dilated_into_large_kernel(large_kernel, dilated_kernel, dilated_r, device):
    large_k = large_kernel.size(2)
    dilated_k = dilated_kernel.size(2)
    equivalent_kernel_size = dilated_r * (dilated_k - 1) + 1
    equivalent_kernel = convert_dilated_to_nondilated(dilated_kernel, dilated_r)
    rows_to_pad = large_k // 2 - equivalent_kernel_size // 2
    pad = torch.zeros(equivalent_kernel.size(0), equivalent_kernel.size(1), rows_to_pad).to(device)
    equivalent_kernel = torch.cat((pad, equivalent_kernel, pad), dim=-1)
    return equivalent_kernel


class ConvBlock(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=1, padding=0, dilation=1):
        super().__init__()
        self.conv = weight_norm(nn.Conv1d(in_channels, out_channels, kernel_size,
                                          padding=padding, dilation=dilation, stride=1, bias=True))
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class SKB(nn.Module):

    def __init__(self, in_channels):
        super().__init__()

        self.in_channels = in_channels

        self.conv1 = weight_norm(nn.Conv1d(in_channels, in_channels, kernel_size=3, padding=1, bias=False, groups=self.in_channels))
        self.bn1 = nn.BatchNorm1d(in_channels)

        self.conv2 = weight_norm(nn.Conv1d(in_channels, in_channels, kernel_size=1, padding=0, bias=False, groups=self.in_channels))
        self.bn2 = nn.BatchNorm1d(in_channels)

        self.bn3 = nn.BatchNorm1d(in_channels)
        self.relu = nn.ReLU(inplace=True)

        self.model = None

    def forward(self, x):
        if self.model is None:
            return self.relu(self.bn1(self.conv1(x)) + self.bn2(self.conv2(x)) + self.bn3(x))
        else:
            return self.relu(self.model(x))

    def fuse_conv(self, conv, bn):
        if conv:
            kernel = conv.weight
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps
        else:
            kernel = np.zeros((self.in_channels, 1, 3), dtype=np.float32)
            for i in range(self.in_channels):
                kernel[i, 0, 1] = 1
            kernel = torch.from_numpy(kernel).to(bn.weight.device)
            running_mean = bn.running_mean
            running_var = bn.running_var
            gamma = bn.weight
            beta = bn.bias
            eps = bn.eps
        std = (running_var + eps).sqrt()
        t = (gamma / std).reshape(-1, 1, 1)
        return kernel * t, beta - running_mean * gamma / std

    def pad_(self, weight):
        pad_zeros = torch.zeros_like(weight).to(weight.device)
        return torch.cat((pad_zeros, weight, pad_zeros), dim=-1)

    def merge(self, device):
        remove_weight_norm(self.conv1)
        remove_weight_norm(self.conv2)
        k3, b3 = self.fuse_conv(self.conv1, self.bn1)
        k1, b1 = self.fuse_conv(self.conv2, self.bn2)
        ki, bi = self.fuse_conv(None, self.bn3)
        k1 = self.pad_(k1)

        k = k3 + k1 + ki
        b = b3 + b1 + bi
        conv = nn.Conv1d(self.in_channels, self.in_channels, kernel_size=3, padding=1, bias=True, groups=self.in_channels).to(device)
        conv.eval()
        conv.weight.data = k
        conv.bias.data = b

        self.model = conv
        del self.conv1, self.conv2, self.bn1, self.bn2, self.bn3


class IMP_SKB(nn.Module):

    def __init__(self, in_channels: int, hidden_channels: int, seq_len: int, use_imp: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.use_imp = use_imp

        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.depth = SKB(hidden_channels)

        if use_imp:
            self.input_adj = weight_norm(nn.Linear(hidden_channels, hidden_channels, bias=False))
            self.bn1 = nn.BatchNorm1d(seq_len)

        self.actv1 = nn.ReLU()

        self.actv2 = nn.ReLU()

    def forward(self, x):

        x = self.up_sample(x)

        if self.use_imp:
            _x = x.transpose(-1, -2)
            x = self.actv1(self.bn1(self.input_adj(_x) + _x).transpose(-1, -2))
        out2 = self.depth(x)
        return self.actv2(out2)

    def merge(self, device):
        self.depth.merge(device)


class LKB(nn.Module):

    def __init__(self, in_channels: int, kernel_size: int, use_multiscale: bool = True):
        super().__init__()
        self.kn = kernel_size
        self.use_multiscale = use_multiscale

        if kernel_size == 47:
            self.kernel_sizes = [5, 23, 3, 3, 3]
            self.dilates = [1, 2, 21, 19, 17]
        elif kernel_size == 17:
            self.kernel_sizes = [5, 9, 3, 3, 3]
            self.dilates = [1, 2, 4, 5, 7]
        elif kernel_size == 15:
            self.kernel_sizes = [5, 7, 3, 3, 3]
            self.dilates = [1, 2, 3, 5, 7]
        elif kernel_size == 13:
            self.kernel_sizes = [5, 7, 3, 3, 3]
            self.dilates = [1, 2, 3, 4, 5]
        elif kernel_size == 11:
            self.kernel_sizes = [5, 5, 3, 3, 3]
            self.dilates = [1, 2, 3, 4, 5]
        elif kernel_size == 9:
            self.kernel_sizes = [5, 5, 3, 3]
            self.dilates = [1, 2, 3, 4]
        elif kernel_size == 7:
            self.kernel_sizes = [5, 3, 3]
            self.dilates = [1, 2, 3]
        elif kernel_size == 5:
            self.kernel_sizes = [3, 3]
            self.dilates = [1, 2]

        self.model = None
        self.origin_bn = nn.BatchNorm1d(in_channels)
        self.lk_origin = nn.Conv1d(in_channels=in_channels, out_channels=in_channels, kernel_size=kernel_size, stride=1,
                                   padding=kernel_size // 2, dilation=1, groups=in_channels, bias=False)

        if use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                if not hasattr(self, 'dil_conv_k{}_{}'.format(k, r)):
                    self.__setattr__('dil_conv_k{}_{}'.format(k, r),
                                     nn.Conv1d(in_channels=in_channels, out_channels=in_channels, kernel_size=k, stride=1,
                                               padding=(r * (k - 1) + 1) // 2, dilation=r, groups=in_channels, bias=False))
                    self.__setattr__('dil_bn_k{}_{}'.format(k, r), nn.BatchNorm1d(in_channels))

    def forward(self, x):
        if self.model is not None:

            return self.model(x)

        out = self.origin_bn(self.lk_origin(x))
        if self.use_multiscale:
            for k, r in zip(self.kernel_sizes, self.dilates):
                conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                out = out + bn(conv(x))
        return out + x

    def merge_dilated_branches(self, device):

        if self.model is None:
            origin_k, origin_b = fuse_bn(self.lk_origin, self.origin_bn)
            if self.use_multiscale:
                for k, r in zip(self.kernel_sizes, self.dilates):
                    conv = self.__getattr__('dil_conv_k{}_{}'.format(k, r))
                    bn = self.__getattr__('dil_bn_k{}_{}'.format(k, r))
                    branch_k, branch_b = fuse_bn(conv, bn)
                    equivalent_k = dilated_into_large_kernel(origin_k, branch_k, r, device)
                    origin_k += equivalent_k
                    origin_b += branch_b
            merged_conv = get_conv1d(origin_k.size(0), origin_k.size(0), origin_k.size(2), stride=1,
                                     padding=origin_k.size(2) // 2, dilation=1, groups=origin_k.size(0), bias=True)
            merged_conv.eval()
            rprid = torch.zeros_like(origin_k)
            rprid[:, :, origin_k.size(2) // 2] = 1
            merged_conv.weight.data = origin_k + rprid
            merged_conv.bias.data = origin_b

            self.model = merged_conv
            self.model.to(device)
            self.__delattr__('origin_bn')
            self.__delattr__('lk_origin')
            if self.use_multiscale:
                _k2r = {}
                for k, r in zip(self.kernel_sizes, self.dilates):
                    if k in _k2r:
                        if r not in _k2r[k]:
                            _k2r[k].append(r)
                        else:
                            continue
                    else:
                        _k2r[k] = [r]
                    self.__delattr__('dil_conv_k{}_{}'.format(k, r))
                    self.__delattr__('dil_bn_k{}_{}'.format(k, r))


class IMP_LKB(nn.Module):

    def __init__(self, in_channels: int, hidden_channels: int, widthwise_kernel_size: int, seq_len: int,
                 use_imp: bool = True, use_multiscale: bool = True):
        super().__init__()
        self.seq_len = seq_len
        self.in_channels = in_channels
        self.use_imp = use_imp

        self.up_sample = ConvBlock(in_channels, hidden_channels)
        self.width = LKB(hidden_channels, widthwise_kernel_size, use_multiscale=use_multiscale)

        if use_imp:
            self.input_adj = weight_norm(nn.Linear(hidden_channels, hidden_channels, bias=False))
            self.bn1 = nn.BatchNorm1d(seq_len)
        self.actv1 = nn.ReLU()

        self.actv2 = nn.ReLU()

    def forward(self, x):
        x = self.up_sample(x)
        if self.use_imp:
            _x = x.transpose(-1, -2)
            x = self.actv1(self.bn1(self.input_adj(_x) + _x).transpose(-1, -2))
        out1 = self.width(x)

        return self.actv2(out1 + x)

    def merge(self, device):
        self.width.merge_dilated_branches(device)


class EdgeMTSC(nn.Module):

    def __init__(self, seq_len, in_channels, num_classes, dropout,
                 widthwise_kernel_size, hidden_channels=[256, 64],
                 cls_type="all", use_imp=True, use_multiscale=True, **kwargs):
        super().__init__()
        self.deploy = False
        self.widthwise_kernel_size = widthwise_kernel_size
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.seq_len = seq_len
        self.dropout = dropout
        self.use_imp = use_imp
        self.use_multiscale = use_multiscale

        self.hidden_channels = [in_channels] + hidden_channels

        self.b0 = IMP_SKB(in_channels, 256, seq_len, use_imp=use_imp)
        self.b1 = IMP_LKB(256, 64, widthwise_kernel_size, seq_len,
                          use_imp=use_imp, use_multiscale=use_multiscale)

        self.lin_cls = torch.nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            weight_norm(nn.Linear(self.hidden_channels[-1], sum(num_classes))),
        )

        self.conv_cls = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            ConvBlock(self.hidden_channels[-1], sum(num_classes), kernel_size=1),
            nn.Dropout(dropout),
            nn.Flatten(),
        )

        self.classifier_type = cls_type
        self.actv = nn.ReLU()

    def forward(self, x):
        out = x
        out = self.b0(out)
        out = self.b1(out)
        x = (self.conv_cls(out) + self.lin_cls(out)) / 2.

        return x

    def merge(self, device):
        self.b0.merge(device)
        self.b1.merge(device)
