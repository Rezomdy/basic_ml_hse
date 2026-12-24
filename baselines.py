import torch
import torch.nn as nn


class CNN1D(nn.Module):





    def __init__(self, seq_len, in_channels, num_classes, dropout=0.2, **kwargs):
        super().__init__()
        n_cls = sum(num_classes) if isinstance(num_classes, (list, tuple)) else num_classes

        def block(cin, cout, k=5):
            return nn.Sequential(
                nn.Conv1d(cin, cout, kernel_size=k, padding=k // 2, bias=False),
                nn.BatchNorm1d(cout),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(kernel_size=2, ceil_mode=True),
            )

        self.features = nn.Sequential(
            block(in_channels, 64),
            block(64, 128),
            block(128, 128),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(128, n_cls),
        )

    def forward(self, x):
        return self.head(self.features(x))
