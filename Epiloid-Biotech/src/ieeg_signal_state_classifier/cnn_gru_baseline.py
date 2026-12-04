"""The paper's model (Nejedly et al. 2020), re-implemented as a baseline.

Same convolutional front end as our model, but a GRU instead of a Transformer.
Source: https://github.com/xnejed07/NoiseDetectionCNN-GRU (model.py)
"""
import torch.nn as nn
import torch.nn.functional as F

import config


class CNNGRU(nn.Module):
    def __init__(self, num_classes=4, num_filters=256, hidden=128):
        super().__init__()
        self.conv = nn.Conv2d(1, num_filters, kernel_size=(config.N_FREQ, 3), padding=(0, 1), bias=False)
        self.bn = nn.BatchNorm2d(num_filters)
        self.gru = nn.GRU(num_filters, hidden, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, x):
        x = F.relu(self.bn(self.conv(x)))   # (B, F, 1, T)
        x = x.squeeze(2).permute(0, 2, 1)    # (B, T, F)
        x, _ = self.gru(x)
        x = F.dropout(x[:, -1], p=0.5, training=self.training)  # last time step
        return self.classifier(x)
