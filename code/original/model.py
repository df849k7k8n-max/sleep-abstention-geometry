# -*- coding: utf-8 -*-
"""最小 1D-CNN：3 层卷积 + 全局池化 + 全连接。足够跑通 5 分类，不追求 SOTA。"""
import torch
import torch.nn as nn


class SmallEEGNet(nn.Module):
    def __init__(self, n_classes=5, dropout=0.3, widths=(32, 64, 128)):
        super().__init__()
        c1, c2, c3 = widths
        self.features = nn.Sequential(
            nn.Conv1d(1, c1, 9, stride=2, padding=4, bias=False),
            nn.BatchNorm1d(c1), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(c1, c2, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c2), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(c2, c3, 5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c3), nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c3, n_classes)
        self.emb_dim = c3

    def embed(self, x):
        """x: (B, 1, T) -> (B, emb_dim)"""
        h = self.features(x)
        return h.mean(dim=2)

    def forward(self, x):
        z = self.embed(x)
        return self.fc(self.dropout(z)), z
