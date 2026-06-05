"""深度学习语音识别模型: CNN / LSTM / GRU / CNN-LSTM / Transformer。

输入特征形状: (B, 1, n_feat, n_frames)
输出: (B, num_classes) 的 logits。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from ..data.commands import NUM_CLASSES


class CNN(nn.Module):
    """纯卷积分类器: 在时频图上做 2D 卷积 + 全局池化。"""

    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


class RNNClassifier(nn.Module):
    """LSTM / GRU 序列分类器: 把时频图按帧送入 RNN, 取末状态分类。"""

    def __init__(self, n_feat: int, num_classes: int = NUM_CLASSES, rnn: str = "lstm",
                 hidden: int = 128, layers: int = 2):
        super().__init__()
        rnn_cls = nn.LSTM if rnn == "lstm" else nn.GRU
        self.rnn = rnn_cls(
            input_size=n_feat, hidden_size=hidden, num_layers=layers,
            batch_first=True, bidirectional=True, dropout=0.3 if layers > 1 else 0.0,
        )
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B,1,F,T) -> (B,T,F)
        x = x.squeeze(1).transpose(1, 2)
        out, _ = self.rnn(x)
        return self.fc(out.mean(dim=1))


class CNNLSTM(nn.Module):
    """CNN-LSTM: CNN 提取局部时频特征, LSTM 建模时序, 兼顾两者优势。"""

    def __init__(self, n_feat: int, num_classes: int = NUM_CLASSES, hidden: int = 128):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2, 2)),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((2, 2)),
        )
        # 频率轴经过两次 /2
        cnn_feat = 64 * (n_feat // 4)
        self.lstm = nn.LSTM(cnn_feat, hidden, num_layers=2, batch_first=True,
                            bidirectional=True, dropout=0.3)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden * 2, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cnn(x)                       # (B, C, F', T')
        b, c, f, t = x.shape
        x = x.permute(0, 3, 1, 2).reshape(b, t, c * f)   # (B, T', C*F')
        out, _ = self.lstm(x)
        return self.fc(out.mean(dim=1))


class _PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerClassifier(nn.Module):
    """Transformer 编码器: 自注意力建模帧间全局依赖。"""

    def __init__(self, n_feat: int, num_classes: int = NUM_CLASSES,
                 d_model: int = 128, nhead: int = 4, layers: int = 3):
        super().__init__()
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = _PositionalEncoding(d_model)
        enc = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward=256,
                                         dropout=0.3, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, num_layers=layers)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.squeeze(1).transpose(1, 2)      # (B,T,F)
        x = self.pos(self.proj(x))
        x = self.encoder(x)
        return self.fc(x.mean(dim=1))


def build_model(name: str, n_feat: int, num_classes: int = NUM_CLASSES) -> nn.Module:
    name = name.lower()
    if name == "cnn":
        return CNN(num_classes)
    if name in ("lstm", "gru"):
        return RNNClassifier(n_feat, num_classes, rnn=name)
    if name == "cnn_lstm":
        return CNNLSTM(n_feat, num_classes)
    if name == "transformer":
        return TransformerClassifier(n_feat, num_classes)
    raise ValueError(f"未知模型: {name}")
