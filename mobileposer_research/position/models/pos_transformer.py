"""Temporal Transformer for paired watch/phone IMU and UWB windows."""
import math

import torch
from torch import nn


class PosTransformer(nn.Module):
    """One token per frame. Return wrist logits first, phone placement logits second."""

    def __init__(self, d_model=128, n_heads=4, n_layers=2, dim_feedforward=1024,
                 dropout=0.3, window_len=90):
        super().__init__()
        if d_model <= 0 or d_model % 2 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("d_model must be positive, even and divisible by n_heads")
        if min(n_layers, dim_feedforward, window_len) < 1:
            raise ValueError("layers, feedforward width and window length must be positive")
        self.n_phone_classes = 4
        self.fc_in = nn.Sequential(nn.Linear(25, d_model), nn.ReLU(), nn.Dropout(dropout))
        time = torch.arange(window_len, dtype=torch.float32)[:, None]
        freq = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.) / d_model))
        positions = torch.stack(((time * freq).sin(), (time * freq).cos()), dim=-1)
        self.register_buffer("positions", positions.flatten(1), persistent=False)
        # Instantiate each block separately so the layers start with distinct weights.
        self.encoder = nn.Sequential(*[
            nn.TransformerEncoderLayer(
                d_model, n_heads, dim_feedforward, dropout, activation="gelu",
                batch_first=True, norm_first=True,
            ) for _ in range(n_layers)
        ], nn.LayerNorm(d_model))
        self.head_watch = nn.Linear(d_model, 2)
        self.head_phone = nn.Linear(d_model, self.n_phone_classes)

    def encode(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.positions.size(0), 25):
            raise ValueError(f"Expected [B, {self.positions.size(0)}, 25] complete windows")
        h = self.fc_in(x)
        return self.encoder(h + self.positions.to(dtype=h.dtype)).mean(dim=1)

    def forward(self, x):
        features = self.encode(x)
        return self.head_watch(features), self.head_phone(features)
