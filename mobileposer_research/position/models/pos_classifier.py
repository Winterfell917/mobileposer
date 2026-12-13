"""BiLSTM watch-side and phone-placement classifier with legacy compatibility."""
from __future__ import annotations

import torch
import torch.nn as nn


class PosClassifier(nn.Module):
    """
    Input:  [B, T, 25]  watch/phone a_M(3)+R_MS(9) + UWB meters
    Output: watch_logits [B, 2], phone_logits [B, n_phone_classes].
    Default 2 preserves old checkpoint shapes; use 4 for the eight-combo task.
    """

    def __init__(
        self,
        n_input: int = 25,
        n_hidden: int = 128,
        n_lstm_layers: int = 2,
        bidirectional: bool = True,
        dropout: float = 0.3,
        n_phone_classes: int = 2,
    ):
        super().__init__()
        if n_phone_classes not in (2, 4):
            raise ValueError("n_phone_classes must be 2 (legacy pockets) or 4 (pockets/hands)")
        self.n_phone_classes = n_phone_classes
        self.fc_in = nn.Sequential(
            nn.Linear(n_input, n_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.lstm = nn.LSTM(
            input_size=n_hidden,
            hidden_size=n_hidden,
            num_layers=n_lstm_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )
        feat_dim = n_hidden * (2 if bidirectional else 1)
        self.head_watch = nn.Linear(feat_dim, 2)
        self.head_phone = nn.Linear(feat_dim, n_phone_classes)

    @classmethod
    def from_config(cls, cfg: dict, *, evaluation: bool = False):
        from mobileposer_research.position.placement import config_protocol, phone_class_count
        protocol = config_protocol(cfg)
        architecture = cfg["model"].get("architecture", "bilstm")
        if architecture == "transformer":
            from .pos_transformer import PosTransformer
            data = cfg["data"]
            if phone_class_count(protocol) != 4 or data["input_dim"] != 25 or not data.get("use_uwb"):
                raise ValueError("Transformer requires eight placements and 25-channel IMU+UWB")
            options = {k: cfg["model"][k] for k in ("d_model", "n_heads", "n_layers", "dim_feedforward")}
            return PosTransformer(**options, window_len=data["window_len"],
                                  dropout=0.0 if evaluation else cfg["model"]["dropout"])
        if architecture != "bilstm":
            raise ValueError(f"Unknown position architecture: {architecture}")
        opts = {k: cfg["model"][k] for k in ("n_hidden", "n_lstm_layers", "bidirectional", "dropout")}
        if evaluation:
            opts["dropout"] = 0.0
        return cls(n_input=cfg["data"]["input_dim"], n_phone_classes=phone_class_count(protocol), **opts)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc_in(x)
        seq, _ = self.lstm(h)
        # mean pool over time (online-friendly alternative: last frame)
        return seq.mean(dim=1)

    def forward(self, x: torch.Tensor):
        feat = self.encode(x)
        return self.head_watch(feat), self.head_phone(feat)
