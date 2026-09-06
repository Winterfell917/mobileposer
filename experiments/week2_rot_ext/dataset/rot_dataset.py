"""PyTorch Dataset / DataLoader for Week2 R_SB regression."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from dataset import (
    apply_mount_offset,
    combo_to_indices,
    make_device_features,
    offset_euler_bounds,
    offset_mode_from_cfg,
    offset_protocol_text,
    resolve_path,
    rotation_matrix_to_r6d,
    sample_random_offsets,
)


class RotExtDataset(Dataset):
    def __init__(
        self,
        pt_path: str | Path,
        norm_stats: Optional[Dict[str, torch.Tensor]] = None,
        normalize: bool = True,
    ):
        data = torch.load(pt_path, map_location="cpu")
        self.x = data["x"].float()  # [N, W, 12]
        self.slot = data["slot"].long()
        self.r_sb = data["r_sb"].float()  # [N, 3, 3]
        self.r_sb_6d = data["r_sb_6d"].float()  # [N, 6]
        self.meta = data.get("meta", [None] * len(self.x))

        self.normalize = normalize
        self.mean = None
        self.std = None
        if normalize:
            if norm_stats is None:
                raise ValueError("norm_stats required when normalize=True")
            self.mean = norm_stats["mean"].float().view(1, 1, -1)
            self.std = norm_stats["std"].float().view(1, 1, -1)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.x[idx]
        if self.normalize:
            x = (x - self.mean.squeeze(0)) / self.std.squeeze(0)
        return x, self.slot[idx], self.r_sb[idx], self.r_sb_6d[idx]


def load_norm_stats(path: str | Path) -> Dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu")


def make_loader(
    pt_path: str | Path,
    norm_stats_path: str | Path,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
) -> DataLoader:
    stats = load_norm_stats(norm_stats_path)
    ds = RotExtDataset(pt_path, norm_stats=stats, normalize=True)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


class DualRotExtDataset(Dataset):
    """Dual-device samples: x[N,W,24], two slots, two R_SB."""

    def __init__(
        self,
        pt_path: str | Path,
        norm_stats: Optional[Dict[str, torch.Tensor]] = None,
        normalize: bool = True,
    ):
        data = torch.load(pt_path, map_location="cpu")
        self.x = data["x"].float()
        self.slot_watch = data["slot_watch"].long()
        self.slot_phone = data["slot_phone"].long()
        self.r_sb_watch = data["r_sb_watch"].float()
        self.r_sb_phone = data["r_sb_phone"].float()
        self.r_sb_watch_6d = data["r_sb_watch_6d"].float()
        self.r_sb_phone_6d = data["r_sb_phone_6d"].float()
        self.meta = data.get("meta", [None] * len(self.x))

        self.normalize = normalize
        self.mean = None
        self.std = None
        if normalize:
            if norm_stats is None:
                raise ValueError("norm_stats required when normalize=True")
            self.mean = norm_stats["mean"].float().view(1, 1, -1)
            self.std = norm_stats["std"].float().view(1, 1, -1)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        x = self.x[idx]
        if self.normalize:
            x = (x - self.mean.squeeze(0)) / self.std.squeeze(0)
        return (
            x,
            self.slot_watch[idx],
            self.slot_phone[idx],
            self.r_sb_watch[idx],
            self.r_sb_phone[idx],
            self.r_sb_watch_6d[idx],
            self.r_sb_phone_6d[idx],
        )


def make_dual_loader(
    pt_path: str | Path,
    norm_stats_path: str | Path,
    batch_size: int,
    shuffle: bool,
    num_workers: int = 4,
) -> DataLoader:
    stats = load_norm_stats(norm_stats_path)
    ds = DualRotExtDataset(pt_path, norm_stats=stats, normalize=True)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )


def _amass_seed(seq_i: int, y_watch: int, y_phone: int, base: int, start: int) -> int:
    return (
        int(base)
        + 10007 * int(seq_i)
        + 17 * int(y_watch)
        + 3 * int(y_phone)
        + 100003 * int(start)
    )


def _load_amass_sequences(processed_dir: Path, subsets: List[str]):
    seqs = []
    for name in subsets:
        path = processed_dir / f"{name}.pt"
        if not path.exists():
            print(f"[warn] missing subset: {path}")
            continue
        data = torch.load(path, map_location="cpu")
        for acc, ori in zip(data["acc"], data["ori"]):
            if acc.shape[1] < 4 or ori.shape[1] < 4:
                continue
            seqs.append((acc[:, :4].float(), ori[:, :4].float()))
    return seqs


class DualOnlineRotExtDataset(Dataset):
    """Window-constant Haar/Euler R_SB on AMASS, no expanded .pt on disk.

    Acc is not rotated (same as apply_mount_offset), so acc-channel
    mean/std matches the Euler dual dump. Ori is injected online.
    """

    def __init__(
        self,
        sequences,
        index: torch.Tensor,
        *,
        window_len: int,
        acc_scale: float,
        offset_range_deg: float,
        seed: int,
        mean: torch.Tensor,
        std: torch.Tensor,
        lo_deg: float = 0.0,
        hi_deg: float | None = None,
        offset_mode: str = "haar",
    ):
        self.sequences = sequences
        self.index = index.long()
        self.window_len = int(window_len)
        self.acc_scale = float(acc_scale)
        self.offset_range_deg = float(offset_range_deg)
        self.offset_lo_deg = float(lo_deg)
        self.offset_hi_deg = None if hi_deg is None else float(hi_deg)
        self.offset_mode = str(offset_mode or "haar")
        self.seed = int(seed)
        self.mean = mean.float().view(1, -1)
        self.std = std.float().view(1, -1).clamp_min(1e-6)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        seq_i, yw, yp, start = self.index[i].tolist()
        acc, ori = self.sequences[seq_i]
        w_idx, p_idx = combo_to_indices(int(yw), int(yp))
        gen = torch.Generator().manual_seed(
            _amass_seed(seq_i, yw, yp, self.seed + 70001, start)
        )
        r_w = sample_random_offsets(
            1,
            self.offset_range_deg,
            generator=gen,
            lo_deg=self.offset_lo_deg,
            hi_deg=self.offset_hi_deg,
            mode=self.offset_mode,
        )[0]
        r_p = sample_random_offsets(
            1,
            self.offset_range_deg,
            generator=gen,
            lo_deg=self.offset_lo_deg,
            hi_deg=self.offset_hi_deg,
            mode=self.offset_mode,
        )[0]
        sl = slice(int(start), int(start) + self.window_len)
        aw, ow = apply_mount_offset(acc[sl, w_idx], ori[sl, w_idx], r_w)
        ap, op = apply_mount_offset(acc[sl, p_idx], ori[sl, p_idx], r_p)
        x = torch.cat(
            [
                make_device_features(aw, ow, self.acc_scale),
                make_device_features(ap, op, self.acc_scale),
            ],
            dim=-1,
        )
        x = (x - self.mean) / self.std
        return (
            x,
            torch.tensor(w_idx, dtype=torch.long),
            torch.tensor(p_idx, dtype=torch.long),
            r_w,
            r_p,
            rotation_matrix_to_r6d(r_w),
            rotation_matrix_to_r6d(r_p),
        )


def make_dual_online_loaders(cfg: dict):
    data_dir = resolve_path(cfg["data"]["out_dir"])
    stats_pt = data_dir / "norm_stats_dual.pt"
    index_path = resolve_path(
        cfg["data"].get(
            "index_path",
            "experiments/week3_pos_rsb/outputs/data/haar/amass_index.pt",
        )
    )
    if not stats_pt.exists():
        raise FileNotFoundError(f"Missing {stats_pt}")
    if not index_path.exists():
        raise FileNotFoundError(f"Missing {index_path}")
    stats = load_norm_stats(stats_pt)
    payload = torch.load(index_path, map_location="cpu")
    processed_dir = resolve_path(cfg["data"]["processed_amass_dir"])
    subsets = cfg["data"].get("amass_subsets") or payload.get("subsets") or []
    sequences = _load_amass_sequences(processed_dir, subsets)
    if len(sequences) != int(payload["n_sequences"]):
        raise RuntimeError(
            f"AMASS sequence count changed: {len(sequences)} vs {payload['n_sequences']}"
        )
    lo_deg, hi_deg = offset_euler_bounds(cfg["data"])
    offset_mode = offset_mode_from_cfg(cfg["data"])
    common = dict(
        window_len=cfg["data"]["window_len"],
        acc_scale=cfg["data"]["acc_scale"],
        offset_range_deg=float(cfg["data"]["offset_range_deg"]),
        seed=cfg["experiment"]["seed"],
        mean=stats["mean"],
        std=stats["std"],
        lo_deg=lo_deg,
        hi_deg=hi_deg,
        offset_mode=offset_mode,
    )
    train_ds = DualOnlineRotExtDataset(
        sequences, payload["train_index"], **common
    )
    val_ds = DualOnlineRotExtDataset(sequences, payload["val_index"], **common)
    print(
        f"[dual online] train={len(train_ds)} val={len(val_ds)} "
        f"offset_mode={offset_mode} {offset_protocol_text(cfg['data'])}"
    )
    kw = dict(
        batch_size=cfg["train"]["batch_size"],
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        drop_last=False,
    )
    return (
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(val_ds, shuffle=False, **kw),
    )
