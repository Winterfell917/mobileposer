"""Online Week3 step-1 position datasets with window-constant R_BS.

Windows are NOT materialized on disk. Each window has its own
deterministic R_BS pair (constant inside the 90-frame window,
independent across windows of the same sequence).
Input features: a_M(3)+R_MS(9) per device + optional UWB meters → [T, 24|25].
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from mobileposer_research.position.data import (
    YAW_REF_SLOT,
    apply_mount_offset,
    apply_yaw_left,
    combo_to_indices,
    device_offset_modes,
    feat_dim_for_mode,
    make_rms_features,
    mask_ori_channels,
    offset_euler_bounds,
    resolve_path,
    sample_rbs_pair,
    select_rms_features,
    wrist_spin_kwargs_from_cfg,
    yaw_rotation_y_up,
)
from mobileposer_research.position.data.uwb import (
    apply_uwb_noise,
    load_uwb_dist_list,
    slice_combo_uwb,
    use_uwb_from_cfg,
    uwb_noise_std_from_cfg,
)


def amass_seed_offset(
    seq_i: int,
    y_watch: int,
    y_phone: int,
    base: int,
    start: int = 0,
) -> int:
    """Deterministic seed. `start` makes R_BS independent per window."""
    return (
        int(base)
        + 10007 * int(seq_i)
        + 17 * int(y_watch)
        + 3 * int(y_phone)
        + 100003 * int(start)
    )


def _bind_rbs_fields(
    obj,
    *,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
) -> None:
    obj.offset_mode = str(offset_mode or "haar")
    obj.offset_phone_mode = offset_phone_mode
    obj.watch_spin_axis = int(watch_spin_axis)
    obj.watch_spin_lo_deg = float(watch_spin_lo_deg)
    obj.watch_spin_hi_deg = float(watch_spin_hi_deg)
    obj.watch_tilt_deg = float(watch_tilt_deg)
    obj.phone_tilt_deg = float(phone_tilt_deg)


def _rbs_call(obj) -> dict:
    return dict(
        offset_mode=obj.offset_mode,
        offset_phone_mode=obj.offset_phone_mode,
        watch_spin_axis=obj.watch_spin_axis,
        watch_spin_lo_deg=obj.watch_spin_lo_deg,
        watch_spin_hi_deg=obj.watch_spin_hi_deg,
        watch_tilt_deg=obj.watch_tilt_deg,
        phone_tilt_deg=obj.phone_tilt_deg,
    )


def _bind_uwb_fields(
    obj,
    *,
    use_uwb: bool = True,
    uwb_noise_std: float = 0.0,
    train_noise: bool = False,
) -> None:
    obj.use_uwb = bool(use_uwb)
    obj.uwb_noise_std = float(uwb_noise_std)
    obj.train_noise = bool(train_noise)


def _split_seq(item):
    acc, ori = item[0], item[1]
    uwb4 = item[2] if len(item) > 2 else None
    return acc, ori, uwb4


def _uwb_call(obj) -> dict:
    return dict(use_uwb=getattr(obj, "use_uwb", False))


def _inject_pair(
    acc: torch.Tensor,
    ori: torch.Tensor,
    start: int,
    window_len: int,
    y_watch: int,
    y_phone: int,
    offset_range_deg: float,
    acc_scale: float,
    seed: int,
    lo_deg: float = 0.0,
    hi_deg: float | None = None,
    yaw_align: bool = False,
    yaw_ref_slot: int = YAW_REF_SLOT,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
    uwb4: Optional[torch.Tensor] = None,
    use_uwb: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (x[T,24|25], R_BS_watch[3,3], R_BS_phone[3,3]). Seed is window-level.

    If ``yaw_align``, left-multiply the same sequence-level Y_0 (from
    pre-inject ``R_MB[0, yaw_ref_slot]``) onto both devices *before*
    ``R_BS``. Pitch/roll are not removed.
    UWB is world Euclidean distance and is not rotated by R_BS / yaw.
    """
    w_idx, p_idx = combo_to_indices(int(y_watch), int(y_phone))
    gen = torch.Generator().manual_seed(int(seed))
    r_w, r_p = sample_rbs_pair(
        offset_range_deg, gen, lo_deg, hi_deg, offset_mode, offset_phone_mode,
        watch_spin_axis=watch_spin_axis,
        watch_spin_lo_deg=watch_spin_lo_deg,
        watch_spin_hi_deg=watch_spin_hi_deg,
        watch_tilt_deg=watch_tilt_deg,
        phone_tilt_deg=phone_tilt_deg,
    )
    sl = slice(int(start), int(start) + int(window_len))
    acc_w = acc[sl, w_idx]
    ori_w = ori[sl, w_idx]
    acc_p = acc[sl, p_idx]
    ori_p = ori[sl, p_idx]
    if yaw_align:
        yaw = yaw_rotation_y_up(ori[0, int(yaw_ref_slot)])
        acc_w, ori_w = apply_yaw_left(acc_w, ori_w, yaw)
        acc_p, ori_p = apply_yaw_left(acc_p, ori_p, yaw)
    acc_w, ori_w = apply_mount_offset(acc_w, ori_w, r_w)
    acc_p, ori_p = apply_mount_offset(acc_p, ori_p, r_p)
    uwb = None
    if use_uwb:
        if uwb4 is None:
            raise ValueError("use_uwb=True but uwb4 is missing")
        uwb = slice_combo_uwb(uwb4, start, window_len, y_watch, y_phone)
    x = make_rms_features(acc_w, ori_w, acc_p, ori_p, acc_scale, uwb=uwb)
    return x, r_w, r_p


def _inject_window(
    acc: torch.Tensor,
    ori: torch.Tensor,
    start: int,
    window_len: int,
    y_watch: int,
    y_phone: int,
    offset_range_deg: float,
    acc_scale: float,
    seed: int,
    lo_deg: float = 0.0,
    hi_deg: float | None = None,
    yaw_align: bool = False,
    yaw_ref_slot: int = YAW_REF_SLOT,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
    uwb4: Optional[torch.Tensor] = None,
    use_uwb: bool = False,
) -> torch.Tensor:
    x, _, _ = _inject_pair(
        acc, ori, start, window_len, y_watch, y_phone,
        offset_range_deg, acc_scale, seed, lo_deg, hi_deg,
        yaw_align, yaw_ref_slot, offset_mode,
        offset_phone_mode, watch_spin_axis, watch_spin_lo_deg,
        watch_spin_hi_deg, watch_tilt_deg, phone_tilt_deg,
        uwb4, use_uwb,
    )
    return x


class AmassRmsPosDataset(Dataset):
    """AMASS sequences + window index; inject R_BS in __getitem__."""

    def __init__(
        self,
        sequences: List[Tuple[torch.Tensor, torch.Tensor]],
        index: torch.Tensor,
        *,
        window_len: int,
        acc_scale: float,
        offset_range_deg: float,
        seed: int,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
        lo_deg: float = 0.0,
        hi_deg: float | None = None,
        feat_mode: str = "full",
        mask_ori: bool = False,
        yaw_align: bool = False,
        yaw_ref_slot: int = YAW_REF_SLOT,
        offset_mode: str = "haar",
        offset_phone_mode: str | None = None,
        watch_spin_axis: int = 0,
        watch_spin_lo_deg: float = -180.0,
        watch_spin_hi_deg: float = 180.0,
        watch_tilt_deg: float = 15.0,
        phone_tilt_deg: float = 15.0,
        use_uwb: bool = True,
        uwb_noise_std: float = 0.0,
        train_noise: bool = False,
    ):
        self.sequences = sequences
        self.index = index.long()
        self.window_len = int(window_len)
        self.acc_scale = float(acc_scale)
        self.offset_range_deg = float(offset_range_deg)
        self.offset_lo_deg = float(lo_deg)
        self.offset_hi_deg = None if hi_deg is None else float(hi_deg)
        _bind_rbs_fields(
            self,
            offset_mode=offset_mode,
            offset_phone_mode=offset_phone_mode,
            watch_spin_axis=watch_spin_axis,
            watch_spin_lo_deg=watch_spin_lo_deg,
            watch_spin_hi_deg=watch_spin_hi_deg,
            watch_tilt_deg=watch_tilt_deg,
            phone_tilt_deg=phone_tilt_deg,
        )
        _bind_uwb_fields(
            self, use_uwb=use_uwb, uwb_noise_std=uwb_noise_std, train_noise=train_noise
        )
        self.seed = int(seed)
        self.feat_mode = feat_mode or "full"
        self.mask_ori = bool(mask_ori)
        self.yaw_align = bool(yaw_align)
        self.yaw_ref_slot = int(yaw_ref_slot)
        if self.mask_ori and self.feat_mode != "full":
            raise ValueError("mask_ori only applies to feat_mode=full")
        self.mean = mean.float().view(1, -1) if mean is not None else None
        self.std = std.float().view(1, -1).clamp_min(1e-6) if std is not None else None

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        seq_i, yw, yp, start = self.index[i].tolist()
        acc, ori, uwb4 = _split_seq(self.sequences[seq_i])
        seed = amass_seed_offset(seq_i, yw, yp, self.seed, start)
        x = _inject_window(
            acc,
            ori,
            start,
            self.window_len,
            yw,
            yp,
            self.offset_range_deg,
            self.acc_scale,
            seed,
            self.offset_lo_deg,
            self.offset_hi_deg,
            self.yaw_align,
            self.yaw_ref_slot,
            **_rbs_call(self),
            uwb4=uwb4,
            **_uwb_call(self),
        )
        if self.train_noise and self.use_uwb and self.uwb_noise_std > 0:
            x = x.clone()
            x[:, -1] = apply_uwb_noise(x[:, -1], self.uwb_noise_std, seed + 91)
        x = select_rms_features(x, self.feat_mode, use_uwb=self.use_uwb)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        if self.mask_ori:
            x = mask_ori_channels(x)
        return x, torch.tensor(yw, dtype=torch.long), torch.tensor(yp, dtype=torch.long)


class ImuposerRmsPosDataset(Dataset):
    """IMUPoser recorded stream treated as R_MB; inject window-level R_BS."""

    def __init__(
        self,
        sequences: List[Tuple[torch.Tensor, torch.Tensor]],
        index: torch.Tensor,
        *,
        window_len: int,
        acc_scale: float,
        offset_range_deg: float,
        seed: int,
        y_watch: int,
        y_phone: int,
        mean: torch.Tensor,
        std: torch.Tensor,
        lo_deg: float = 0.0,
        hi_deg: float | None = None,
        feat_mode: str = "full",
        mask_ori: bool = False,
        yaw_align: bool = False,
        yaw_ref_slot: int = YAW_REF_SLOT,
        offset_mode: str = "haar",
        offset_phone_mode: str | None = None,
        watch_spin_axis: int = 0,
        watch_spin_lo_deg: float = -180.0,
        watch_spin_hi_deg: float = 180.0,
        watch_tilt_deg: float = 15.0,
        phone_tilt_deg: float = 15.0,
        use_uwb: bool = True,
        uwb_noise_std: float = 0.0,
        train_noise: bool = False,
    ):
        self.sequences = sequences
        self.index = index.long()  # [N, 2] seq, start
        self.window_len = int(window_len)
        self.acc_scale = float(acc_scale)
        self.offset_range_deg = float(offset_range_deg)
        self.offset_lo_deg = float(lo_deg)
        self.offset_hi_deg = None if hi_deg is None else float(hi_deg)
        _bind_rbs_fields(
            self,
            offset_mode=offset_mode,
            offset_phone_mode=offset_phone_mode,
            watch_spin_axis=watch_spin_axis,
            watch_spin_lo_deg=watch_spin_lo_deg,
            watch_spin_hi_deg=watch_spin_hi_deg,
            watch_tilt_deg=watch_tilt_deg,
            phone_tilt_deg=phone_tilt_deg,
        )
        _bind_uwb_fields(
            self, use_uwb=use_uwb, uwb_noise_std=uwb_noise_std, train_noise=train_noise
        )
        self.seed = int(seed)
        self.y_watch = int(y_watch)
        self.y_phone = int(y_phone)
        self.feat_mode = feat_mode or "full"
        self.mask_ori = bool(mask_ori)
        self.yaw_align = bool(yaw_align)
        self.yaw_ref_slot = int(yaw_ref_slot)
        if self.mask_ori and self.feat_mode != "full":
            raise ValueError("mask_ori only applies to feat_mode=full")
        self.mean = mean.float().view(1, -1)
        self.std = std.float().view(1, -1).clamp_min(1e-6)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        seq_i, start = self.index[i].tolist()
        acc, ori, uwb4 = _split_seq(self.sequences[seq_i])
        seed = amass_seed_offset(seq_i, self.y_watch, self.y_phone, self.seed + 1009, start)
        x = _inject_window(
            acc,
            ori,
            start,
            self.window_len,
            self.y_watch,
            self.y_phone,
            self.offset_range_deg,
            self.acc_scale,
            seed,
            self.offset_lo_deg,
            self.offset_hi_deg,
            self.yaw_align,
            self.yaw_ref_slot,
            **_rbs_call(self),
            uwb4=uwb4,
            **_uwb_call(self),
        )
        x = select_rms_features(x, self.feat_mode, use_uwb=self.use_uwb)
        x = (x - self.mean) / self.std
        if self.mask_ori:
            x = mask_ori_channels(x)
        return (
            x,
            torch.tensor(self.y_watch, dtype=torch.long),
            torch.tensor(self.y_phone, dtype=torch.long),
        )


class AmassRmsCascadeDataset(Dataset):
    """Raw a_M+R_MS windows + GT R_BS for Week3 step-2 cascade eval.

    Does not normalize: caller applies pos-net stats and Week2 dual stats.
    """

    def __init__(
        self,
        sequences: List[Tuple[torch.Tensor, torch.Tensor]],
        index: torch.Tensor,
        *,
        window_len: int,
        acc_scale: float,
        offset_range_deg: float,
        seed: int,
        lo_deg: float = 0.0,
        hi_deg: float | None = None,
        offset_mode: str = "haar",
        offset_phone_mode: str | None = None,
        watch_spin_axis: int = 0,
        watch_spin_lo_deg: float = -180.0,
        watch_spin_hi_deg: float = 180.0,
        watch_tilt_deg: float = 15.0,
        phone_tilt_deg: float = 15.0,
        use_uwb: bool = True,
    ):
        self.sequences = sequences
        self.index = index.long()
        self.window_len = int(window_len)
        self.acc_scale = float(acc_scale)
        self.offset_range_deg = float(offset_range_deg)
        self.offset_lo_deg = float(lo_deg)
        self.offset_hi_deg = None if hi_deg is None else float(hi_deg)
        _bind_rbs_fields(
            self,
            offset_mode=offset_mode,
            offset_phone_mode=offset_phone_mode,
            watch_spin_axis=watch_spin_axis,
            watch_spin_lo_deg=watch_spin_lo_deg,
            watch_spin_hi_deg=watch_spin_hi_deg,
            watch_tilt_deg=watch_tilt_deg,
            phone_tilt_deg=phone_tilt_deg,
        )
        _bind_uwb_fields(self, use_uwb=use_uwb, uwb_noise_std=0.0, train_noise=False)
        self.seed = int(seed)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        seq_i, yw, yp, start = self.index[i].tolist()
        acc, ori, uwb4 = _split_seq(self.sequences[seq_i])
        seed = amass_seed_offset(seq_i, yw, yp, self.seed, start)
        x, r_w, r_p = _inject_pair(
            acc, ori, start, self.window_len, yw, yp,
            self.offset_range_deg, self.acc_scale, seed,
            self.offset_lo_deg, self.offset_hi_deg,
            **_rbs_call(self),
            uwb4=uwb4,
            **_uwb_call(self),
        )
        return (
            x,
            torch.tensor(yw, dtype=torch.long),
            torch.tensor(yp, dtype=torch.long),
            r_w,
            r_p,
            torch.tensor(seq_i, dtype=torch.long),
            torch.tensor(int(start), dtype=torch.long),
        )


class ImuposerRmsCascadeDataset(Dataset):
    """IMUPoser cascade windows: recorded stream as R_MB, window-level R_BS."""

    def __init__(
        self,
        sequences: List[Tuple[torch.Tensor, torch.Tensor]],
        index: torch.Tensor,
        *,
        window_len: int,
        acc_scale: float,
        offset_range_deg: float,
        seed: int,
        y_watch: int,
        y_phone: int,
        lo_deg: float = 0.0,
        hi_deg: float | None = None,
        offset_mode: str = "haar",
        offset_phone_mode: str | None = None,
        watch_spin_axis: int = 0,
        watch_spin_lo_deg: float = -180.0,
        watch_spin_hi_deg: float = 180.0,
        watch_tilt_deg: float = 15.0,
        phone_tilt_deg: float = 15.0,
        use_uwb: bool = True,
    ):
        self.sequences = sequences
        self.index = index.long()
        self.window_len = int(window_len)
        self.acc_scale = float(acc_scale)
        self.offset_range_deg = float(offset_range_deg)
        self.offset_lo_deg = float(lo_deg)
        self.offset_hi_deg = None if hi_deg is None else float(hi_deg)
        _bind_rbs_fields(
            self,
            offset_mode=offset_mode,
            offset_phone_mode=offset_phone_mode,
            watch_spin_axis=watch_spin_axis,
            watch_spin_lo_deg=watch_spin_lo_deg,
            watch_spin_hi_deg=watch_spin_hi_deg,
            watch_tilt_deg=watch_tilt_deg,
            phone_tilt_deg=phone_tilt_deg,
        )
        _bind_uwb_fields(self, use_uwb=use_uwb, uwb_noise_std=0.0, train_noise=False)
        self.seed = int(seed)
        self.y_watch = int(y_watch)
        self.y_phone = int(y_phone)

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        seq_i, start = self.index[i].tolist()
        acc, ori, uwb4 = _split_seq(self.sequences[seq_i])
        seed = amass_seed_offset(seq_i, self.y_watch, self.y_phone, self.seed + 1009, start)
        x, r_w, r_p = _inject_pair(
            acc, ori, start, self.window_len, self.y_watch, self.y_phone,
            self.offset_range_deg, self.acc_scale, seed,
            self.offset_lo_deg, self.offset_hi_deg,
            **_rbs_call(self),
            uwb4=uwb4,
            **_uwb_call(self),
        )
        return (
            x,
            torch.tensor(self.y_watch, dtype=torch.long),
            torch.tensor(self.y_phone, dtype=torch.long),
            r_w,
            r_p,
            torch.tensor(seq_i, dtype=torch.long),
            torch.tensor(int(start), dtype=torch.long),
        )


def load_amass_sequences(
    processed_dir: Path, subsets: List[str]
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[str]]:
    seqs = []
    names = []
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
            names.append(name)
    return seqs, names


def attach_uwb(sequences, uwb_list):
    if len(sequences) != len(uwb_list):
        raise RuntimeError(
            f"UWB list length {len(uwb_list)} != sequences {len(sequences)}"
        )
    out = []
    for item, uwb in zip(sequences, uwb_list):
        acc, ori, _ = _split_seq(item)
        u = uwb.float()
        if u.shape[0] != acc.shape[0]:
            raise RuntimeError(
                f"UWB T={int(u.shape[0])} vs acc T={int(acc.shape[0])}"
            )
        if u.dim() == 1:
            raise RuntimeError("uwb4 must be [T, 4], got 1d")
        out.append((acc, ori, u))
    return out


def load_imuposer_sequences(
    path: Path, uwb_path: Path
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    data = torch.load(path, map_location="cpu")
    uwb_all = load_uwb_dist_list(uwb_path)
    if len(uwb_all) != len(data["acc"]):
        raise RuntimeError(
            f"imuposer UWB length {len(uwb_all)} vs acc {len(data['acc'])}. "
            "Re-run dataset/build_imuposer.py."
        )
    seqs = []
    for acc, ori, uwb in zip(data["acc"], data["ori"], uwb_all):
        if acc.shape[1] < 4 or ori.shape[1] < 4:
            continue
        u = uwb.float()
        if u.shape[0] != acc.shape[0]:
            raise RuntimeError(
                f"imuposer UWB T={int(u.shape[0])} vs acc T={int(acc.shape[0])}"
            )
        seqs.append((acc[:, :4].float(), ori[:, :4].float(), u))
    return seqs


def split_val_ids(n_seq: int, val_ratio: float, seed: int) -> set:
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_seq, generator=g).tolist()
    n_val = max(1, int(round(n_seq * val_ratio))) if n_seq > 1 else 0
    return set(perm[:n_val])


def build_amass_index(
    sequences: List[Tuple[torch.Tensor, torch.Tensor]],
    window_len: int,
    stride: int,
    val_ids: set,
) -> Tuple[torch.Tensor, torch.Tensor]:
    train_rows, val_rows = [], []
    for seq_i, item in enumerate(sequences):
        t_len = item[0].shape[0]
        if t_len < window_len:
            continue
        bucket = val_rows if seq_i in val_ids else train_rows
        for y_watch in (0, 1):
            for y_phone in (0, 1):
                for start in range(0, t_len - window_len + 1, stride):
                    bucket.append((seq_i, y_watch, y_phone, start))
    def _t(rows):
        if not rows:
            return torch.zeros(0, 4, dtype=torch.long)
        return torch.tensor(rows, dtype=torch.long)
    return _t(train_rows), _t(val_rows)


def build_imuposer_index(
    sequences: List[Tuple[torch.Tensor, torch.Tensor]],
    window_len: int,
    stride: int,
) -> torch.Tensor:
    rows = []
    for seq_i, item in enumerate(sequences):
        t_len = item[0].shape[0]
        if t_len < window_len:
            continue
        for start in range(0, t_len - window_len + 1, stride):
            rows.append((seq_i, start))
    if not rows:
        return torch.zeros(0, 2, dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long)


def compute_norm_stats(
    sequences,
    index: torch.Tensor,
    window_len: int,
    acc_scale: float,
    offset_range_deg: float,
    seed: int,
    max_windows: Optional[int] = None,
    lo_deg: float = 0.0,
    hi_deg: float | None = None,
    feat_mode: str = "full",
    yaw_align: bool = False,
    yaw_ref_slot: int = YAW_REF_SLOT,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
    use_uwb: bool = True,
) -> Dict[str, torch.Tensor]:
    """Streaming mean/std over train windows (optionally subsampled)."""
    dim = feat_dim_for_mode(feat_mode, use_uwb=use_uwb)
    n = index.shape[0]
    if n == 0:
        return {"mean": torch.zeros(dim), "std": torch.ones(dim)}
    if max_windows is not None and n > max_windows:
        g = torch.Generator().manual_seed(seed + 3)
        pick = torch.randperm(n, generator=g)[:max_windows]
        index = index[pick]
        n = index.shape[0]

    sum_x = torch.zeros(dim)
    sum_x2 = torch.zeros(dim)
    count = 0
    for i in range(n):
        seq_i, yw, yp, start = index[i].tolist()
        acc, ori, uwb4 = _split_seq(sequences[seq_i])
        seed_i = amass_seed_offset(seq_i, yw, yp, seed, start)
        x = _inject_window(
            acc, ori, start, window_len, yw, yp, offset_range_deg, acc_scale, seed_i,
            lo_deg, hi_deg, yaw_align, yaw_ref_slot, offset_mode,
            offset_phone_mode, watch_spin_axis, watch_spin_lo_deg,
            watch_spin_hi_deg, watch_tilt_deg, phone_tilt_deg,
            uwb4=uwb4, use_uwb=use_uwb,
        )
        x = select_rms_features(x, feat_mode, use_uwb=use_uwb)
        sum_x += x.sum(dim=0)
        sum_x2 += (x * x).sum(dim=0)
        count += x.shape[0]
        if (i + 1) % 20000 == 0:
            print(f"  norm_stats {i + 1}/{n}")
    mean = sum_x / max(count, 1)
    var = (sum_x2 / max(count, 1) - mean * mean).clamp_min(1e-8)
    return {"mean": mean, "std": var.sqrt()}


def offset_kwargs_from_cfg(cfg: dict) -> dict:
    lo_deg, hi_deg = offset_euler_bounds(cfg["data"])
    watch_m, phone_m = device_offset_modes(cfg["data"])
    return {
        "offset_range_deg": cfg["data"]["offset_range_deg"],
        "lo_deg": lo_deg,
        "hi_deg": hi_deg,
        "offset_mode": watch_m,
        "offset_phone_mode": phone_m,
        **wrist_spin_kwargs_from_cfg(cfg["data"]),
    }


def uwb_kwargs_from_cfg(cfg: dict, *, train_noise: bool = False) -> dict:
    return {
        "use_uwb": use_uwb_from_cfg(cfg["data"]),
        "uwb_noise_std": uwb_noise_std_from_cfg(cfg["data"]) if train_noise else 0.0,
        "train_noise": bool(train_noise) and use_uwb_from_cfg(cfg["data"]),
    }


def make_amass_rms_loaders(
    cfg: dict,
    stats: Dict[str, torch.Tensor],
    pack: dict,
    feat_mode: str = "full",
    yaw_align: bool = False,
):
    sequences = pack["sequences"]
    common = dict(
        window_len=cfg["data"]["window_len"],
        acc_scale=cfg["data"]["acc_scale"],
        seed=cfg["experiment"]["seed"],
        mean=stats["mean"],
        std=stats["std"],
        feat_mode=feat_mode,
        yaw_align=yaw_align,
        **offset_kwargs_from_cfg(cfg),
    )
    train_ds = AmassRmsPosDataset(
        sequences,
        pack["train_index"],
        **common,
        **uwb_kwargs_from_cfg(cfg, train_noise=True),
    )
    val_ds = AmassRmsPosDataset(
        sequences,
        pack["val_index"],
        **common,
        **uwb_kwargs_from_cfg(cfg, train_noise=False),
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["train"]["num_workers"],
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, val_loader


def load_amass_rms_pack(cfg: dict) -> dict:
    """Load sequences + indices saved by build_amass.py, attach UWB sidecar."""
    out_dir = resolve_path(cfg["data"]["out_dir"])
    idx_pt = out_dir / "amass_index.pt"
    uwb_pt = out_dir / "amass_uwb.pt"
    if not idx_pt.exists():
        raise FileNotFoundError(
            f"Missing {idx_pt}. Run dataset/build_amass.py first."
        )
    if use_uwb_from_cfg(cfg["data"]) and not uwb_pt.exists():
        raise FileNotFoundError(
            f"Missing {uwb_pt}. Run dataset/build_amass.py first."
        )
    payload = torch.load(idx_pt, map_location="cpu")
    processed_dir = resolve_path(cfg["data"]["processed_amass_dir"])
    sequences, _ = load_amass_sequences(processed_dir, payload["subsets"])
    if len(sequences) != int(payload["n_sequences"]):
        raise RuntimeError(
            f"AMASS sequence count changed: {len(sequences)} vs {payload['n_sequences']}"
        )
    if use_uwb_from_cfg(cfg["data"]):
        sequences = attach_uwb(sequences, load_uwb_dist_list(uwb_pt))
    return {
        "sequences": sequences,
        "train_index": payload["train_index"],
        "val_index": payload["val_index"],
    }
