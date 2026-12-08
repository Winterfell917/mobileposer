"""Load captured Apple Watch + iPhone clips for step-1 train/eval.

Live IMU already contains the real unknown mount. Do not inject arbitrary
synthetic R_BS. The explicit pocket_flip4 protocol instead right-multiplies
phone R_MS by a proper discrete remount, retaining model-frame a_M (ADR 0005).

Two capture schemas are supported.  Current ``schema_version=3`` files
already store model-frame measurements as ``acceleration`` (a_M) and
``orientation`` (R_MS).  Older evaluation files store sensor-frame
``aS``/``RIS`` plus ``R_MI`` and are converted as follows:

    a_I = R_IS @ a_S
    a_M = R_MI @ a_I
    R_MS = R_MI @ R_IS

UWB is the recorded watch–phone distance in meters (30 Hz hold of the
native ranging). Prefer the iPhone channel (usually complete); fall back
to the watch channel on frames where the phone sample is invalid.

Windows with any missing watch/phone motion or missing UWB are dropped.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from mobileposer_research.position.placement import (
    POCKET_PROTOCOL, EIGHT_PROTOCOL, config_protocol, placement_labels, check_metadata,
)
from torch.utils.data import DataLoader, Dataset
from .phone_augmentation import check_phone_aug, check_aug_metadata, flip_phone_orientation

from mobileposer_research.position.data import (
    feat_dim_for_mode,
    make_rms_features,
    resolve_path,
    select_rms_features,
)


SLOT_TO_WATCH = {0: 0, 1: 1}  # model_slot → y_watch
SLOT_TO_PHONE = {2: 0, 3: 1}  # model_slot → y_phone
HEADING_AUG_MODES = ("none", "uniform_yaw")


def check_heading_aug(mode: str) -> str:
    """Validate the recorded-data heading augmentation protocol."""
    if mode not in HEADING_AUG_MODES:
        raise ValueError(f"heading_aug={mode!r}; expected one of {HEADING_AUG_MODES}")
    return mode


def rotate_model_heading(
    acc: torch.Tensor, ori: torch.Tensor, yaw_rad: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply world-Y yaw Q to model-frame a_M [T,3] and R_MS [T,3,3].

    Column-vector convention: a'_M=Q a_M and R'_MS=Q R_MS. The same Q must
    be used for both devices and every frame of one window.
    """
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    q = acc.new_tensor(((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c)))
    return acc @ q.T, q @ ori


def _device_index(devices: List[str], name: str) -> int:
    if name not in devices:
        raise KeyError(f"{name} not in devices={devices}")
    return devices.index(name)


def rms_from_apple(
    a_s: torch.Tensor,
    r_is: torch.Tensor,
    r_mi: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """a_S [T,3], R_IS [T,3,3], R_MI [3,3] → a_M [T,3], R_MS [T,3,3]."""
    a_i = torch.einsum("tij,tj->ti", r_is, a_s)
    # Column-vector convention: a_M[t] = R_MI @ a_I[t].
    a_m = torch.einsum("ij,tj->ti", r_mi, a_i)
    r_ms = torch.einsum("ij,tjk->tik", r_mi, r_is)
    return a_m, r_ms


def pick_uwb_m(
    uwb: torch.Tensor,
    uwb_valid: torch.Tensor,
    watch_i: int,
    phone_i: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (distance_m [T], valid [T]). Phone first, then watch."""
    valid = uwb_valid.bool() & torch.isfinite(uwb)
    d = uwb[:, phone_i].clone()
    v = valid[:, phone_i].clone()
    miss = ~v
    if miss.any():
        d[miss] = uwb[miss, watch_i]
        v[miss] = valid[miss, watch_i]
    d[~v] = 0.0
    d = d.clamp_min(0.0)
    return d, v


def y_from_model_slots(model_slots: Dict[str, int]) -> Tuple[int, int]:
    w = int(model_slots["apple_watch"])
    p = int(model_slots["iphone"])
    if w not in SLOT_TO_WATCH:
        raise ValueError(f"unexpected watch model_slot={w}")
    if p not in SLOT_TO_PHONE:
        raise ValueError(f"unexpected phone model_slot={p}")
    return SLOT_TO_WATCH[w], SLOT_TO_PHONE[p]


def load_live_clip(clip_dir: Path, *, placement_protocol: str = POCKET_PROTOCOL) -> Dict[str, Any]:
    lab = torch.load(clip_dir / "labels.pt", map_location="cpu", weights_only=False)
    meta_path = clip_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    for record in (lab, meta):
        declared = record.get("placement_protocol")
        if declared is not None and declared != placement_protocol:
            raise ValueError(f"{clip_dir}: clip placement protocol differs from requested {placement_protocol}")
        if placement_protocol == POCKET_PROTOCOL and record.get("phone_placement") in ("left_hand", "right_hand"):
            raise ValueError("hand placement requires the explicit eight-class protocol, not legacy body slots")
    devices = list(lab["devices"])
    if placement_protocol == EIGHT_PROTOCOL:
        if int(lab.get("schema_version", 0)) < 3 or not all(k in lab for k in ("acceleration", "orientation")):
            raise ValueError("eight-class exports require schema >= 3 model-frame acceleration/orientation")
        if meta.get("convention", {}).get("r_mi_mode") != "per_device":
            raise ValueError("eight-class exports require convention.r_mi_mode=per_device")
    w_i = _device_index(devices, "apple_watch")
    p_i = _device_index(devices, "iphone")
    if "acceleration" in lab and "orientation" in lab:
        # schema v3: preprocessing on the capture machine already produced
        # a_M and R_MS. Applying R_MI again would rotate every sample twice.
        acc = lab["acceleration"].float()
        ori = lab["orientation"].float()
        acc_w, ori_w = acc[:, w_i], ori[:, w_i]
        acc_p, ori_p = acc[:, p_i], ori[:, p_i]
        feature_schema = "model_frame_v3"
    else:
        r_mi = lab["R_MI"].float()
        a_s = lab["aS"].float()
        r_is = lab["RIS"].float()
        acc_w, ori_w = rms_from_apple(a_s[:, w_i], r_is[:, w_i], r_mi[w_i])
        acc_p, ori_p = rms_from_apple(a_s[:, p_i], r_is[:, p_i], r_mi[p_i])
        feature_schema = "legacy_sensor_frame"
    uwb_m, uwb_ok = pick_uwb_m(
        lab["uwb_distance_m"].float(), lab["uwb_valid"], w_i, p_i
    )
    motion = lab["motion_valid"].bool()
    finite_motion = (
        torch.isfinite(acc_w).all(dim=-1)
        & torch.isfinite(acc_p).all(dim=-1)
        & torch.isfinite(ori_w).flatten(1).all(dim=-1)
        & torch.isfinite(ori_p).flatten(1).all(dim=-1)
    )
    frame_ok = motion[:, w_i] & motion[:, p_i] & uwb_ok & finite_motion
    slots = lab.get("model_slots")
    if placement_protocol == EIGHT_PROTOCOL:
        y_watch, y_phone = placement_labels(lab, meta, placement_protocol)
    elif torch.is_tensor(slots):
        y_watch, y_phone = SLOT_TO_WATCH[int(slots[w_i])], SLOT_TO_PHONE[int(slots[p_i])]
    elif isinstance(lab.get("model_slots"), (list, tuple)):
        y_watch, y_phone = SLOT_TO_WATCH[int(slots[w_i])], SLOT_TO_PHONE[int(slots[p_i])]
    else:
        y_watch, y_phone = y_from_model_slots(meta["model_slots"])
    group = int(meta.get("group", lab.get("group", meta.get("repeat", lab.get("repeat", 0)))))
    return {
        "placement_protocol": placement_protocol,
        "path": str(clip_dir),
        "action": str(meta.get("action") or lab.get("action") or clip_dir.parents[2].name),
        "pocket": str(meta.get("phone_pocket") or lab.get("phone_pocket") or ""),
        "repeat": group,
        "group": group,
        "phone_facing": str(meta.get("phone_facing") or lab.get("phone_facing") or ""),
        "y_watch": int(y_watch),
        "y_phone": int(y_phone),
        "fps": float(lab.get("fps", 30.0)),
        "schema_version": int(lab.get("schema_version", 0)),
        "feature_schema": feature_schema,
        "acc_w": acc_w,
        "ori_w": ori_w,
        "acc_p": acc_p,
        "ori_p": ori_p,
        "uwb": uwb_m,
        "valid": frame_ok,
        "n_frames": int(acc_w.shape[0]),
        "n_valid": int(frame_ok.sum()),
    }


def iter_live_clip_dirs(root: Path, *, skip_trial: bool = True) -> List[Path]:
    out = []
    for lab in sorted(root.rglob("labels.pt")):
        clip = lab.parent
        rel = clip.relative_to(root).as_posix()
        if skip_trial and rel.startswith("_trial"):
            continue
        out.append(clip)
    return out


def load_live_clips(root: Path, *, skip_trial: bool = True,
                    placement_protocol: str = POCKET_PROTOCOL) -> List[Dict[str, Any]]:
    clips = [load_live_clip(p, placement_protocol=placement_protocol)
             for p in iter_live_clip_dirs(root, skip_trial=skip_trial)]
    if not clips:
        raise FileNotFoundError(f"no labels.pt under {root}")
    return clips


def build_live_index(
    clips: List[Dict[str, Any]],
    window_len: int,
    stride: int,
    clip_ids: Optional[Sequence[int]] = None,
) -> Tuple[torch.Tensor, List[dict], Dict[str, Any]]:
    rows = []
    meta = []
    n_possible = n_kept = 0
    per_clip = []
    selected = list(range(len(clips))) if clip_ids is None else [int(i) for i in clip_ids]
    for seq_i in selected:
        clip = clips[seq_i]
        t_len = int(clip["n_frames"])
        valid = clip["valid"]
        n_win = n_ok = 0
        if t_len >= window_len:
            for start in range(0, t_len - window_len + 1, stride):
                n_possible += 1
                n_win += 1
                sl = slice(start, start + window_len)
                if bool(valid[sl].all()):
                    n_kept += 1
                    n_ok += 1
                    rows.append((seq_i, start))
                    meta.append(
                        {
                            "seq": seq_i,
                            "start": int(start),
                            "y_watch": clip["y_watch"],
                            "y_phone": clip["y_phone"],
                            "action": clip["action"],
                            "pocket": clip["pocket"],
                            "repeat": clip["repeat"],
                            "group": clip["group"],
                            "phone_facing": clip["phone_facing"],
                            "path": clip["path"],
                        }
                    )
        per_clip.append(
            {
                "path": clip["path"],
                "action": clip["action"],
                "pocket": clip["pocket"],
                "repeat": clip["repeat"],
                "group": clip["group"],
                "phone_facing": clip["phone_facing"],
                "y_watch": clip["y_watch"],
                "y_phone": clip["y_phone"],
                "n_frames": t_len,
                "n_valid_frames": clip["n_valid"],
                "n_windows": n_win,
                "n_windows_kept": n_ok,
            }
        )
    index = (
        torch.tensor(rows, dtype=torch.long)
        if rows
        else torch.zeros(0, 2, dtype=torch.long)
    )
    summary = {
        "n_clips": len(selected),
        "n_windows_possible": n_possible,
        "n_windows_kept": n_kept,
        "n_windows_dropped": n_possible - n_kept,
        "clips": per_clip,
    }
    return index, meta, summary


class LiveRmsPosDataset(Dataset):
    """True-mount live windows: a_M + R_MS + UWB meters, no extra R_BS."""

    def __init__(
        self,
        clips: List[Dict[str, Any]],
        index: torch.Tensor,
        *,
        window_len: int,
        acc_scale: float,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
        use_uwb: bool = True,
        feat_mode: str = "full",
        heading_aug: str = "none",
        phone_orientation_aug: str = "none",
        fixed_phone_flip: int = 0,
    ):
        self.clips = clips
        self.index = index.long()
        self.window_len = int(window_len)
        self.acc_scale = float(acc_scale)
        self.use_uwb = bool(use_uwb)
        self.feat_mode = feat_mode or "full"
        self.heading_aug = check_heading_aug(heading_aug)
        self.phone_orientation_aug = check_phone_aug(phone_orientation_aug)
        if fixed_phone_flip not in range(4):
            raise ValueError("invalid fixed_phone_flip")
        if fixed_phone_flip and phone_orientation_aug != "none":
            raise ValueError("fixed evaluation flips cannot be combined with random training flips")
        self.fixed_phone_flip = fixed_phone_flip
        if (mean is None) != (std is None):
            raise ValueError("mean and std must either both be set or both be None")
        self.mean = mean.float().view(1, -1) if mean is not None else None
        self.std = std.float().view(1, -1).clamp_min(1e-6) if std is not None else None

    def __len__(self) -> int:
        return int(self.index.shape[0])

    def __getitem__(self, i: int):
        seq_i, start = self.index[i].tolist()
        clip = self.clips[seq_i]
        yaw_rad = (
            float((torch.rand(()) * 2.0 - 1.0) * math.pi)
            if self.heading_aug == "uniform_yaw" else None
        )
        x = live_window_features(
            clip,
            int(start),
            self.window_len,
            self.acc_scale,
            use_uwb=self.use_uwb,
            feat_mode=self.feat_mode,
            yaw_rad=yaw_rad,
            phone_flip=(int(torch.randint(4, ())) if self.phone_orientation_aug == "pocket_flip4"
                        and clip["y_phone"] < 2 else self.fixed_phone_flip),
        )
        if self.mean is not None:
            x = (x - self.mean) / self.std
        return (
            x,
            torch.tensor(clip["y_watch"], dtype=torch.long),
            torch.tensor(clip["y_phone"], dtype=torch.long),
        )


def live_window_features(
    clip: Dict[str, Any],
    start: int,
    window_len: int,
    acc_scale: float,
    *,
    use_uwb: bool = True,
    feat_mode: str = "full",
    yaw_rad: Optional[float] = None,
    phone_flip: int = 0,
) -> torch.Tensor:
    """Build one true-mount window; optionally rotate both IMUs by shared yaw."""
    sl = slice(int(start), int(start) + int(window_len))
    uwb = clip["uwb"][sl] if use_uwb else None
    acc_w, ori_w = clip["acc_w"][sl], clip["ori_w"][sl]
    acc_p, ori_p = clip["acc_p"][sl], clip["ori_p"][sl]
    if phone_flip:
        ori_p = flip_phone_orientation(ori_p, clip["y_phone"], phone_flip)
    if yaw_rad is not None:
        acc_w, ori_w = rotate_model_heading(acc_w, ori_w, yaw_rad)
        acc_p, ori_p = rotate_model_heading(acc_p, ori_p, yaw_rad)
    x = make_rms_features(
        acc_w,
        ori_w,
        acc_p,
        ori_p,
        acc_scale,
        uwb=uwb,
    )
    return select_rms_features(x, feat_mode, use_uwb=use_uwb)


def compute_live_norm_stats(
    clips: List[Dict[str, Any]],
    index: torch.Tensor,
    *,
    window_len: int,
    acc_scale: float,
    use_uwb: bool = True,
    feat_mode: str = "full",
    heading_aug: str = "none",
    phone_orientation_aug: str = "none",
) -> Dict[str, torch.Tensor]:
    """Train-only moments; four cardinal yaws exactly integrate uniform-yaw moments."""
    heading_aug = check_heading_aug(heading_aug)
    phone_orientation_aug = check_phone_aug(phone_orientation_aug)
    angles = (None,) if heading_aug == "none" else (
        0.0, math.pi / 2, math.pi, 3 * math.pi / 2
    )
    dim = feat_dim_for_mode(feat_mode, use_uwb=use_uwb)
    sum_x = torch.zeros(dim, dtype=torch.float64)
    sum_x2 = torch.zeros(dim, dtype=torch.float64)
    count = 0
    for seq_i, start in index.tolist():
        for angle in angles:
            x = live_window_features(
                clips[int(seq_i)],
                int(start),
                window_len,
                acc_scale,
                use_uwb=use_uwb,
                feat_mode=feat_mode,
                yaw_rad=angle,
            ).double()
            first = x.sum(dim=0)
            if phone_orientation_aug == "pocket_flip4" and clips[int(seq_i)]["y_phone"] < 2:
                # Right diagonal flips change column signs only. Each sign has
                # zero expectation and unit square, so only the phone orientation
                # first moments change. This preserves equal pocket/hand weights.
                if feat_mode == "full":
                    first[15:24] = 0
                elif feat_mode == "ori":
                    first[9:18] = 0
            sum_x += first
            sum_x2 += x.square().sum(dim=0)
            count += int(x.shape[0])
    if count == 0:
        raise RuntimeError("cannot compute normalization statistics from zero windows")
    mean = sum_x / count
    var = (sum_x2 / count - mean.square()).clamp_min(1e-8)
    return {"mean": mean.float(), "std": var.sqrt().float()}


def load_real_uwb_pack(cfg: dict) -> Dict[str, Any]:
    """Load raw real-UWB clips in the exact order recorded by the build script."""
    data_cfg = cfg["data"]
    out_dir = resolve_path(data_cfg["out_dir"])
    index_path = out_dir / "real_uwb_index.pt"
    if not index_path.exists():
        raise FileNotFoundError(
            f"Missing {index_path}. Run dataset/build_real_uwb.py first."
        )
    payload = torch.load(index_path, map_location="cpu")
    protocol = config_protocol(cfg)
    check_metadata(payload, protocol, context="window index")
    check_aug_metadata(payload, cfg)
    expected_aug = check_heading_aug(str(data_cfg.get("heading_aug", "none")))
    if str(payload.get("heading_aug", "none")) != expected_aug:
        raise ValueError("index heading_aug does not match config; use its own cache")
    raw_root = resolve_path(data_cfg["raw_real_uwb_dir"])
    clips = [load_live_clip(raw_root / rel, placement_protocol=protocol) for rel in payload["clip_dirs"]]
    return {
        "clips": clips,
        "train_index": payload["train_index"],
        "val_index": payload["val_index"],
        "metadata": payload,
    }


def make_real_uwb_loaders(
    cfg: dict,
    stats: Dict[str, torch.Tensor],
    pack: Dict[str, Any],
    feat_mode: str = "full",
) -> Tuple[DataLoader, DataLoader]:
    """Construct train/val loaders for recorded a_M + R_MS + UWB windows."""
    check_metadata(stats, config_protocol(cfg), context="normalization")
    check_aug_metadata(stats, cfg)
    common = dict(
        clips=pack["clips"],
        window_len=int(cfg["data"]["window_len"]),
        acc_scale=float(cfg["data"]["acc_scale"]),
        mean=stats["mean"],
        std=stats["std"],
        use_uwb=bool(cfg["data"].get("use_uwb", True)),
        feat_mode=feat_mode,
    )
    train_ds = LiveRmsPosDataset(
        index=pack["train_index"],
        heading_aug=check_heading_aug(str(cfg["data"].get("heading_aug", "none"))),
        phone_orientation_aug=check_phone_aug(str(cfg["data"].get("phone_orientation_aug", "none"))),
        **common,
    )
    val_ds = LiveRmsPosDataset(index=pack["val_index"], **common)
    loader_cfg = dict(
        batch_size=int(cfg["train"]["batch_size"]),
        num_workers=int(cfg["train"]["num_workers"]),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    return (
        DataLoader(train_ds, shuffle=True, **loader_cfg),
        DataLoader(val_ds, shuffle=False, **loader_cfg),
    )
