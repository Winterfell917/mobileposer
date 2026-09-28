"""Shared helpers for Week3 step-1: position from a_M + R_MS (unknown R_BS)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

LW, RW, LP, RP = 0, 1, 2, 3
SLOT_NAMES = ("LW", "RW", "LP", "RP")


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root() -> Path:
    # experiments/week3_pos_rsb/pos_cls+uwb/dataset/__init__.py
    return Path(__file__).resolve().parents[4]


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return project_root() / path


def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def combo_to_indices(y_watch: int, y_phone: int) -> Tuple[int, int]:
    watch_idx = LW if y_watch == 0 else RW
    phone_idx = LP if y_phone == 0 else RP
    return watch_idx, phone_idx


def sides_to_abs_slots(y_watch, y_phone):
    """Week1/3 side labels {0,1}×{0,1} → Week2 absolute slots {0,1}×{2,3}."""
    return y_watch, y_phone + 2


def slide_windows(
    x: torch.Tensor,
    window_len: int,
    stride: int,
) -> List[Tuple[int, torch.Tensor]]:
    """x: [T, C] -> list of (start, [W, C])."""
    t = x.shape[0]
    if t < window_len:
        return []
    outs = []
    for start in range(0, t - window_len + 1, stride):
        outs.append((start, x[start : start + window_len].clone()))
    return outs


def rotation_matrix_to_r6d(r: torch.Tensor) -> torch.Tensor:
    """r: [..., 3, 3] -> [..., 6] (first two columns)."""
    return torch.cat([r[..., :, 0], r[..., :, 1]], dim=-1)


def r6d_to_rotation_matrix(r6d: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1, eps=eps)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1, eps=eps)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def rotation_cos(r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    rel = r1.transpose(-1, -2) @ r2
    return ((rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5).clamp(
        -1.0 + 1e-7, 1.0 - 1e-7
    )


def geodesic_angle_deg(r1: torch.Tensor, r2: torch.Tensor) -> torch.Tensor:
    return torch.acos(rotation_cos(r1, r2)) * (180.0 / np.pi)


def calibrate_with_rsb(
    acc_obs: torch.Tensor,
    ori_obs: torch.Tensor,
    r_sb: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """R_cal = R_obs @ R_SB^T; a_cal = a_obs."""
    return acc_obs.clone(), ori_obs @ r_sb.transpose(0, 1)


def _euler_xyz_to_matrix(euler: torch.Tensor) -> torch.Tensor:
    cx, cy, cz = torch.cos(euler[:, 0]), torch.cos(euler[:, 1]), torch.cos(euler[:, 2])
    sx, sy, sz = torch.sin(euler[:, 0]), torch.sin(euler[:, 1]), torch.sin(euler[:, 2])
    r = euler.new_zeros(euler.shape[0], 3, 3)
    r[:, 0, 0] = cy * cz
    r[:, 0, 1] = -cy * sz
    r[:, 0, 2] = sy
    r[:, 1, 0] = sx * sy * cz + cx * sz
    r[:, 1, 1] = -sx * sy * sz + cx * cz
    r[:, 1, 2] = -sx * cy
    r[:, 2, 0] = -cx * sy * cz + sx * sz
    r[:, 2, 1] = cx * sy * sz + sx * cz
    r[:, 2, 2] = cx * cy
    return r


def offset_euler_bounds(data_cfg: Dict[str, Any]) -> Tuple[float, float]:
    """XYZ Euler per-axis Uniform[lo, hi] degrees (only used if offset_mode=euler).

    Default is ``[0, offset_range_deg]``. Legacy ±45: lo=-45, hi=45.
    """
    rng = float(data_cfg["offset_range_deg"])
    lo = data_cfg.get("offset_euler_lo_deg")
    hi = data_cfg.get("offset_euler_hi_deg")
    return (
        float(0.0 if lo is None else lo),
        float(rng if hi is None else hi),
    )


def offset_mode_from_cfg(data_cfg: Dict[str, Any]) -> str:
    """``haar``, ``euler``, or ``split`` (watch wrist_spin / phone pocket_flip)."""
    return str(data_cfg.get("offset_mode", "haar")).strip().lower()


def wrist_spin_kwargs_from_cfg(data_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Bone-local Euler: one full-spin axis, two small tilt axes."""
    return {
        "watch_spin_axis": int(data_cfg.get("watch_spin_axis", 0)),
        "watch_spin_lo_deg": float(data_cfg.get("watch_spin_lo_deg", -180.0)),
        "watch_spin_hi_deg": float(data_cfg.get("watch_spin_hi_deg", 180.0)),
        "watch_tilt_deg": float(data_cfg.get("watch_tilt_deg", 15.0)),
        "phone_tilt_deg": float(data_cfg.get("phone_tilt_deg", 15.0)),
    }


def device_offset_modes(data_cfg: Dict[str, Any]) -> Tuple[str, str]:
    """Per-device R_BS modes. ``split``: watch strap spin, phone pocket 4-flip."""
    mode = offset_mode_from_cfg(data_cfg)
    if mode in ("split", "watch_spin"):
        watch = str(data_cfg.get("offset_watch_mode", "wrist_spin")).strip().lower()
        phone = str(data_cfg.get("offset_phone_mode", "pocket_flip")).strip().lower()
        return watch, phone
    return mode, mode


def cascade_rbs_kwargs_from_cfg(data_cfg: Dict[str, Any]) -> Dict[str, Any]:
    watch_m, phone_m = device_offset_modes(data_cfg)
    return {
        "offset_mode": watch_m,
        "offset_phone_mode": phone_m,
        **wrist_spin_kwargs_from_cfg(data_cfg),
    }


def offset_protocol_text(data_cfg: Dict[str, Any]) -> str:
    mode = offset_mode_from_cfg(data_cfg)
    if mode == "haar":
        return (
            "Haar-uniform SO(3) via unit quaternion (q~N(0,I) on R^4, L2-normalize). "
            "Not Euler, not Uniform[0,180] axis-angle. Geodesic-to-I mean ~127°. "
            "Watch and phone share this mode."
        )
    if mode in ("split", "watch_spin"):
        watch, phone = device_offset_modes(data_cfg)
        spin = wrist_spin_kwargs_from_cfg(data_cfg)
        return (
            f"split R_BS: watch={watch} (bone-local Euler axis {spin['watch_spin_axis']} "
            f"Uniform[{spin['watch_spin_lo_deg']},{spin['watch_spin_hi_deg']}] deg, "
            f"other axes Uniform[-{spin['watch_tilt_deg']},{spin['watch_tilt_deg']}] deg; "
            f"SMPL T-pose arm along +X so axis 0 = strap spin around forearm), "
            f"phone={phone} (4 discrete 180° flips upright/upside-down × "
            f"screen-out/in = {{I, Rxπ, Ryπ, Rzπ}} in bone frame, then XYZ Euler "
            f"Uniform[-{spin['phone_tilt_deg']},{spin['phone_tilt_deg']}] deg; "
            f"SMPL T-pose pocket plane XY, normal Z)."
        )
    lo, hi = offset_euler_bounds(data_cfg)
    return f"XYZ Euler per axis Uniform[{lo}, {hi}] deg (not Haar); watch and phone share this."


def sample_haar_so3(
    n: int,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Haar-uniform rotations [n, 3, 3] from Gaussian unit quaternions.

    Equivalent to uniform axis on S^2 and angle density
    p(θ)=(1-cos θ)/π on [0, π]. q and -q are the same rotation.
    """
    q = torch.empty(n, 4, device=device)
    q.normal_(generator=generator)
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    r = q.new_empty(n, 3, 3)
    r[:, 0, 0] = 1 - 2 * (y * y + z * z)
    r[:, 0, 1] = 2 * (x * y - z * w)
    r[:, 0, 2] = 2 * (x * z + y * w)
    r[:, 1, 0] = 2 * (x * y + z * w)
    r[:, 1, 1] = 1 - 2 * (x * x + z * z)
    r[:, 1, 2] = 2 * (y * z - x * w)
    r[:, 2, 0] = 2 * (x * z - y * w)
    r[:, 2, 1] = 2 * (y * z + x * w)
    r[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return r


def sample_wrist_spin_so3(
    n: int,
    *,
    axis: int = 0,
    spin_lo_deg: float = -180.0,
    spin_hi_deg: float = 180.0,
    tilt_deg: float = 15.0,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Watch worn on the wrist: full spin about one bone axis, small tilt on the other two.

    Intrinsic XYZ Euler. Default axis=0 (local X): SMPL T-pose has R_MB≈I and the
    arm along +X, so this is rotation around the forearm (watch face around the strap).
    """
    ax = int(axis) % 3
    spin_lo = float(spin_lo_deg) * np.pi / 180.0
    spin_hi = float(spin_hi_deg) * np.pi / 180.0
    tilt = float(tilt_deg) * np.pi / 180.0
    euler = torch.empty(n, 3, device=device)
    for i in range(3):
        if i == ax:
            euler[:, i].uniform_(spin_lo, spin_hi, generator=generator)
        else:
            euler[:, i].uniform_(-tilt, tilt, generator=generator)
    return _euler_xyz_to_matrix(euler)


def sample_pocket_flip_so3(
    n: int,
    *,
    tilt_deg: float = 15.0,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Front-pocket phone: 4 discrete 180° poses + small XYZ Euler noise.

    Bone frame (SMPL T-pose, R_MB≈I): femur along Y, anterior pocket normal Z.
    The Klein four-group {I, Rx(π), Ry(π), Rz(π)} is exactly
    upright/upside-down × screen-out/in:
      I     — upright, same face
      Rz(π) — head-down (in-plane), same face
      Ry(π) — screen flip, still upright
      Rx(π) — head-down and screen flip
    Then R_BS = R_disc @ R_small, R_small = XYZ Uniform[-tilt, tilt].
    """
    idx = torch.randint(0, 4, (n,), generator=generator)
    if device is not None:
        idx = idx.to(device)
    flips = torch.zeros(4, 3, 3, device=idx.device, dtype=torch.float32)
    flips[0] = torch.eye(3, device=flips.device)
    flips[1, 0, 0] = 1.0
    flips[1, 1, 1] = -1.0
    flips[1, 2, 2] = -1.0
    flips[2, 0, 0] = -1.0
    flips[2, 1, 1] = 1.0
    flips[2, 2, 2] = -1.0
    flips[3, 0, 0] = -1.0
    flips[3, 1, 1] = -1.0
    flips[3, 2, 2] = 1.0
    disc = flips[idx]
    tilt = float(tilt_deg) * np.pi / 180.0
    euler = torch.empty(n, 3, device=device)
    euler.uniform_(-tilt, tilt, generator=generator)
    return disc @ _euler_xyz_to_matrix(euler)


def sample_random_offsets(
    n: int,
    offset_range_deg: float,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
    lo_deg: float | None = None,
    hi_deg: float | None = None,
    mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
) -> torch.Tensor:
    """Sample R_BS as [n, 3, 3].

    ``haar``: uniform SO(3). ``euler``: XYZ Uniform[lo, hi] box.
    ``wrist_spin``: watch strap model (one full Euler axis, two small).
    ``pocket_flip``: phone pocket {I, Rxπ, Ryπ, Rzπ} plus small Euler noise.
    """
    mode_s = (mode or "haar").strip().lower()
    if mode_s == "haar":
        return sample_haar_so3(n, generator=generator, device=device)
    if mode_s in ("wrist_spin", "watch"):
        return sample_wrist_spin_so3(
            n,
            axis=watch_spin_axis,
            spin_lo_deg=watch_spin_lo_deg,
            spin_hi_deg=watch_spin_hi_deg,
            tilt_deg=watch_tilt_deg,
            generator=generator,
            device=device,
        )
    if mode_s in ("pocket_flip", "pocket_4"):
        return sample_pocket_flip_so3(
            n,
            tilt_deg=phone_tilt_deg,
            generator=generator,
            device=device,
        )
    if mode_s != "euler":
        raise ValueError(f"unknown offset mode: {mode}")
    if lo_deg is None:
        lo_deg = 0.0
    if hi_deg is None:
        hi_deg = float(offset_range_deg)
    lo = float(lo_deg) * np.pi / 180.0
    hi = float(hi_deg) * np.pi / 180.0
    euler = torch.empty(n, 3, device=device)
    euler.uniform_(lo, hi, generator=generator)
    return _euler_xyz_to_matrix(euler)


def sample_rbs_pair(
    offset_range_deg: float,
    generator: torch.Generator,
    lo_deg: float | None,
    hi_deg: float | None,
    watch_mode: str,
    phone_mode: str | None = None,
    **spin: Any,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Independent watch / phone R_BS from possibly different modes."""
    phone_mode = watch_mode if phone_mode is None else phone_mode
    r_w = sample_random_offsets(
        1, offset_range_deg, generator=generator, lo_deg=lo_deg, hi_deg=hi_deg,
        mode=watch_mode, **spin,
    )[0]
    r_p = sample_random_offsets(
        1, offset_range_deg, generator=generator, lo_deg=lo_deg, hi_deg=hi_deg,
        mode=phone_mode, **spin,
    )[0]
    return r_w, r_p


def apply_mount_offset(
    acc: torch.Tensor,
    ori: torch.Tensor,
    r_bs: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """R_MS = R_MB @ R_BS; a_M unchanged."""
    return acc.clone(), ori @ r_bs


YAW_REF_SLOT = 0  # LW: sequence-level heading proxy, combo-independent


def yaw_rotation_y_up(r: torch.Tensor) -> torch.Tensor:
    """Yaw about world Y (DIP/SMPL up) from R_MB [3, 3].

    Matches scipy ``Rotation.as_euler('YZX')`` with Z/X zeroed, same as
    MobilePoser ``to_ego_yaw``. Pitch/roll (gravity) are kept.
    """
    yaw = torch.atan2(-r[2, 0], r[0, 0])
    c, s = torch.cos(yaw), torch.sin(yaw)
    y = r.new_zeros(3, 3)
    y[0, 0] = c
    y[0, 2] = s
    y[1, 1] = 1.0
    y[2, 0] = -s
    y[2, 2] = c
    return y


def apply_yaw_left(
    acc: torch.Tensor,
    ori: torch.Tensor,
    yaw: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Left-multiply world yaw: a' = Y^T a, R' = Y^T R.

    acc: [T, 3] row vectors; ori: [T, 3, 3].
    """
    acc_n = acc @ yaw
    ori_n = torch.einsum("ij,tjk->tik", yaw.transpose(0, 1), ori)
    return acc_n, ori_n


def make_rms_features(
    watch_acc: torch.Tensor,
    watch_ori: torch.Tensor,
    phone_acc: torch.Tensor,
    phone_ori: torch.Tensor,
    acc_scale: float,
    uwb: torch.Tensor | None = None,
) -> torch.Tensor:
    """[T, 24] IMU, or [T, 25] if ``uwb`` (meters, one scalar per frame) is given."""
    x = torch.cat(
        [
            watch_acc / acc_scale,
            watch_ori.reshape(watch_ori.shape[0], 9),
            phone_acc / acc_scale,
            phone_ori.reshape(phone_ori.shape[0], 9),
        ],
        dim=-1,
    )
    if uwb is None:
        return x
    d = uwb.reshape(uwb.shape[0], -1)
    if d.shape[-1] != 1:
        d = d[..., :1]
    return torch.cat([x, d.to(dtype=x.dtype)], dim=-1)


def feat_dim_for_mode(mode: str, use_uwb: bool = False) -> int:
    mode = (mode or "full").lower()
    if mode == "full":
        base = 24
    elif mode == "acc":
        base = 6
    elif mode == "ori":
        base = 18
    else:
        raise ValueError(f"unknown feat mode: {mode}")
    return base + (1 if use_uwb else 0)


def select_rms_features(
    x: torch.Tensor, mode: str, use_uwb: bool = False
) -> torch.Tensor:
    """Layout: Wacc3, Wori9, Pacc3, Pori9, optional uwb_m."""
    imu = x[..., :24] if x.shape[-1] >= 24 else x
    uwb = x[..., 24:25] if x.shape[-1] >= 25 else None
    mode = (mode or "full").lower()
    if mode == "full":
        base = imu
    elif mode == "acc":
        base = torch.cat([imu[..., 0:3], imu[..., 12:15]], dim=-1)
    elif mode == "ori":
        base = torch.cat([imu[..., 3:12], imu[..., 15:24]], dim=-1)
    else:
        raise ValueError(f"unknown feat mode: {mode}")
    if use_uwb:
        if uwb is None:
            raise ValueError("use_uwb=True but feature tensor has no UWB channel")
        return torch.cat([base, uwb], dim=-1)
    return base


def mask_ori_channels(x: torch.Tensor) -> torch.Tensor:
    """Zero R_MS channels after normalize (eval-time 3.1 ablation)."""
    y = x.clone()
    y[..., 3:12] = 0
    y[..., 15:24] = 0
    return y


def inject_device_pair(
    acc: torch.Tensor,
    ori: torch.Tensor,
    watch_idx: int,
    phone_idx: int,
    offset_range_deg: float,
    generator: torch.Generator,
    lo_deg: float | None = None,
    hi_deg: float | None = None,
    mode: str | None = None,
    phone_mode: str | None = None,
    **spin: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    r_w, r_p = sample_rbs_pair(
        offset_range_deg, generator, lo_deg, hi_deg,
        mode or "haar", phone_mode, **spin,
    )
    acc_w, ori_w = apply_mount_offset(acc[:, watch_idx], ori[:, watch_idx], r_w)
    acc_p, ori_p = apply_mount_offset(acc[:, phone_idx], ori[:, phone_idx], r_p)
    return acc_w, ori_w, acc_p, ori_p, r_w, r_p


def load_norm_stats(path: str | Path) -> Dict[str, torch.Tensor]:
    return torch.load(path, map_location="cpu")
