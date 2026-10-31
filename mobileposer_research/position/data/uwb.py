"""Synthetic watch–phone UWB (meters) from SMPL IMU mesh vertices.

Vertex indices match ``process_amass`` ``vi_mask``:
  1961 left wrist, 5424 right wrist, 876 left thigh, 4362 right thigh.
Combo columns of ``uwb4`` [T, 4]: LW+LP, LW+RP, RW+LP, RW+RP.
Distance does not depend on R_BS.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, List, Optional, Sequence

import torch

from mobileposer_research.common.paths import PROJECT_ROOT

# Same as mobileposer/data_process_mocap.py vi_mask[:4]
VI_UWB = (1961, 5424, 876, 4362)
COMBO_NAMES = ("LW+LP", "LW+RP", "RW+LP", "RW+RP")
# watch slot in 4-vert tensor, phone slot, per combo column
_COMBO_WATCH = (0, 0, 1, 1)
_COMBO_PHONE = (2, 3, 2, 3)


def combo_uwb_col(y_watch: int, y_phone: int) -> int:
    return int(y_watch) * 2 + int(y_phone)


def use_uwb_from_cfg(data_cfg: dict) -> bool:
    return bool(data_cfg.get("use_uwb", True))


def uwb_noise_std_from_cfg(data_cfg: dict) -> float:
    return float(data_cfg.get("uwb_noise_std_m", 0.0) or 0.0)


def repo_root() -> Path:
    return PROJECT_ROOT


def smpl_model_path() -> Path:
    return repo_root() / "mobileposer" / "smpl" / "basicmodel_m.pkl"


def _ensure_mobileposer_on_path() -> None:
    mp = str(repo_root() / "mobileposer")
    if mp not in sys.path:
        sys.path.insert(0, mp)


def load_body_model(device: str | torch.device = "cpu"):
    _ensure_mobileposer_on_path()
    from articulate.model import ParametricModel

    path = smpl_model_path()
    if not path.exists():
        raise FileNotFoundError(f"SMPL model not found: {path}")
    return ParametricModel(str(path), device=torch.device(device))


def as_rotation_matrices(pose: torch.Tensor) -> torch.Tensor:
    """Accept [T,24,3,3] rotmats or [T,24,3] / [T,72] axis-angle."""
    p = pose.float()
    if p.ndim == 4 and p.shape[-2:] == (3, 3):
        return p
    _ensure_mobileposer_on_path()
    from articulate.math import axis_angle_to_rotation_matrix

    if p.ndim == 2:
        t = p.shape[0]
        p = p.view(t, -1, 3)
    if p.ndim == 3 and p.shape[-1] == 3:
        t, j, _ = p.shape
        return axis_angle_to_rotation_matrix(p.reshape(-1, 3)).view(t, j, 3, 3)
    raise ValueError(f"unsupported pose shape {tuple(pose.shape)}")


def imu_slot_xyz(
    body,
    pose: torch.Tensor,
    shape: Optional[torch.Tensor],
    tran: Optional[torch.Tensor],
    vi_idx: Sequence[int] = VI_UWB,
    chunk: int = 256,
) -> torch.Tensor:
    """Skinned world positions of selected vertices. pose [T,24,3,3] -> [T,K,3]."""
    _ensure_mobileposer_on_path()
    from articulate import math as M

    pose_rm = as_rotation_matrices(pose).contiguous()
    device = body._skinning_weights.device
    pose_rm = pose_rm.to(device)
    tran_t = None if tran is None else tran.float().to(device)
    shape_t = None
    if shape is not None:
        shape_t = shape.float().to(device).view(-1, 10)
        if shape_t.shape[0] != 1 and shape_t.shape[0] != pose_rm.shape[0]:
            shape_t = shape_t[:1]

    vi = torch.as_tensor(list(vi_idx), device=device, dtype=torch.long)
    t_len = pose_rm.shape[0]
    chunks: List[torch.Tensor] = []
    for s in range(0, t_len, int(chunk)):
        e = min(s + int(chunk), t_len)
        chunks.append(
            _imu_verts_chunk(body, pose_rm[s:e], shape_t, None if tran_t is None else tran_t[s:e], vi, M)
        )
    return torch.cat(chunks, dim=0)


def _imu_verts_chunk(body, pose, shape, tran, vi, M) -> torch.Tensor:
    """pose [B,24,3,3] on body.device; shape None or [1,10] or [B,10]."""
    bsz = pose.shape[0]
    j, v = body.get_zero_pose_joint_and_vertex(shape)
    if j.dim() == 2:
        j = j.unsqueeze(0).expand(bsz, -1, -1)
        v = v.unsqueeze(0).expand(bsz, -1, -1)
    elif j.shape[0] == 1 and bsz > 1:
        j = j.expand(bsz, -1, -1)
        v = v.expand(bsz, -1, -1)
    t_local = M.transformation_matrix(pose, body.joint_position_to_bone_vector(j))
    t_global = body.forward_kinematics_T(t_local).clone()
    t_global[..., -1:] = t_global[..., -1:] - torch.matmul(
        t_global, M.append_zero(j, dim=-1).unsqueeze(-1)
    )
    weights = body._skinning_weights.index_select(0, vi)
    t_vertex = torch.einsum("bjrc,kj->bkrc", t_global, weights)
    if body.use_pose_blendshape:
        eye = torch.eye(3, device=pose.device, dtype=pose.dtype)
        r = (pose[:, 1:] - eye).flatten(1)
        v = v + torch.tensordot(r, body._posedirs, dims=([1], [2]))
    v_k = v.index_select(1, vi)
    ones = torch.ones(*v_k.shape[:-1], 1, device=v_k.device, dtype=v_k.dtype)
    xyz = torch.matmul(t_vertex, torch.cat([v_k, ones], dim=-1).unsqueeze(-1)).squeeze(-1)[..., :3]
    if tran is not None:
        xyz = xyz + tran.view(-1, 1, 3)
    return xyz


def combo_distances_from_xyz(xyz: torch.Tensor) -> torch.Tensor:
    """xyz [T,4,3] -> distances [T,4] in combo order LW+LP, LW+RP, RW+LP, RW+RP."""
    w = xyz[:, list(_COMBO_WATCH)]
    p = xyz[:, list(_COMBO_PHONE)]
    return (w - p).norm(dim=-1)


def compute_sequence_uwb4(
    body,
    pose: torch.Tensor,
    shape: Optional[torch.Tensor],
    tran: Optional[torch.Tensor],
    chunk: int = 256,
) -> torch.Tensor:
    xyz = imu_slot_xyz(body, pose, shape, tran, VI_UWB, chunk=chunk)
    return combo_distances_from_xyz(xyz).cpu().float()


def slice_combo_uwb(
    uwb4: torch.Tensor,
    start: int,
    window_len: int,
    y_watch: int,
    y_phone: int,
) -> torch.Tensor:
    col = combo_uwb_col(y_watch, y_phone)
    return uwb4[int(start) : int(start) + int(window_len), col]


def apply_uwb_noise(uwb: torch.Tensor, std_m: float, seed: int) -> torch.Tensor:
    if std_m <= 0:
        return uwb
    g = torch.Generator().manual_seed(int(seed))
    noise = torch.empty_like(uwb).normal_(generator=g) * float(std_m)
    return (uwb + noise).clamp_min(0.0)


def uwb_payload(dist_list: List[torch.Tensor], extra: Optional[dict] = None) -> dict:
    out: dict[str, Any] = {
        "dist": dist_list,
        "vi_mask": list(VI_UWB),
        "combo_order": list(COMBO_NAMES),
        "unit": "m",
        "n_sequences": len(dist_list),
    }
    if extra:
        out.update(extra)
    return out


def load_uwb_dist_list(path: Path) -> List[torch.Tensor]:
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict) and "dist" in payload:
        return list(payload["dist"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"unrecognized uwb file {path}")
