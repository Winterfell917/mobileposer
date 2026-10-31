"""Shared Week3 step-3 cascade: Pred slot → R_SB → R_MB → MobilePoser.

Convention (acc unchanged):
    R_MS = R_MB @ R_BS
    R_MB = R_MS @ R_BS^T     (network output is the injected right-multiply)
    a_M  = a_obs
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from mobileposer_research.position.data import (
    apply_mount_offset,
    calibrate_with_rsb,
    combo_to_indices,
    make_rms_features,
    r6d_to_rotation_matrix,
    rotation_matrix_to_r6d,
    sample_rbs_pair,
    sides_to_abs_slots,
    slide_windows,
)
from mobileposer_research.position.data.uwb import slice_combo_uwb

HEAD = 4

# json_key, cascade stream (none / pred_seq / gt_slot / oracle), pose-net packing
POSE_CONDITIONS: List[Tuple[str, str, str]] = [
    ("gt_true", "oracle", "gt"),
    ("gt_hat1", "gt_slot", "gt"),
    ("gt_none", "none", "gt"),
    ("pred_true", "oracle", "pred"),
    ("pred_hat2", "pred_seq", "pred"),
    ("pred_none", "none", "pred"),
]
POSE_CONDITION_KEYS = tuple(k for k, _, _ in POSE_CONDITIONS)
POSE_CONDITION_LABELS = {
    "gt_true": "GT pack + true R_SB",
    "gt_hat1": "GT pack + dual(GT-slot) hat R_SB^1",
    "gt_none": "GT pack + no calib",
    "pred_true": "Pred pack + true R_SB",
    "pred_hat2": "Pred pack + dual(pred-slot) hat R_SB^2",
    "pred_none": "Pred pack + no calib",
}
PRED_PACK_NAMES = frozenset(
    {k for k, _, pack in POSE_CONDITIONS if pack == "pred"} | {"pred_seq"}
)
METRIC_NAMES = [
    "sip_deg",
    "angular_deg",
    "masked_angular_deg",
    "positional_cm",
    "masked_positional_cm",
    "mesh_cm",
    "jitter",
    "distance_cm",
]
# SMPL joint indices (pelvis-aligned position error).
SMPL_LEFT_WRIST = 20
SMPL_RIGHT_WRIST = 21
# Predicted pack slot vs anatomical GT, per frame.
SLOT_STRATA_KEYS = (
    "both_ok",
    "watch_ok_phone_bad",  # 表对机错
    "watch_bad_phone_ok",  # 表错机对
    "both_bad",
)
SLOT_STRATA_LABELS = {
    "both_ok": "both_ok",
    "watch_ok_phone_bad": "watch_ok_phone_bad (watch ok, phone bad)",
    "watch_bad_phone_ok": "watch_bad_phone_ok (watch bad, phone ok)",
    "both_bad": "both_bad",
}


def _norm(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    return (x.to(device=mean.device, dtype=mean.dtype) - mean) / std


def mean_rotation(rots: Sequence[torch.Tensor]) -> torch.Tensor:
    r6 = torch.stack([rotation_matrix_to_r6d(r) for r in rots], dim=0).mean(dim=0)
    return r6d_to_rotation_matrix(r6)


def apply_slot_offset(acc_all, ori_all, slot, r_bs):
    a, o = apply_mount_offset(acc_all[:, slot], ori_all[:, slot], r_bs)
    acc_all = acc_all.clone()
    ori_all = ori_all.clone()
    acc_all[:, slot] = a
    ori_all[:, slot] = o
    return acc_all, ori_all


def calib_slot(acc_all, ori_all, slot, r_sb):
    a, o = calibrate_with_rsb(acc_all[:, slot], ori_all[:, slot], r_sb)
    acc_all = acc_all.clone()
    ori_all = ori_all.clone()
    acc_all[:, slot] = a
    ori_all[:, slot] = o
    return acc_all, ori_all


def pack_mobileposer_imu(
    acc: torch.Tensor,
    ori: torch.Tensor,
    combo: List[int],
    acc_scale: float,
    src_combo: Optional[List[int]] = None,
) -> torch.Tensor:
    """[T, n, 3] / [T, n, 3, 3] → [T, 60] with unused slots zeroed.

    Copies device ``src_combo[i]`` into pose-net slot ``combo[i]``.
    Default ``src_combo is combo`` (anatomical GT packing).
    """
    t_len = acc.shape[0]
    a = torch.zeros(t_len, 5, 3, dtype=acc.dtype)
    r = torch.zeros(t_len, 5, 3, 3, dtype=ori.dtype)
    srcs = combo if src_combo is None else src_combo
    if len(srcs) != len(combo):
        raise ValueError("src_combo and combo must have the same length")
    for dst, src in zip(combo, srcs):
        a[:, dst] = acc[:, src] / acc_scale
        r[:, dst] = ori[:, src]
    return torch.cat([a.flatten(1), r.flatten(1)], dim=1)


def pack_mobileposer_pred_slots(
    acc: torch.Tensor,
    ori: torch.Tensor,
    src_watch: int,
    src_phone: int,
    dst_watch: torch.Tensor,
    dst_phone: torch.Tensor,
    acc_scale: float,
) -> torch.Tensor:
    """Scatter calibrated watch/phone IMU into predicted MobilePoser slots.

    ``dst_watch`` / ``dst_phone`` are per-frame absolute slots (0/1 and 2/3).
    Inject/calib stay on anatomical ``src_*``; only the pose-net packing
    remaps. Head (4) is always copied from the Head IMU channel.
    """
    t_len = acc.shape[0]
    a = torch.zeros(t_len, 5, 3, dtype=acc.dtype, device=acc.device)
    r = torch.zeros(t_len, 5, 3, 3, dtype=ori.dtype, device=ori.device)
    t = torch.arange(t_len, device=acc.device)
    dw = dst_watch.to(device=acc.device, dtype=torch.long)
    dp = dst_phone.to(device=acc.device, dtype=torch.long)
    a[t, dw] = acc[:, src_watch] / acc_scale
    r[t, dw] = ori[:, src_watch]
    a[t, dp] = acc[:, src_phone] / acc_scale
    r[t, dp] = ori[:, src_phone]
    a[:, HEAD] = acc[:, HEAD] / acc_scale
    r[:, HEAD] = ori[:, HEAD]
    return torch.cat([a.flatten(1), r.flatten(1)], dim=1)


def _pack_mode_for_name(name: str, pack: Optional[str] = None) -> str:
    if pack in ("gt", "pred"):
        return pack
    for key, _, mode in POSE_CONDITIONS:
        if key == name:
            return mode
    return "pred" if name in PRED_PACK_NAMES else "gt"


def pack_condition_imu(
    acc: torch.Tensor,
    ori: torch.Tensor,
    *,
    name: str,
    w_idx: int,
    p_idx: int,
    acc_scale: float,
    dst_watch: Optional[torch.Tensor] = None,
    dst_phone: Optional[torch.Tensor] = None,
    pack: Optional[str] = None,
) -> torch.Tensor:
    """Pack anatomical watch/phone (+Head) into GT or predicted MobilePoser slots."""
    if _pack_mode_for_name(name, pack) == "pred":
        if dst_watch is None or dst_phone is None:
            raise ValueError("pred packing requires dst_watch/dst_phone")
        return pack_mobileposer_pred_slots(
            acc, ori, w_idx, p_idx, dst_watch, dst_phone, acc_scale
        )
    return pack_mobileposer_imu(acc, ori, [w_idx, p_idx, HEAD], acc_scale)


def window_features(
    acc_w: torch.Tensor,
    ori_w: torch.Tensor,
    acc_p: torch.Tensor,
    ori_p: torch.Tensor,
    window_len: int,
    stride: int,
    acc_scale: float,
    uwb: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Pos-net windows. ``uwb`` is [T] meters for this combo; rot-net should use 24-d IMU only."""
    feats = []
    for start, _ in slide_windows(acc_w, window_len, stride):
        sl = slice(start, start + window_len)
        d = None if uwb is None else uwb[sl]
        feats.append(make_rms_features(acc_w[sl], ori_w[sl], acc_p[sl], ori_p[sl], acc_scale, uwb=d))
    if not feats:
        return None
    return torch.stack(feats, dim=0)


@torch.no_grad()
def predict_sides(
    pos_model,
    x: torch.Tensor,
    pos_mean: torch.Tensor,
    pos_std: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xn = _norm(x, pos_mean, pos_std).to(device)
    lw, lp = pos_model(xn)
    return lw.argmax(dim=-1).cpu(), lp.argmax(dim=-1).cpu()


@torch.no_grad()
def predict_rsb_windows(
    rot_model,
    x: torch.Tensor,
    slot_w: torch.Tensor,
    slot_p: torch.Tensor,
    rot_mean: torch.Tensor,
    rot_std: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xn = _norm(x, rot_mean, rot_std).to(device)
    sw = slot_w.to(device)
    sp = slot_p.to(device)
    (_, rw), (_, rp) = rot_model(xn, sw, sp)
    return rw.cpu(), rp.cpu()


def majority_side(pred: torch.Tensor) -> int:
    vals = [int(v) for v in pred.tolist()]
    return Counter(vals).most_common(1)[0][0]


def estimate_rsb_pair(
    rot_model,
    x: torch.Tensor,
    y_watch: int,
    y_phone: int,
    rot_mean: torch.Tensor,
    rot_std: torch.Tensor,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n = x.shape[0]
    sw, sp = sides_to_abs_slots(
        torch.full((n,), int(y_watch), dtype=torch.long),
        torch.full((n,), int(y_phone), dtype=torch.long),
    )
    rw, rp = predict_rsb_windows(rot_model, x, sw, sp, rot_mean, rot_std, device)
    return mean_rotation([rw[i] for i in range(n)]), mean_rotation([rp[i] for i in range(n)])


def inject_combo(
    acc_all: torch.Tensor,
    ori_all: torch.Tensor,
    w_idx: int,
    p_idx: int,
    offset_range: float,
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
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(int(seed))
    r_w, r_p = sample_rbs_pair(
        offset_range, gen, lo_deg, hi_deg, offset_mode, offset_phone_mode,
        watch_spin_axis=watch_spin_axis,
        watch_spin_lo_deg=watch_spin_lo_deg,
        watch_spin_hi_deg=watch_spin_hi_deg,
        watch_tilt_deg=watch_tilt_deg,
        phone_tilt_deg=phone_tilt_deg,
    )
    acc_obs, ori_obs = apply_slot_offset(acc_all, ori_all, w_idx, r_w)
    acc_obs, ori_obs = apply_slot_offset(acc_obs, ori_obs, p_idx, r_p)
    return acc_obs, ori_obs, r_w, r_p


def iter_segments(t_len: int, window_len: int) -> List[Tuple[int, int]]:
    """Non-overlapping pieces of length window_len; remainder joins the last."""
    if t_len < window_len:
        return []
    n = t_len // window_len
    segs = [(i * window_len, (i + 1) * window_len) for i in range(n - 1)]
    segs.append(((n - 1) * window_len, t_len))
    return segs


def inject_piecewise(
    acc_all: torch.Tensor,
    ori_all: torch.Tensor,
    w_idx: int,
    p_idx: int,
    offset_range: float,
    seed: int,
    window_len: int,
    lo_deg: float = 0.0,
    hi_deg: float | None = None,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """R_BS constant inside each window_len segment, independent across segments."""
    t_len = acc_all.shape[0]
    acc_obs = acc_all.clone()
    ori_obs = ori_all.clone()
    r_w_t = acc_all.new_zeros(t_len, 3, 3)
    r_p_t = acc_all.new_zeros(t_len, 3, 3)
    eye = torch.eye(3, dtype=acc_all.dtype)
    r_w_t[:] = eye
    r_p_t[:] = eye
    for start, end in iter_segments(t_len, window_len):
        gen = torch.Generator().manual_seed(int(seed) + 100003 * int(start))
        r_w, r_p = sample_rbs_pair(
            offset_range, gen, lo_deg, hi_deg, offset_mode, offset_phone_mode,
            watch_spin_axis=watch_spin_axis,
            watch_spin_lo_deg=watch_spin_lo_deg,
            watch_spin_hi_deg=watch_spin_hi_deg,
            watch_tilt_deg=watch_tilt_deg,
            phone_tilt_deg=phone_tilt_deg,
        )
        sl = slice(start, end)
        acc_obs[sl, w_idx], ori_obs[sl, w_idx] = apply_mount_offset(
            acc_all[sl, w_idx], ori_all[sl, w_idx], r_w
        )
        acc_obs[sl, p_idx], ori_obs[sl, p_idx] = apply_mount_offset(
            acc_all[sl, p_idx], ori_all[sl, p_idx], r_p
        )
        r_w_t[sl] = r_w
        r_p_t[sl] = r_p
    return acc_obs, ori_obs, r_w_t, r_p_t


def window_features_span(
    acc_w: torch.Tensor,
    ori_w: torch.Tensor,
    acc_p: torch.Tensor,
    ori_p: torch.Tensor,
    start: int,
    end: int,
    window_len: int,
    stride: int,
    acc_scale: float,
    uwb: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    feats = []
    last = end - window_len
    if last < start:
        return None
    for s in range(int(start), int(last) + 1, stride):
        sl = slice(s, s + window_len)
        d = None if uwb is None else uwb[sl]
        feats.append(make_rms_features(acc_w[sl], ori_w[sl], acc_p[sl], ori_p[sl], acc_scale, uwb=d))
    if not feats:
        return None
    return torch.stack(feats, dim=0)


def _calib_range(acc_all, ori_all, slot, r_sb, start, end) -> None:
    a, o = calibrate_with_rsb(acc_all[start:end, slot], ori_all[start:end, slot], r_sb)
    acc_all[start:end, slot] = a
    ori_all[start:end, slot] = o


def cascade_calibrated(
    acc_all: torch.Tensor,
    ori_all: torch.Tensor,
    *,
    w_idx: int,
    p_idx: int,
    y_watch: int,
    y_phone: int,
    seq_i: int,
    offset_range: float,
    seed: int,
    window_len: int,
    stride: int,
    acc_scale: float,
    pos_model,
    rot_model,
    pos_mean: torch.Tensor,
    pos_std: torch.Tensor,
    rot_mean: torch.Tensor,
    rot_std: torch.Tensor,
    device: torch.device,
    lo_deg: float = 0.0,
    hi_deg: float | None = None,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
    uwb4: Optional[torch.Tensor] = None,
) -> Optional[Dict[str, Any]]:
    """Return acc/ori streams for packing × calibration (six pose conditions).

    Streams (calib on anatomical watch/phone, sliding-window overwrite):
      none     — R_MS, no calib
      pred_seq — dual with predicted slot one-hot (hat R_SB^2)
      gt_slot  — dual with GT slot one-hot (hat R_SB^1)
      oracle   — injected true R_SB for that window

    R_BS is piecewise-constant at inject. Calib writes ``[s, s+window_len)``;
    later windows overwrite; uncovered frames stay R_MS (no extra calib).
    Pred-pack ``dst_watch``/``dst_phone`` use per-window predicted slots;
    the uncovered tail of a segment is filled with that segment's last
    window prediction (not GT slots). GT-pack ignores ``dst_*``.
    """
    acc_obs, ori_obs, r_w_t, r_p_t = inject_piecewise(
        acc_all, ori_all, w_idx, p_idx, offset_range, seed, window_len,
        lo_deg=lo_deg, hi_deg=hi_deg, offset_mode=offset_mode,
        offset_phone_mode=offset_phone_mode,
        watch_spin_axis=watch_spin_axis,
        watch_spin_lo_deg=watch_spin_lo_deg,
        watch_spin_hi_deg=watch_spin_hi_deg,
        watch_tilt_deg=watch_tilt_deg,
        phone_tilt_deg=phone_tilt_deg,
    )
    segs = iter_segments(acc_obs.shape[0], window_len)
    if not segs:
        return None
    acc_pred, ori_pred = acc_obs.clone(), ori_obs.clone()
    acc_gt, ori_gt = acc_obs.clone(), ori_obs.clone()
    acc_or, ori_or = acc_obs.clone(), ori_obs.clone()
    t_len = acc_obs.shape[0]
    # Pred-pack destinations; -1 until a window (or segment-tail fill) writes.
    dst_watch = torch.full((t_len,), -1, dtype=torch.long)
    dst_phone = torch.full((t_len,), -1, dtype=torch.long)
    sw_gt = torch.tensor([int(y_watch)], dtype=torch.long)
    sp_gt = torch.tensor([int(y_phone) + 2], dtype=torch.long)
    all_pw, all_pp = [], []
    n_win_ok = 0
    n_win = 0
    last_dw = last_dp = None
    for start, end in segs:
        last = end - window_len
        if last < start:
            continue
        last_e = None
        for s in range(int(start), int(last) + 1, stride):
            e = s + window_len
            sl = slice(s, e)
            feat24 = make_rms_features(
                acc_obs[sl, w_idx],
                ori_obs[sl, w_idx],
                acc_obs[sl, p_idx],
                ori_obs[sl, p_idx],
                acc_scale,
            ).unsqueeze(0)
            feat_pos = feat24
            if uwb4 is not None:
                d = slice_combo_uwb(uwb4, s, window_len, y_watch, y_phone)
                feat_pos = torch.cat([feat24, d.view(1, -1, 1).to(dtype=feat24.dtype)], dim=-1)
            pw, pp = predict_sides(pos_model, feat_pos, pos_mean, pos_std, device)
            yw_hat, yp_hat = int(pw[0].item()), int(pp[0].item())
            dw_hat, dp_hat = sides_to_abs_slots(yw_hat, yp_hat)
            dst_watch[s:e] = int(dw_hat)
            dst_phone[s:e] = int(dp_hat)
            last_dw, last_dp, last_e = int(dw_hat), int(dp_hat), int(e)
            all_pw.append(yw_hat)
            all_pp.append(yp_hat)
            n_win += 1
            n_win_ok += int(yw_hat == y_watch and yp_hat == y_phone)
            sw_pr = torch.tensor([int(dw_hat)], dtype=torch.long)
            sp_pr = torch.tensor([int(dp_hat)], dtype=torch.long)
            rw_hat, rp_hat = predict_rsb_windows(
                rot_model, feat24, sw_pr, sp_pr, rot_mean, rot_std, device
            )
            rw_gs, rp_gs = predict_rsb_windows(
                rot_model, feat24, sw_gt, sp_gt, rot_mean, rot_std, device
            )
            _calib_range(acc_pred, ori_pred, w_idx, rw_hat[0], s, e)
            _calib_range(acc_pred, ori_pred, p_idx, rp_hat[0], s, e)
            _calib_range(acc_gt, ori_gt, w_idx, rw_gs[0], s, e)
            _calib_range(acc_gt, ori_gt, p_idx, rp_gs[0], s, e)
            _calib_range(acc_or, ori_or, w_idx, r_w_t[s], s, e)
            _calib_range(acc_or, ori_or, p_idx, r_p_t[s], s, e)
        if last_e is not None and last_e < int(end):
            dst_watch[last_e:end] = last_dw
            dst_phone[last_e:end] = last_dp
    if not all_pw:
        return None
    unset = dst_watch < 0
    if bool(unset.any()) and last_dw is not None:
        dst_watch[unset] = last_dw
        dst_phone[unset] = last_dp
    win_rate = n_win_ok / max(n_win, 1)
    return {
        "none": (acc_obs, ori_obs),
        "pred_seq": (acc_pred, ori_pred),
        "gt_slot": (acc_gt, ori_gt),
        "oracle": (acc_or, ori_or),
        "dst_watch": dst_watch,
        "dst_phone": dst_phone,
        "meta": {
            "y_watch": y_watch,
            "y_phone": y_phone,
            "pred_watch": int(all_pw[-1]),
            "pred_phone": int(all_pp[-1]),
            "joint_ok": int(win_rate >= 0.5),
            "seg_joint_ok_rate": win_rate,
            "n_windows": n_win,
            "seq_i": seq_i,
        },
    }


def slot_correctness(
    dst_watch: torch.Tensor,
    dst_phone: torch.Tensor,
    w_idx: int,
    p_idx: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-frame predicted pack slots vs anatomical GT.

    Returns ``(valid, watch_ok, phone_ok)`` bool tensors [T].
    ``dst_* < 0`` (unset) is invalid and is excluded from strata.
    """
    dw = dst_watch.detach().cpu().long().view(-1)
    dp = dst_phone.detach().cpu().long().view(-1)
    valid = (dw >= 0) & (dp >= 0)
    watch_ok = valid & (dw == int(w_idx))
    phone_ok = valid & (dp == int(p_idx))
    return valid, watch_ok, phone_ok


def slot_strata_masks(
    valid: torch.Tensor,
    watch_ok: torch.Tensor,
    phone_ok: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    return {
        "both_ok": valid & watch_ok & phone_ok,
        "watch_ok_phone_bad": valid & watch_ok & ~phone_ok,
        "watch_bad_phone_ok": valid & ~watch_ok & phone_ok,
        "both_bad": valid & ~watch_ok & ~phone_ok,
    }


def new_slot_strata_state(
    cond_keys: Sequence[str] = POSE_CONDITION_KEYS,
) -> Dict[str, Any]:
    empty = {k: {"n": 0, "sum_body": 0.0, "sum_lw": 0.0, "sum_rw": 0.0} for k in SLOT_STRATA_KEYS}
    return {
        "n_valid": 0,
        "n_watch_ok": 0,
        "n_phone_ok": 0,
        "n_joint_ok": 0,
        "by_condition": {str(c): {k: dict(v) for k, v in empty.items()} for c in cond_keys},
    }


def accumulate_slot_match(
    state: Dict[str, Any],
    valid: torch.Tensor,
    watch_ok: torch.Tensor,
    phone_ok: torch.Tensor,
) -> None:
    state["n_valid"] += int(valid.sum().item())
    state["n_watch_ok"] += int(watch_ok.sum().item())
    state["n_phone_ok"] += int(phone_ok.sum().item())
    state["n_joint_ok"] += int((watch_ok & phone_ok).sum().item())


def accumulate_slot_strata_cond(
    state: Dict[str, Any],
    cond: str,
    valid: torch.Tensor,
    watch_ok: torch.Tensor,
    phone_ok: torch.Tensor,
    body_cm: torch.Tensor,
    lw_cm: torch.Tensor,
    rw_cm: torch.Tensor,
) -> None:
    body = body_cm.detach().cpu().float().view(-1)
    lw = lw_cm.detach().cpu().float().view(-1)
    rw = rw_cm.detach().cpu().float().view(-1)
    valid = valid.view(-1)
    watch_ok = watch_ok.view(-1)
    phone_ok = phone_ok.view(-1)
    t = min(
        int(valid.numel()),
        int(watch_ok.numel()),
        int(phone_ok.numel()),
        int(body.numel()),
        int(lw.numel()),
        int(rw.numel()),
    )
    valid = valid[:t]
    watch_ok = watch_ok[:t]
    phone_ok = phone_ok[:t]
    body = body[:t]
    lw = lw[:t]
    rw = rw[:t]
    buckets = state["by_condition"][cond]
    for key, mask in slot_strata_masks(valid, watch_ok, phone_ok).items():
        n = int(mask.sum().item())
        if n == 0:
            continue
        buckets[key]["n"] += n
        buckets[key]["sum_body"] += float(body[mask].sum().item())
        buckets[key]["sum_lw"] += float(lw[mask].sum().item())
        buckets[key]["sum_rw"] += float(rw[mask].sum().item())


def _mean_or_none(total: float, n: int) -> float | None:
    if n <= 0:
        return None
    return float(total / n)


def summarize_slot_strata(state: Dict[str, Any]) -> Dict[str, Any]:
    n_valid = int(state["n_valid"])
    n_w = int(state["n_watch_ok"])
    n_p = int(state["n_phone_ok"])
    n_j = int(state["n_joint_ok"])
    by_condition: Dict[str, Any] = {}
    for cond, buckets in state["by_condition"].items():
        n_cond = sum(int(v["n"]) for v in buckets.values())
        row = {}
        for key in SLOT_STRATA_KEYS:
            n = int(buckets[key]["n"])
            row[key] = {
                "n_frames": n,
                "frac": (n / n_cond) if n_cond else 0.0,
                "positional_cm": _mean_or_none(buckets[key]["sum_body"], n),
                "left_wrist_cm": _mean_or_none(buckets[key]["sum_lw"], n),
                "right_wrist_cm": _mean_or_none(buckets[key]["sum_rw"], n),
            }
        by_condition[cond] = row
    frac = {
        k: (n_j / n_valid) if n_valid and k == "both_ok" else 0.0
        for k in SLOT_STRATA_KEYS
    }
    if n_valid:
        n_watch_only = n_w - n_j
        n_phone_only = n_p - n_j
        n_both_bad = n_valid - n_w - n_p + n_j
        frac = {
            "both_ok": n_j / n_valid,
            "watch_ok_phone_bad": n_watch_only / n_valid,
            "watch_bad_phone_ok": n_phone_only / n_valid,
            "both_bad": n_both_bad / n_valid,
        }
    return {
        "protocol": (
            "Per-frame predicted pack slots (dst_watch/dst_phone) vs anatomical "
            "GT (w_idx/p_idx). Errors are pelvis-aligned joint position (cm): "
            "body = mean of 24 SMPL joints; wrists = SMPL 20/21. "
            "Strata pool frames (not combo-run means). "
            "gt_* still packs GT slots; labels follow the predicted dst_* so "
            "gt_* vs pred_* isolates packing. "
            "watch_ok_phone_bad = 表对机错; watch_bad_phone_ok = 表错机对."
        ),
        "smpl_left_wrist": SMPL_LEFT_WRIST,
        "smpl_right_wrist": SMPL_RIGHT_WRIST,
        "n_frames": n_valid,
        "watch_ok_rate": (n_w / n_valid) if n_valid else None,
        "phone_ok_rate": (n_p / n_valid) if n_valid else None,
        "joint_ok_rate": (n_j / n_valid) if n_valid else None,
        "frac": frac,
        "by_condition": by_condition,
    }


def frame_pos_cm_from_je(je: torch.Tensor) -> Dict[str, torch.Tensor]:
    """``je`` is [T, 24] metres from FullMotionEvaluator."""
    j = je.detach().cpu().float()
    return {
        "positional_cm": j.mean(dim=1) * 100.0,
        "left_wrist_cm": j[:, SMPL_LEFT_WRIST] * 100.0,
        "right_wrist_cm": j[:, SMPL_RIGHT_WRIST] * 100.0,
    }


@torch.no_grad()
def run_pose(
    pose_net,
    imu_60: torch.Tensor,
    pose_gt: torch.Tensor,
    tran_gt: torch.Tensor,
    evaluator,
    future: int = 5,
    return_frames: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    pose_net.reset()
    device = next(pose_net.parameters()).device
    x = imu_60.to(device)
    pose_t = pose_gt.to(device)
    tran_t = tran_gt.to(device)
    padded = torch.cat([x, x[-1:].repeat(future, 1)], dim=0)
    outs = [pose_net.forward_online(f) for f in padded]
    pose_p, _, tran_p, _ = [torch.stack(v)[future:] for v in zip(*outs)]
    if return_frames:
        err, je = evaluator.eval(pose_p, pose_t, tran_p=tran_p, tran_t=tran_t, return_je=True)
        return err.cpu(), frame_pos_cm_from_je(je)
    return evaluator.eval(pose_p, pose_t, tran_p=tran_p, tran_t=tran_t)


@torch.no_grad()
def predict_pose_sequence(
    pose_net,
    imu_60: torch.Tensor,
    future: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (pose_p [T,24,3,3], tran_p [T,3]) on CPU."""
    pose_net.reset()
    device = next(pose_net.parameters()).device
    x = imu_60.to(device)
    padded = torch.cat([x, x[-1:].repeat(future, 1)], dim=0)
    outs = [pose_net.forward_online(f) for f in padded]
    pose_p, _, tran_p, _ = [torch.stack(v)[future:] for v in zip(*outs)]
    return pose_p.detach().cpu(), tran_p.detach().cpu()


def _err_dict(stack: torch.Tensor) -> Dict[str, Dict[str, float]]:
    mean = stack.mean(dim=0)
    out = {}
    for i, name in enumerate(METRIC_NAMES):
        out[name] = {"mean": float(mean[i, 0]), "std": float(mean[i, 1])}
    return out


def combo_name(y_watch: int, y_phone: int) -> str:
    w_idx, p_idx = combo_to_indices(y_watch, y_phone)
    names = ("lw", "rw", "lp", "rp")
    return f"{names[w_idx]}_{names[p_idx]}_h"


def collect_amass_pose(
    processed_dir: Path,
    subsets: List[str],
    max_seqs: int,
    window_len: int,
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    seqs = []
    for name in subsets:
        path = processed_dir / f"{name}.pt"
        if not path.exists():
            continue
        data = torch.load(path, map_location="cpu")
        for acc, ori, pose, tran in zip(
            data["acc"], data["ori"], data["pose"], data["tran"]
        ):
            if acc.shape[0] < window_len or acc.shape[1] < 5:
                continue
            seqs.append((acc, ori, pose, tran))
            if len(seqs) >= max_seqs:
                return seqs
    return seqs


def collect_imuposer_pose(
    path: Path, max_seqs: int, window_len: int
) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    data = torch.load(path, map_location="cpu")
    seqs = []
    n = min(len(data["acc"]), max_seqs)
    for i in range(n):
        acc, ori, pose, tran = (
            data["acc"][i],
            data["ori"][i],
            data["pose"][i],
            data["tran"][i],
        )
        if acc.shape[0] < window_len or acc.shape[1] < 5:
            continue
        seqs.append((acc, ori, pose, tran))
    return seqs


def collect_imuposer_by_ids(
    path: Path, seq_ids: Sequence[int], window_len: int
) -> Tuple[List[int], List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Load selected IMUPoser sequences; returned ids keep file indices for seeding."""
    data = torch.load(path, map_location="cpu")
    n = len(data["acc"])
    ids: List[int] = []
    seqs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for seq_i in seq_ids:
        i = int(seq_i)
        if i < 0 or i >= n:
            continue
        acc, ori, pose, tran = (
            data["acc"][i],
            data["ori"][i],
            data["pose"][i],
            data["tran"][i],
        )
        if acc.shape[0] < window_len or acc.shape[1] < 5:
            continue
        ids.append(i)
        seqs.append((acc, ori, pose, tran))
    return ids, seqs


def load_imuposer_pose_one(
    path: Path, seq_i: int, window_len: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    data = torch.load(path, map_location="cpu")
    if seq_i < 0 or seq_i >= len(data["acc"]):
        return None
    acc, ori, pose, tran = (
        data["acc"][seq_i],
        data["ori"][seq_i],
        data["pose"][seq_i],
        data["tran"][seq_i],
    )
    if acc.shape[0] < window_len or acc.shape[1] < 5:
        return None
    return acc, ori, pose, tran
