#!/usr/bin/env python3
"""
Week3 step 3: cascade R_SB → R_MB → MobilePoser pose.

    R_MB = R_MS @ R̂_SB^T ,  a_M unchanged

Six pose conditions (2 packing × 3 calib), lower positional_cm better:

  1 gt_true   — GT slots, true R_SB
  2 gt_hat1   — GT slots, dual(GT-slot) hat R_SB^1
  3 gt_none   — GT slots, no calib (R_MS)
  4 pred_true — predicted slots, true R_SB
  5 pred_hat2 — predicted slots, dual(pred-slot) hat R_SB^2  (the cascade)
  6 pred_none — predicted slots, no calib (R_MS)

Inject/calib stay on anatomical watch/phone. Sliding-window overwrite;
uncovered tail stays R_MS (no extra calib). Pred-pack fills that tail
with the last window's predicted slots (not GT). No sequence/segment
slot vote.

Per-frame slot strata (always on): dst_watch/dst_phone vs GT w_idx/p_idx
→ both_ok / watch_ok_phone_bad (表对机错) / watch_bad_phone_ok (表错机对)
/ both_bad, with pelvis-aligned body MPJPE and SMPL L/R wrist (20/21) cm.
Frame-pooled; not the same averaging as the combo-run 2x3 table.
Use --no-slot-strata to skip.

Usage (repo root; needs MobilePoser checkpoints/weights.pth):
  python experiments/week3_pos_rsb/eval_step3.py \
      --config experiments/week3_pos_rsb/configs/haar.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
from tqdm import tqdm

_EXP_DIR = Path(__file__).resolve().parent
_REPO = _EXP_DIR.parents[1]
_MP_DIR = _REPO / "mobileposer"
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from cascade_pose import (  # noqa: E402
    METRIC_NAMES,
    POSE_CONDITION_KEYS,
    POSE_CONDITION_LABELS,
    POSE_CONDITIONS,
    SLOT_STRATA_KEYS,
    accumulate_slot_match,
    accumulate_slot_strata_cond,
    cascade_calibrated,
    collect_amass_pose,
    collect_imuposer_by_ids,
    collect_imuposer_pose,
    combo_name,
    new_slot_strata_state,
    pack_condition_imu,
    run_pose,
    slot_correctness,
    summarize_slot_strata,
    _err_dict,
)
from dataset import load_config, load_norm_stats, offset_euler_bounds, offset_mode_from_cfg, offset_protocol_text, device_offset_modes, resolve_path, set_seed, wrist_spin_kwargs_from_cfg  # noqa: E402
from dataset.pos_dataset import amass_seed_offset  # noqa: E402
from models import PosClassifier, RotExtrinsicDualNet  # noqa: E402

sys.modules.pop("models", None)
if str(_MP_DIR) not in sys.path:
    sys.path.insert(0, str(_MP_DIR))


def _pose_combos(cfg: Dict[str, Any]) -> List[Tuple[str, int, int]]:
    raw = (cfg.get("step3") or {}).get("pose_combos") or [[0, 0], [0, 1], [1, 0], [1, 1]]
    out = []
    for pair in raw:
        yw, yp = int(pair[0]), int(pair[1])
        out.append((combo_name(yw, yp), yw, yp))
    return out


def eval_source(
    seqs: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    pos_model,
    rot_model,
    pose_net,
    evaluator,
    window_len: int,
    stride: int,
    acc_scale: float,
    offset_range: float,
    seed: int,
    seed_extra: int,
    combos: List[Tuple[str, int, int]],
    pos_mean: torch.Tensor,
    pos_std: torch.Tensor,
    rot_mean: torch.Tensor,
    rot_std: torch.Tensor,
    device: torch.device,
    desc: str,
    lo_deg: float = 0.0,
    hi_deg: float | None = None,
    offset_mode: str = "haar",
    offset_phone_mode: str | None = None,
    seq_ids: List[int] | None = None,
    slot_strata: bool = True,
    watch_spin_axis: int = 0,
    watch_spin_lo_deg: float = -180.0,
    watch_spin_hi_deg: float = 180.0,
    watch_tilt_deg: float = 15.0,
    phone_tilt_deg: float = 15.0,
) -> Dict[str, Any]:
    keys = POSE_CONDITION_KEYS
    pooled = {k: [] for k in keys}
    per_combo: Dict[str, Dict[str, List[torch.Tensor]]] = {
        name: {k: [] for k in keys} for name, _, _ in combos
    }
    n_used = 0
    n_joint_ok = 0
    n_combo_runs = 0
    pred_ok: List[torch.Tensor] = []
    pred_bad: List[torch.Tensor] = []
    per_seq: List[Dict[str, Any]] = []
    strata_state = new_slot_strata_state() if slot_strata else None

    for i, (acc_all, ori_all, pose_gt, tran_gt) in enumerate(tqdm(seqs, desc=desc)):
        seq_i = int(seq_ids[i]) if seq_ids is not None else i
        if acc_all.shape[0] < window_len or acc_all.shape[1] < 5:
            continue
        acc_all = acc_all[:, :5].float()
        ori_all = ori_all[:, :5].float()
        pose_gt = pose_gt.float()
        tran_gt = tran_gt.float()
        seq_ok = False
        seq_pool = {k: [] for k in keys}
        seq_joint = 0
        seq_combos = 0
        for cname, yw, yp in combos:
            w_idx = 0 if yw == 0 else 1
            p_idx = 2 if yp == 0 else 3
            pack = cascade_calibrated(
                acc_all,
                ori_all,
                w_idx=w_idx,
                p_idx=p_idx,
                y_watch=yw,
                y_phone=yp,
                seq_i=seq_i,
                offset_range=offset_range,
                seed=amass_seed_offset(seq_i, yw, yp, seed + seed_extra),
                window_len=window_len,
                stride=stride,
                acc_scale=acc_scale,
                pos_model=pos_model,
                rot_model=rot_model,
                pos_mean=pos_mean,
                pos_std=pos_std,
                rot_mean=rot_mean,
                rot_std=rot_std,
                device=device,
                lo_deg=lo_deg,
                hi_deg=hi_deg,
                offset_mode=offset_mode,
                offset_phone_mode=offset_phone_mode,
                watch_spin_axis=watch_spin_axis,
                watch_spin_lo_deg=watch_spin_lo_deg,
                watch_spin_hi_deg=watch_spin_hi_deg,
                watch_tilt_deg=watch_tilt_deg,
                phone_tilt_deg=phone_tilt_deg,
            )
            if pack is None:
                continue
            n_combo_runs += 1
            joint_ok = int(pack["meta"]["joint_ok"])
            n_joint_ok += joint_ok
            valid = watch_ok = phone_ok = None
            if strata_state is not None:
                t_pose = int(pose_gt.shape[0])
                valid, watch_ok, phone_ok = slot_correctness(
                    pack["dst_watch"][:t_pose],
                    pack["dst_phone"][:t_pose],
                    w_idx,
                    p_idx,
                )
                accumulate_slot_match(strata_state, valid, watch_ok, phone_ok)
            for cond, stream, pack_mode in POSE_CONDITIONS:
                acc_c, ori_c = pack[stream]
                imu = pack_condition_imu(
                    acc_c,
                    ori_c,
                    name=cond,
                    w_idx=w_idx,
                    p_idx=p_idx,
                    acc_scale=acc_scale,
                    dst_watch=pack["dst_watch"],
                    dst_phone=pack["dst_phone"],
                    pack=pack_mode,
                )
                if strata_state is not None:
                    err, frames = run_pose(
                        pose_net, imu, pose_gt, tran_gt, evaluator, return_frames=True
                    )
                    err = err.cpu()
                    accumulate_slot_strata_cond(
                        strata_state,
                        cond,
                        valid,
                        watch_ok,
                        phone_ok,
                        frames["positional_cm"],
                        frames["left_wrist_cm"],
                        frames["right_wrist_cm"],
                    )
                else:
                    err = run_pose(pose_net, imu, pose_gt, tran_gt, evaluator).cpu()
                per_combo[cname][cond].append(err)
                pooled[cond].append(err)
                seq_pool[cond].append(err)
                if cond == "pred_hat2":
                    (pred_ok if joint_ok else pred_bad).append(err)
            seq_ok = True
            seq_combos += 1
            seq_joint += joint_ok
        if seq_ok:
            n_used += 1
            row: Dict[str, Any] = {
                "seq_i": seq_i,
                "n_combos": seq_combos,
                "joint_ok_rate": seq_joint / max(seq_combos, 1),
            }
            pos_i = METRIC_NAMES.index("positional_cm")
            ang_i = METRIC_NAMES.index("angular_deg")
            for name in keys:
                stacked = torch.stack(seq_pool[name], dim=0)
                row[name] = {
                    "positional_cm": float(stacked[:, pos_i, 0].mean()),
                    "angular_deg": float(stacked[:, ang_i, 0].mean()),
                }
            per_seq.append(row)

    def _summarize(parts: Dict[str, List[torch.Tensor]]) -> Dict[str, Any]:
        return {
            name: (_err_dict(torch.stack(errs, dim=0)) if errs else None)
            for name, errs in parts.items()
        }

    return {
        "n_sequences_used": n_used,
        "n_combo_runs": n_combo_runs,
        "seq_joint_ok_rate": (n_joint_ok / n_combo_runs) if n_combo_runs else float("nan"),
        "n_pred_joint_ok": len(pred_ok),
        "n_pred_joint_bad": len(pred_bad),
        "combos": [c[0] for c in combos],
        "results": _summarize(pooled),
        "pred_hat2_joint_ok": _err_dict(torch.stack(pred_ok, dim=0)) if pred_ok else None,
        "pred_hat2_joint_bad": _err_dict(torch.stack(pred_bad, dim=0)) if pred_bad else None,
        "per_combo": {name: _summarize(parts) for name, parts in per_combo.items()},
        "per_seq": per_seq,
        "seq_ids": seq_ids,
        "slot_strata": summarize_slot_strata(strata_state) if strata_state is not None else None,
    }


def _print_block(title: str, block: Dict[str, Any]) -> None:
    print(f"\n======== {title} n_seq={block['n_sequences_used']} ========")
    print(
        f"  combo_runs={block['n_combo_runs']}  "
        f"seq-joint-ok={block['seq_joint_ok_rate']:.3f}"
    )
    print(f"  {'cond':<12} {'pos_cm':>8} {'ang_deg':>8} {'sip_deg':>8} {'mesh_cm':>8}")
    for name in POSE_CONDITION_KEYS:
        row = block["results"].get(name)
        if not row:
            continue
        print(
            f"  {name:<12} {row['positional_cm']['mean']:8.2f} "
            f"{row['angular_deg']['mean']:8.2f} "
            f"{row['sip_deg']['mean']:8.2f} "
            f"{row['mesh_cm']['mean']:8.2f}"
        )
    r = block["results"]

    def _pos(name: str) -> str:
        row = r.get(name)
        if not row:
            return "   n/a"
        return f"{row['positional_cm']['mean']:6.2f}"

    print("  positional_cm 2x3 (pack \\ calib):")
    print(f"  {'':<10} {'true R_SB':>10} {'hat R_SB':>10} {'no calib':>10}")
    print(f"  {'GT pack':<10} {_pos('gt_true'):>10} {_pos('gt_hat1'):>10} {_pos('gt_none'):>10}")
    print(f"  {'Pred pack':<10} {_pos('pred_true'):>10} {_pos('pred_hat2'):>10} {_pos('pred_none'):>10}")
    ok_row = block.get("pred_hat2_joint_ok")
    bad_row = block.get("pred_hat2_joint_bad")
    if ok_row:
        print(
            f"  pred_hat2|OK n={block.get('n_pred_joint_ok', 0):<3} "
            f"{ok_row['positional_cm']['mean']:8.2f} "
            f"{ok_row['angular_deg']['mean']:8.2f}"
        )
    if bad_row:
        print(
            f"  pred_hat2|BAD n={block.get('n_pred_joint_bad', 0):<2} "
            f"{bad_row['positional_cm']['mean']:8.2f} "
            f"{bad_row['angular_deg']['mean']:8.2f}"
        )
    _print_slot_strata(block.get("slot_strata"))


def _fmt_cm(val: float | None) -> str:
    if val is None:
        return "   n/a"
    return f"{val:6.2f}"


def _print_slot_strata(strata: Dict[str, Any] | None) -> None:
    if not strata:
        return
    print("  slot strata (pred pack vs GT; frame-pooled cm):")
    wr = strata.get("watch_ok_rate")
    pr = strata.get("phone_ok_rate")
    jr = strata.get("joint_ok_rate")
    print(
        f"  n_frames={strata.get('n_frames', 0)}  "
        f"watch_ok={wr if wr is None else f'{wr:.3f}'}  "
        f"phone_ok={pr if pr is None else f'{pr:.3f}'}  "
        f"joint_ok={jr if jr is None else f'{jr:.3f}'}"
    )
    labs = ("both_ok", "表对机错", "表错机对", "both_bad")
    print(f"  {'':<18} {labs[0]:>10} {labs[1]:>10} {labs[2]:>10} {labs[3]:>10}")
    frac = strata.get("frac") or {}
    print(
        f"  {'frac':<18} "
        + " ".join(f"{frac.get(k, 0.0):10.3f}" for k in SLOT_STRATA_KEYS)
    )
    by_c = strata.get("by_condition") or {}
    for cond in ("pred_true", "pred_hat2", "gt_true"):
        row = by_c.get(cond)
        if not row:
            continue
        print(
            f"  {cond+' body':<18} "
            + " ".join(_fmt_cm(row[k]["positional_cm"]).rjust(10) for k in SLOT_STRATA_KEYS)
        )
        print(
            f"  {cond+' Lwr':<18} "
            + " ".join(_fmt_cm(row[k]["left_wrist_cm"]).rjust(10) for k in SLOT_STRATA_KEYS)
        )
        print(
            f"  {cond+' Rwr':<18} "
            + " ".join(_fmt_cm(row[k]["right_wrist_cm"]).rjust(10) for k in SLOT_STRATA_KEYS)
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/week3_pos_rsb/configs/default.yaml",
    )
    parser.add_argument("--pos-checkpoint", type=str, default=None)
    parser.add_argument("--rot-checkpoint", type=str, default=None)
    parser.add_argument("--mobileposer-checkpoint", type=str, default=None)
    parser.add_argument("--skip-amass", action="store_true")
    parser.add_argument("--skip-imuposer", action="store_true")
    parser.add_argument("--max-seqs", type=int, default=None)
    parser.add_argument(
        "--seq-ids",
        type=str,
        default=None,
        help="IMUPoser file indices, e.g. 5,7,10. Uses true ids for R_BS seeds. Implies skip-amass.",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--log-dir", type=str, default=None)
    parser.add_argument(
        "--no-slot-strata",
        action="store_true",
        help="Skip per-frame pack-slot vs GT strata (body / L-R wrist cm).",
    )
    args = parser.parse_args()

    cfg = load_config(resolve_path(args.config))
    set_seed(cfg["experiment"]["seed"])
    device_name = args.device or (
        cfg["train"]["device"] if torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device_name)

    # MobilePoser helpers bind model_config.device at import; keep them aligned.
    sys.path.insert(0, str(_MP_DIR))
    import config as mp_cfg  # noqa: WPS433

    mp_cfg.model_config.device = device
    from eval_mocap import PoseEvaluator  # noqa: E402, WPS433
    from utils.model_utils import load_model  # noqa: E402, WPS433

    step2 = cfg.get("step2") or {}
    step3 = cfg.get("step3") or {}
    pos_ckpt = resolve_path(args.pos_checkpoint or cfg["eval"]["checkpoint"])
    rot_ckpt = resolve_path(
        args.rot_checkpoint
        or step2.get("week2_dual_checkpoint")
        or "experiments/week2_rot_ext/outputs/checkpoints/best_rot_err_dual.pt"
    )
    mp_ckpt = resolve_path(
        args.mobileposer_checkpoint
        or step3.get("mobileposer_checkpoint")
        or "checkpoints/weights.pth"
    )
    pos_stats_pt = resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt"
    rot_stats_pt = resolve_path(
        step2.get("week2_dual_norm_stats")
        or "experiments/week2_rot_ext/outputs/data/norm_stats_dual.pt"
    )
    for p in (pos_ckpt, rot_ckpt, mp_ckpt, pos_stats_pt, rot_stats_pt):
        if not p.exists():
            raise FileNotFoundError(p)

    pos_stats = load_norm_stats(pos_stats_pt)
    rot_stats = load_norm_stats(rot_stats_pt)
    pos_mean = pos_stats["mean"].float().view(1, 1, -1).to(device)
    pos_std = pos_stats["std"].float().view(1, 1, -1).clamp_min(1e-6).to(device)
    rot_mean = rot_stats["mean"].float().view(1, 1, -1).to(device)
    rot_std = rot_stats["std"].float().view(1, 1, -1).clamp_min(1e-6).to(device)

    pos_model = PosClassifier(
        n_input=cfg["data"]["input_dim"],
        n_hidden=cfg["model"]["n_hidden"],
        n_lstm_layers=cfg["model"]["n_lstm_layers"],
        bidirectional=cfg["model"]["bidirectional"],
        dropout=0.0,
    ).to(device)
    pos_payload = torch.load(pos_ckpt, map_location=device)
    pos_model.load_state_dict(pos_payload["model"])
    pos_model.eval()

    rot_model = RotExtrinsicDualNet(
        feat_dim=24,
        n_slots=4,
        n_hidden=cfg["model"]["n_hidden"],
        n_lstm_layers=cfg["model"]["n_lstm_layers"],
        bidirectional=cfg["model"]["bidirectional"],
        dropout=0.0,
        use_slot_onehot=True,
    ).to(device)
    rot_payload = torch.load(rot_ckpt, map_location=device)
    rot_model.load_state_dict(rot_payload["model"])
    rot_model.eval()

    pose_net = load_model(str(mp_ckpt))
    pose_net.to(device)
    pose_net.eval()
    evaluator = PoseEvaluator()

    window_len = int(cfg["data"]["window_len"])
    stride = int(cfg["data"]["test_stride"])
    acc_scale = float(cfg["data"]["acc_scale"])
    offset_range = float(cfg["data"]["offset_range_deg"])
    lo_deg, hi_deg = offset_euler_bounds(cfg["data"])
    yaml_offset_mode = offset_mode_from_cfg(cfg["data"])
    watch_mode, phone_mode = device_offset_modes(cfg["data"])
    spin_kw = wrist_spin_kwargs_from_cfg(cfg["data"])
    combos = _pose_combos(cfg)
    max_seqs = int(args.max_seqs or step3.get("pose_max_seqs", 12))
    seed = int(cfg["experiment"]["seed"])
    seq_ids = None
    if args.seq_ids:
        seq_ids = [int(x) for x in args.seq_ids.split(",") if x.strip() != ""]
        args.skip_amass = True

    print(
        f"pos_ckpt={pos_ckpt} epoch={pos_payload.get('epoch')} | "
        f"rot_ckpt={rot_ckpt} epoch={rot_payload.get('epoch')} | "
        f"mp={mp_ckpt} device={device} max_seqs={max_seqs} "
        f"seq_ids={seq_ids if seq_ids is not None else 'first-N'}"
    )

    out: Dict[str, Any] = {
        "protocol": (
            "Six pose conditions: pack {GT, Pred-slot} × calib "
            "{true R_SB, dual hat, none}. "
            "hat R_SB^1 = Week2 dual with GT-slot one-hot; "
            "hat R_SB^2 = Week2 dual with per-window predicted slot. "
            "Calib on anatomical watch/phone: R_MB=R_MS@R_SB^T, a_M unchanged. "
            "No sequence/segment slot vote. "
            "R_BS piecewise-constant at inject; all calibs use sliding-window "
            "overwrite (uncovered tail stays R_MS; Pred-pack tail uses last "
            "window predicted slots, not GT). "
            "Per-frame slot strata: predicted dst_watch/dst_phone vs GT "
            "w_idx/p_idx → both_ok / watch_ok_phone_bad / "
            "watch_bad_phone_ok / both_bad, with body MPJPE and SMPL "
            "L/R wrist (20/21) cm, frame-pooled. "
            + offset_protocol_text(cfg["data"])
        ),
        "pos_checkpoint": str(pos_ckpt),
        "rot_checkpoint": str(rot_ckpt),
        "mobileposer_checkpoint": str(mp_ckpt),
        "offset_mode": yaml_offset_mode,
        "offset_watch_mode": watch_mode,
        "offset_phone_mode": phone_mode,
        "offset_range_deg": offset_range,
        "offset_euler_lo_deg": lo_deg,
        "offset_euler_hi_deg": hi_deg,
        "window_len": window_len,
        "max_seqs": max_seqs,
        "imuposer_seq_ids": seq_ids,
        "combos": [c[0] for c in combos],
        "conditions": {
            key: {
                "label": POSE_CONDITION_LABELS[key],
                "stream": stream,
                "pack": pack_mode,
            }
            for key, stream, pack_mode in POSE_CONDITIONS
        },
        "note": (
            "gt_true / gt_hat1 / gt_none pack anatomical GT slots + Head. "
            "pred_true / pred_hat2 / pred_none scatter the same anatomical "
            "streams into per-window predicted MobilePoser slots. "
            "Official MobilePoser weights were trained with combo mask lw_rp_h; "
            "other combos are a domain shift. Default 12 sequences match Week2 pose. "
            "Old 4-column None/Pred-seq/GT-slot/Oracle tables must not be mixed "
            "with this 2x3 (pred_hat2 is the cascade; gt_none is old None; "
            "gt_hat1 is old GT-slot; gt_true is old Oracle with sliding calib)."
        ),
        "datasets": {},
    }

    if not args.skip_amass:
        seqs = collect_amass_pose(
            resolve_path(cfg["data"]["processed_amass_dir"]),
            cfg["data"]["amass_subsets"],
            max_seqs,
            window_len,
        )
        print(f"[amass] sequences={len(seqs)} combos={[c[0] for c in combos]}")
        out["datasets"]["amass"] = eval_source(
            seqs,
            pos_model=pos_model,
            rot_model=rot_model,
            pose_net=pose_net,
            evaluator=evaluator,
            window_len=window_len,
            stride=stride,
            acc_scale=acc_scale,
            offset_range=offset_range,
            seed=seed,
            seed_extra=0,
            combos=combos,
            pos_mean=pos_mean,
            pos_std=pos_std,
            rot_mean=rot_mean,
            rot_std=rot_std,
            device=device,
            desc="pose AMASS",
            lo_deg=lo_deg,
            hi_deg=hi_deg,
            offset_mode=watch_mode,
            offset_phone_mode=phone_mode,
            slot_strata=not args.no_slot_strata,
            **spin_kw,
        )
        _print_block("AMASS", out["datasets"]["amass"])

    if not args.skip_imuposer:
        imu_path = resolve_path(cfg["data"]["processed_imuposer_file"])
        imu_seq_ids = None
        if seq_ids is not None:
            imu_seq_ids, seqs = collect_imuposer_by_ids(imu_path, seq_ids, window_len)
        else:
            seqs = collect_imuposer_pose(imu_path, max_seqs, window_len)
        print(
            f"[imuposer] sequences={len(seqs)} "
            f"ids={imu_seq_ids if imu_seq_ids is not None else f'0..{len(seqs)-1}'} "
            f"combos={[c[0] for c in combos]}"
        )
        out["datasets"]["imuposer"] = eval_source(
            seqs,
            pos_model=pos_model,
            rot_model=rot_model,
            pose_net=pose_net,
            evaluator=evaluator,
            window_len=window_len,
            stride=stride,
            acc_scale=acc_scale,
            offset_range=offset_range,
            seed=seed,
            seed_extra=1009,
            combos=combos,
            pos_mean=pos_mean,
            pos_std=pos_std,
            rot_mean=rot_mean,
            rot_std=rot_std,
            device=device,
            desc="pose IMUPoser",
            lo_deg=lo_deg,
            hi_deg=hi_deg,
            offset_mode=watch_mode,
            offset_phone_mode=phone_mode,
            seq_ids=imu_seq_ids,
            slot_strata=not args.no_slot_strata,
            **spin_kw,
        )
        _print_block("IMUPoser", out["datasets"]["imuposer"])

    log_dir = resolve_path(args.log_dir or cfg["eval"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    out_name = "metrics_step3_subset.json" if seq_ids is not None else "metrics_step3.json"
    out_path = log_dir / out_name
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nsaved {out_path}")

    print("\n=== Step3 positional_cm (pack × calib) ===")
    header = (
        f"{'Split':<10} {'GT+true':>9} {'GT+hat1':>9} {'GT+none':>9} "
        f"{'Pred+true':>9} {'Pred+hat2':>9} {'Pred+none':>9}"
    )
    print(header)
    print("-" * len(header))
    for tag, lab in (("amass", "AMASS"), ("imuposer", "IMUPoser")):
        if tag not in out["datasets"]:
            continue
        r = out["datasets"][tag]["results"]

        def _pos(name: str) -> str:
            return f"{r[name]['positional_cm']['mean']:.2f}"

        print(
            f"{lab:<10} {_pos('gt_true'):>9} {_pos('gt_hat1'):>9} {_pos('gt_none'):>9} "
            f"{_pos('pred_true'):>9} {_pos('pred_hat2'):>9} {_pos('pred_none'):>9}"
        )


if __name__ == "__main__":
    main()
