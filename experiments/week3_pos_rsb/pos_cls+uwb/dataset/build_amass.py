#!/usr/bin/env python3
"""
Build AMASS index, synthetic UWB distances, and 25-d norm stats.

UWB: SMPL IMU vertices (1961/5424/876/4362), combo columns
LW+LP, LW+RP, RW+LP, RW+RP. Independent of R_BS.

Usage (repo root):
  python experiments/week3_pos_rsb/pos_cls+uwb/dataset/build_amass.py \\
      --config experiments/week3_pos_rsb/pos_cls+uwb/configs/split_uwb.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from tqdm import tqdm

_EXP_DIR = Path(__file__).resolve().parents[1]
if str(_EXP_DIR) not in sys.path:
    sys.path.insert(0, str(_EXP_DIR))

from dataset import (  # noqa: E402
    device_offset_modes,
    feat_dim_for_mode,
    load_config,
    offset_euler_bounds,
    offset_mode_from_cfg,
    offset_protocol_text,
    resolve_path,
    set_seed,
    wrist_spin_kwargs_from_cfg,
)
from dataset.pos_dataset import (  # noqa: E402
    attach_uwb,
    build_amass_index,
    compute_norm_stats,
    load_amass_sequences,
    split_val_ids,
)
from dataset.uwb import (  # noqa: E402
    compute_sequence_uwb4,
    load_body_model,
    use_uwb_from_cfg,
    uwb_payload,
)


def _fk_device(arg: str | None, cfg: dict) -> str:
    if arg:
        return arg
    train_dev = str((cfg.get("train") or {}).get("device") or "cpu")
    if train_dev.startswith("cuda") and torch.cuda.is_available():
        return train_dev
    return "cuda" if torch.cuda.is_available() else "cpu"


def compute_amass_uwb(processed_dir: Path, subsets: list, device: str) -> list:
    """Same filter as load_amass_sequences, then per-sequence [T,4] distances."""
    body = load_body_model(device)
    dist_list = []
    n_ok = 0
    for name in subsets:
        path = processed_dir / f"{name}.pt"
        if not path.exists():
            print(f"[warn] missing subset: {path}")
            continue
        print(f"UWB FK {name} on {device} ...")
        data = torch.load(path, map_location="cpu")
        shapes = data.get("shape")
        poses = data["pose"]
        trans = data["tran"]
        for i, (acc, ori) in enumerate(tqdm(list(zip(data["acc"], data["ori"])), desc=name)):
            if acc.shape[1] < 4 or ori.shape[1] < 4:
                continue
            shape = None if shapes is None else shapes[i]
            dist_list.append(
                compute_sequence_uwb4(body, poses[i], shape, trans[i])
            )
            n_ok += 1
    print(f"UWB sequences={n_ok}")
    return dist_list


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/week3_pos_rsb/pos_cls+uwb/configs/split_uwb.yaml",
    )
    parser.add_argument(
        "--feat-mode",
        choices=["full", "acc", "ori"],
        default="full",
        help="full=24d a_M+R_MS (+1 uwb); acc=6d(+1); ori=18d(+1)",
    )
    parser.add_argument(
        "--stats-out",
        type=str,
        default=None,
        help="write only norm_stats.pt here (keep live amass_index.pt)",
    )
    parser.add_argument(
        "--skip-index",
        action="store_true",
        help="do not rewrite amass_index.pt",
    )
    parser.add_argument(
        "--skip-uwb",
        action="store_true",
        help="reuse existing amass_uwb.pt (still rebuild stats)",
    )
    parser.add_argument(
        "--yaw-align",
        action="store_true",
        help="suggestion 1: sequence-level yaw-only before inject (stats only)",
    )
    parser.add_argument("--device", type=str, default=None, help="FK device")
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    set_seed(cfg["experiment"]["seed"])
    use_uwb = use_uwb_from_cfg(cfg["data"])

    processed_dir = resolve_path(cfg["data"]["processed_amass_dir"])
    out_dir = resolve_path(cfg["data"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    subsets = cfg["data"].get("amass_subsets") or []

    print("loading AMASS sequences (acc/ori)...")
    sequences, _ = load_amass_sequences(processed_dir, subsets)
    uwb_pt = out_dir / "amass_uwb.pt"
    if use_uwb:
        if args.skip_uwb and uwb_pt.exists():
            payload = torch.load(uwb_pt, map_location="cpu")
            uwb_list = payload["dist"] if isinstance(payload, dict) else payload
            print(f"reusing {uwb_pt} n={len(uwb_list)}")
        else:
            uwb_list = compute_amass_uwb(
                processed_dir, subsets, _fk_device(args.device, cfg)
            )
            torch.save(
                uwb_payload(
                    uwb_list,
                    extra={
                        "protocol": (
                            "SMPL IMU verts 1961/5424/876/4362, meters, "
                            "combo order LW+LP,LW+RP,RW+LP,RW+RP; independent of R_BS"
                        ),
                        "subsets": subsets,
                    },
                ),
                uwb_pt,
            )
            print(f"saved {uwb_pt}")
        sequences = attach_uwb(sequences, uwb_list)

    val_ids = split_val_ids(
        len(sequences), cfg["data"]["val_ratio"], cfg["experiment"]["seed"]
    )
    train_index, val_index = build_amass_index(
        sequences,
        cfg["data"]["window_len"],
        cfg["data"]["train_stride"],
        val_ids,
    )
    print(
        f"sequences={len(sequences)} val_seqs={len(val_ids)} "
        f"train_windows={train_index.shape[0]} val_windows={val_index.shape[0]}"
    )
    print(
        f"computing norm stats on train windows (online inject, "
        f"feat_mode={args.feat_mode} use_uwb={use_uwb} yaw_align={args.yaw_align})..."
    )
    lo_deg, hi_deg = offset_euler_bounds(cfg["data"])
    offset_mode = offset_mode_from_cfg(cfg["data"])
    watch_mode, phone_mode = device_offset_modes(cfg["data"])
    proto = offset_protocol_text(cfg["data"])
    stats = compute_norm_stats(
        sequences,
        train_index,
        window_len=cfg["data"]["window_len"],
        acc_scale=cfg["data"]["acc_scale"],
        offset_range_deg=cfg["data"]["offset_range_deg"],
        seed=cfg["experiment"]["seed"],
        lo_deg=lo_deg,
        hi_deg=hi_deg,
        feat_mode=args.feat_mode,
        yaw_align=args.yaw_align,
        offset_mode=watch_mode,
        offset_phone_mode=phone_mode,
        use_uwb=use_uwb,
        **wrist_spin_kwargs_from_cfg(cfg["data"]),
    )
    if not args.skip_index:
        torch.save(
            {
                "n_sequences": len(sequences),
                "subsets": subsets,
                "train_index": train_index,
                "val_index": val_index,
                "val_ids": sorted(val_ids),
                "offset_mode": offset_mode,
                "offset_euler_lo_deg": lo_deg,
                "offset_euler_hi_deg": hi_deg,
                "use_uwb": use_uwb,
                "protocol": (
                    "R_MS=R_MB@R_BS, a_M unchanged, R_BS unknown, "
                    "window-constant (independent across windows), "
                    + proto
                    + (
                        "; + per-frame UWB meters from SMPL IMU verts, independent of R_BS"
                        if use_uwb
                        else ""
                    )
                ),
            },
            out_dir / "amass_index.pt",
        )
        print(f"saved {out_dir / 'amass_index.pt'}")
    stats_path = (
        resolve_path(args.stats_out) if args.stats_out else (out_dir / "norm_stats.pt")
    )
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    dim = feat_dim_for_mode(args.feat_mode, use_uwb=use_uwb)
    torch.save(
        {
            **stats,
            "protocol": (
                f"feat_mode={args.feat_mode} dim={dim} use_uwb={use_uwb}, "
                f"unknown window-level R_BS, {proto}, yaw_align={args.yaw_align}"
            ),
            "input_dim": dim,
            "feat_mode": args.feat_mode,
            "use_uwb": use_uwb,
            "yaw_align": bool(args.yaw_align),
            "offset_mode": offset_mode,
            "offset_euler_lo_deg": lo_deg,
            "offset_euler_hi_deg": hi_deg,
        },
        stats_path,
    )
    print(f"saved {stats_path} dim={dim}")


if __name__ == "__main__":
    main()
