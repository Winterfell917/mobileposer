#!/usr/bin/env python3
"""
Build IMUPoser synthetic UWB sidecar aligned with imuposer_full.pt.

Each sequence: pose+tran FK (mean SMPL shape), IMU verts 1961/5424/876/4362,
distances [T, 4] = LW+LP, LW+RP, RW+LP, RW+RP (meters). Windows are still
cut at eval time; this file does not expand R_BS windows.

Usage (repo root):
  python experiments/week3_pos_rsb/pos_cls+uwb/dataset/build_imuposer.py \\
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

from dataset import load_config, resolve_path, set_seed  # noqa: E402
from dataset.uwb import (  # noqa: E402
    compute_sequence_uwb4,
    load_body_model,
    uwb_payload,
)


def _fk_device(arg: str | None, cfg: dict) -> str:
    if arg:
        return arg
    train_dev = str((cfg.get("train") or {}).get("device") or "cpu")
    if train_dev.startswith("cuda") and torch.cuda.is_available():
        return train_dev
    return "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="experiments/week3_pos_rsb/pos_cls+uwb/configs/split_uwb.yaml",
    )
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    set_seed(cfg["experiment"]["seed"])

    src = resolve_path(cfg["data"]["processed_imuposer_file"])
    out_dir = resolve_path(cfg["data"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    if not src.exists():
        raise FileNotFoundError(src)

    data = torch.load(src, map_location="cpu")
    n = len(data["acc"])
    poses = data["pose"]
    trans = data["tran"]
    shapes = data.get("shape")
    if len(poses) != n or len(trans) != n:
        raise RuntimeError(
            f"{src} acc/pose/tran length mismatch: "
            f"acc={n} pose={len(poses)} tran={len(trans)}"
        )

    device = _fk_device(args.device, cfg)
    print(f"IMUPoser UWB FK sequences={n} device={device}")
    body = load_body_model(device)
    dist_list = []
    for i in tqdm(range(n), desc="imuposer uwb"):
        shape = None if shapes is None else shapes[i]
        dist_list.append(compute_sequence_uwb4(body, poses[i], shape, trans[i]))

    out_path = out_dir / "imuposer_uwb.pt"
    torch.save(
        uwb_payload(
            dist_list,
            extra={
                "source": str(src),
                "aligned_with": "imuposer_full.pt sequence index (unfiltered)",
                "protocol": (
                    "SMPL IMU verts 1961/5424/876/4362, meters, mean shape if "
                    "shape missing; combo order LW+LP,LW+RP,RW+LP,RW+RP; "
                    "independent of R_BS"
                ),
            },
        ),
        out_path,
    )
    print(f"saved {out_path} n={n}")


if __name__ == "__main__":
    main()
