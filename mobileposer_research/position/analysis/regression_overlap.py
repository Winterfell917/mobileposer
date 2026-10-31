#!/usr/bin/env python3
"""Compare IMU-correct -> UWB-wrong windows across the three group-3 seeds."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from mobileposer_research.position.analysis.multiseed import COMBOS, SEEDS, config_path, predict
from mobileposer_research.position.data import load_config
from mobileposer_research.position.data.live import load_real_uwb_pack

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    out = ROOT / "outputs" / "logs" / "multiseed_real" / "regression_overlap"
    out.mkdir(parents=True, exist_ok=True)

    cfg = load_config(config_path(42, "imu"))
    pack = load_real_uwb_pack(cfg)
    index = pack["val_index"].numpy()
    keys = [(pack["metadata"]["clip_dirs"][int(clip)], int(start)) for clip, start in index]
    if len(set(keys)) != len(keys):
        raise RuntimeError("duplicate validation window keys")
    predictions = {}
    masks = {}
    for seed in SEEDS:
        for mode in ("imu", "uwb"):
            other = load_real_uwb_pack(load_config(config_path(seed, mode)))
            other_index = other["val_index"].numpy()
            other_keys = [(other["metadata"]["clip_dirs"][int(clip)], int(start))
                          for clip, start in other_index]
            if other_keys != keys:
                raise RuntimeError(f"validation index differs for seed {seed} {mode}")
            y, p = predict(seed, mode, device)
            predictions[(seed, mode)] = p
            if seed == SEEDS[0] and mode == "imu":
                truth = y
            elif not np.array_equal(truth, y):
                raise RuntimeError(f"targets differ for seed {seed} {mode}")
        a, b = predictions[(seed, "imu")], predictions[(seed, "uwb")]
        masks[seed] = {
            "joint": (a == truth) & (b != truth),
            "phone": ((a & 1) == (truth & 1)) & ((b & 1) != (truth & 1)),
            "watch": ((a >> 1) == (truth >> 1)) & ((b >> 1) != (truth >> 1)),
            "rwlp_to_rwrp": (truth == 2) & (a == 2) & (b == 3),
        }

    rows = []
    for i, (path, start) in enumerate(keys):
        clip = pack["clips"][int(index[i, 0])]
        row = {"clip": path, "start_frame": start, "end_frame_exclusive": start + 90,
               "action": clip["action"], "true_combo": COMBOS[int(truth[i])],
               "phone_facing": clip["phone_facing"]}
        for kind in ("joint", "phone", "watch", "rwlp_to_rwrp"):
            for seed in SEEDS:
                row[f"{kind}_seed{seed}"] = int(masks[seed][kind][i])
            row[f"{kind}_seed_count"] = sum(row[f"{kind}_seed{seed}"] for seed in SEEDS)
        for seed in SEEDS:
            row[f"imu_seed{seed}"] = COMBOS[int(predictions[(seed, "imu")][i])]
            row[f"uwb_seed{seed}"] = COMBOS[int(predictions[(seed, "uwb")][i])]
        rows.append(row)

    with (out / "all_windows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    repeated = [row for row in rows if row["joint_seed_count"] >= 2]
    with (out / "repeated_joint_windows.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(repeated)

    summary = {"protocol": "same group-3 window key = relative clip path + start frame; GPU inference",
               "n_validation_windows": len(keys), "kinds": {}}
    for kind in ("joint", "phone", "watch", "rwlp_to_rwrp"):
        nseed = np.asarray([row[f"{kind}_seed_count"] for row in rows])
        per_seed = {str(seed): int(masks[seed][kind].sum()) for seed in SEEDS}
        intersections = {
            f"{a}_{b}": int(np.logical_and(masks[a][kind], masks[b][kind]).sum())
            for a, b in ((42, 43), (42, 44), (43, 44))
        }
        clip_counts = defaultdict(lambda: {"n_repeated_windows": 0, "starts": [],
                                            "action": "", "combo": ""})
        for row in rows:
            if row[f"{kind}_seed_count"] >= 2:
                item = clip_counts[row["clip"]]
                item["n_repeated_windows"] += 1
                item["starts"].append(row["start_frame"])
                item["action"] = row["action"]
                item["combo"] = row["true_combo"]
        clips = [{"clip": path, **item} for path, item in clip_counts.items()]
        clips.sort(key=lambda item: (-item["n_repeated_windows"], item["clip"]))
        summary["kinds"][kind] = {
            "per_seed": per_seed, "pair_intersection": intersections,
            "exactly_one_seed": int((nseed == 1).sum()),
            "exactly_two_seeds": int((nseed == 2).sum()),
            "all_three_seeds": int((nseed == 3).sum()),
            "repeated_clip_count": len(clips), "repeated_clips": clips,
        }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary["kinds"], ensure_ascii=False, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
