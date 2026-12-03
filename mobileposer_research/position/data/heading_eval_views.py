"""Freeze independent uniform-yaw views of existing validation/test windows.

Only a window index and angle plans are cached. IMU features are rebuilt from
the original clips at evaluation time, just as training builds them on read.
No normalization statistics or labels are estimated from evaluation data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config
from mobileposer_research.position.data.live import build_live_index, load_live_clips, load_real_uwb_pack


def source_windows(spec: dict, source_cfg: dict, dataset_key: str) -> tuple[list[dict], torch.Tensor]:
    """Return only the frozen held-out windows, with local clip indices."""
    root = resolve_path(spec["raw_root"])
    if dataset_key == "p01_g3":
        pack = load_real_uwb_pack(source_cfg)
        original = pack["val_index"].long()
        selected = list(dict.fromkeys(int(i) for i in original[:, 0].tolist()))
        clips = [pack["clips"][i] for i in selected]
        mapping = {original_id: local_id for local_id, original_id in enumerate(selected)}
        index = torch.tensor([(mapping[int(i)], int(start)) for i, start in original.tolist()], dtype=torch.long)
    elif dataset_key == "p02_external":
        clips = load_live_clips(root)
        index, _, _ = build_live_index(
            clips, int(source_cfg["data"]["window_len"]), int(source_cfg["data"]["test_stride"])
        )
    else:
        raise ValueError(f"unsupported held-out dataset: {dataset_key}")
    if len(index) != int(spec["expected_windows"]):
        raise RuntimeError(f"{dataset_key}: expected {spec['expected_windows']} windows, got {len(index)}")
    if dataset_key == "p01_g3" and {int(c["group"]) for c in clips} != {3}:
        raise RuntimeError("p01 group-3 evaluation cache includes a non-validation clip")
    rebuilt, _, _ = build_live_index(
        clips, int(source_cfg["data"]["window_len"]), int(source_cfg["data"]["test_stride"])
    )
    if not torch.equal(index, rebuilt):
        raise RuntimeError(f"{dataset_key}: frozen window identities differ from rebuilt index")
    if any(Path(clip["path"]).is_relative_to(root) is False for clip in clips):
        raise RuntimeError(f"{dataset_key}: source clip outside registered raw root")
    return clips, index


def window_identity(clip_dirs: list[str], index: torch.Tensor, window_len: int) -> str:
    identities = [(clip_dirs[int(seq)], int(start), window_len) for seq, start in index.tolist()]
    return hashlib.sha256(json.dumps(identities, separators=(",", ":")).encode()).hexdigest()


def angle_plan(seeds: list[int], n_windows: int) -> torch.Tensor:
    """Independent [-pi,pi) angle per window and view; shared within a window."""
    rows = []
    for seed in seeds:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        rows.append((2.0 * torch.rand(n_windows, generator=generator, dtype=torch.float64) - 1.0) * math.pi)
    return torch.stack(rows)


def build(config_path: str, *, dry_run: bool = False) -> None:
    config = load_config(resolve_path(config_path))
    source_cfg = load_config(resolve_path(config["source_model_config"]))
    seeds = [int(x) for x in config["view_seeds"]]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("view_seeds must contain at least two distinct seeds")
    for spec in config["datasets"].values():
        if resolve_path(spec["cache_dir"]).exists() and not dry_run:
            raise FileExistsError(f"refusing to overwrite evaluation cache: {spec['cache_dir']}")
    outputs = []
    for key, spec in config["datasets"].items():
        clips, index = source_windows(spec, source_cfg, key)
        root = resolve_path(spec["raw_root"])
        clip_dirs = [Path(c["path"]).relative_to(root).as_posix() for c in clips]
        angles = angle_plan(seeds, len(index))
        digest = window_identity(clip_dirs, index, int(source_cfg["data"]["window_len"]))
        manifest = {
            "schema_version": 1, "dataset_id": spec["dataset_id"], "source_dataset": spec["source_dataset"],
            "split": "registry/splits/p01_g12_train_g3_val.json" if key == "p01_g3" else "external_p02_only",
            "raw_root": spec["raw_root"], "n_clips": len(clips), "n_windows": len(index),
            "window_len": int(source_cfg["data"]["window_len"]),
            "stride": int(source_cfg["data"]["test_stride"]), "fps": int(source_cfg["data"]["fps"]),
            "view_seeds": seeds, "angle_distribution_rad": "uniform[-pi,pi) per window per view",
            "transform": "shared world-Y yaw, a_M'=Q a_M, R_MS'=Q R_MS; UWB/labels unchanged",
            "window_identity_sha256": digest,
            "note": "virtual processed dataset: clip references, frozen window index and angles; features generated on read",
        }
        payload = {"manifest": manifest, "clip_dirs": clip_dirs, "index": index, "angles_rad": angles}
        outputs.append((spec, manifest, payload))
        print(f"{key}: {len(clips)} clips, {len(index)} windows, {len(seeds)} frozen yaw views; identity={digest[:12]}")
    if dry_run:
        return
    for spec, manifest, payload in outputs:
        out = resolve_path(spec["cache_dir"])
        out.mkdir(parents=True, exist_ok=False)
        torch.save(payload, out / "view_index.pt")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


def load_view(spec: dict, source_cfg: dict, dataset_key: str) -> tuple[list[dict], torch.Tensor, torch.Tensor, dict]:
    path = resolve_path(spec["cache_dir"]) / "view_index.pt"
    payload = torch.load(path, map_location="cpu", weights_only=False)
    clips, index = source_windows(spec, source_cfg, dataset_key)
    root = resolve_path(spec["raw_root"])
    clip_dirs = [Path(c["path"]).relative_to(root).as_posix() for c in clips]
    manifest = payload["manifest"]
    if payload["clip_dirs"] != clip_dirs or not torch.equal(payload["index"], index):
        raise RuntimeError(f"{dataset_key}: cached windows no longer match source")
    if manifest["window_identity_sha256"] != window_identity(clip_dirs, index, manifest["window_len"]):
        raise RuntimeError(f"{dataset_key}: window identity hash mismatch")
    angles = payload["angles_rad"]
    if angles.shape != (len(manifest["view_seeds"]), len(index)) or not torch.isfinite(angles).all():
        raise RuntimeError(f"{dataset_key}: invalid yaw angle plan")
    if bool(((angles < -math.pi) | (angles >= math.pi)).any()):
        raise RuntimeError(f"{dataset_key}: angles outside uniform[-pi,pi) support")
    return clips, index, angles, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/position/real_uwb_uniform_yaw_eval_views_v1.yaml")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    build(args.config, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
