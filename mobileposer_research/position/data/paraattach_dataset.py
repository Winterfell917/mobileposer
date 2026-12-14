"""Read versioned ParaAttach caches as (normalized window, watch, phone)."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_metadata, config_protocol
from . import make_rms_features
from .paraattach import FPS, PLACEMENTS, JOINTS, SPLITS, mount_seed, variant_count

SCHEMA = "amass_paraattach_v1"
INDEX = "paraattach_index.pt"


def recipe_id(cfg):
    data = dict(cfg["data"])
    data.pop("out_dir")
    recipe = dict(data=data, seed=mount_seed(cfg), schema=SCHEMA)
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()


def validate_config(cfg):
    d = cfg["data"]
    if config_protocol(cfg) != EIGHT_PROTOCOL or d["source"] != "amass_paraattach":
        raise ValueError("expected amass_paraattach with explicit eight-placement metadata")
    if ("smpl_file" in d) == ("smpl_files" in d):
        raise ValueError("specify either smpl_file or smpl_files")
    if "smpl_files" in d:
        paths = d["smpl_files"]
        if (not isinstance(paths, dict) or set(paths) != {"male", "female"}
                or not all(isinstance(p, str) and p.strip() for p in paths.values())):
            raise ValueError("smpl_files requires male and female model paths")
    if (d["fps"], d["input_dim"], d["use_uwb"], d["acc_scale"]) != (FPS, 25, True, 30):
        raise ValueError("ParaAttach v1 requires 30 Hz, 25 features, UWB in meters and acc_scale=30")
    if "smooth_n" in d and (type(d["smooth_n"]) is not int or d["smooth_n"] <= 0):
        raise ValueError("smooth_n must be a positive integer")
    if "anomaly_thresholds" in d:
        thresholds = d["anomaly_thresholds"]
        if not isinstance(thresholds, dict) or set(thresholds) != {"rotation_jump_deg", "acceleration_m_s2"}:
            raise ValueError("anomaly_thresholds requires rotation_jump_deg and acceleration_m_s2")
        for key, value in thresholds.items():
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if thresholds["rotation_jump_deg"] > 180:
            raise ValueError("rotation_jump_deg cannot exceed 180 degrees")
    for key in ("window_len", "train_stride", "test_stride"):
        if type(d[key]) is not int or d[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    counts = d["variants"]
    if isinstance(counts, dict) and set(counts) != set(SPLITS):
        raise ValueError("variants must specify train, val and test")
    for split in SPLITS:
        k = variant_count(counts, split)
        if type(k) is not int or k <= 0:
            raise ValueError(f"variants for {split} must be a positive integer")
    if type(mount_seed(cfg)) is not int:
        raise ValueError("mount_seed must be an integer")
    if d.get("train_sampling", "random") not in ("random", "stratified"):
        raise ValueError("unknown train_sampling mode")
    if d.get("train_sampling") == "stratified":
        if variant_count(counts, "train") != 4:
            raise ValueError("stratified sampling requires four training variants")
        for name in PLACEMENTS[2:]:
            region = d["regions"][name]
            lo, hi = region["normal_twist_deg"]
            if region["normal_flip_prob"] != 0.5 or not lo < hi:
                raise ValueError(f"{name} needs flip probability 0.5 and a nonzero angle range")
    if any(d.get(k, "none") != "none" for k in ("heading_aug", "phone_orientation_aug")):
        raise ValueError("ParaAttach v1 uses the saved mounts without additional augmentation")


def pair_features(clip, variant, combo, frames, scale):
    """Use the same placement/variant for the IMU and the associated UWB distance."""
    watch, phone = divmod(combo, 4)
    acc, ori = clip["acceleration"], clip["orientation"]
    return make_rms_features(
        acc[variant, frames, watch], ori[variant, frames, watch],
        acc[variant, frames, phone + 2], ori[variant, frames, phone + 2], scale,
        uwb=clip["uwb_distance_m"][variant, frames, combo],
    )


def load_index(cfg):
    validate_config(cfg)
    path = resolve_path(cfg["data"]["out_dir"]) / INDEX
    index = torch.load(path, map_location="cpu", weights_only=True)
    check_artifact(index, cfg, "index")
    if index["variants"] != cfg["data"]["variants"]:
        raise ValueError("index variant counts differ from configuration")
    if index["placements"] != PLACEMENTS or tuple(index["joint_ids"]) != JOINTS:
        raise ValueError("unexpected sensor order")
    return index


def check_artifact(record, cfg, context):
    check_metadata(record, EIGHT_PROTOCOL, context=context)
    if record["schema"] != SCHEMA or record["recipe_id"] != recipe_id(cfg):
        raise ValueError(f"{context}: schema or data configuration differs from the build")


def read_clip(root: Path, record: dict, index: dict) -> dict:
    clip = torch.load(str(root / record["file"]), map_location="cpu", weights_only=True, mmap=True)
    check_metadata(clip, EIGHT_PROTOCOL, context=record["file"])
    if (clip["schema"] != SCHEMA or clip["recipe_id"] != index["recipe_id"]
            or clip["build_id"] != index["build_id"]
            or clip["source"] != record["source"] or clip["split"] != record["split"]
            or clip.get("smooth_n", 1) != index.get("smooth_n", 1)
            or clip["placements"] != PLACEMENTS or tuple(clip["joint_ids"]) != JOINTS
            or clip["fps"] != FPS):
        raise ValueError(f"cache/manifest mismatch: {record['file']}")
    n, k = record["frames"], variant_count(index["variants"], record["split"])
    if clip["variants"] != k or len(clip["attach_config"]) != k:
        raise ValueError(f"wrong variant count: {record['file']}")
    shapes = dict(pose22=(n, 22, 3, 3), joint22=(n, 22, 3), trans=(n, 3),
                  imu_position=(k, n, 6, 3), acceleration=(k, n, 6, 3),
                  orientation=(k, n, 6, 3, 3), uwb_distance_m=(k, n, 8))
    if any(clip[key].shape != shape for key, shape in shapes.items()):
        raise ValueError(f"invalid clip shapes: {record['file']}")
    return clip


class ParaAttachDataset(Dataset):
    def __init__(self, cfg, split, stats, index=None):
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split {split}")
        index = load_index(cfg) if index is None else index
        check_artifact(index, cfg, "index")
        check_artifact(stats, cfg, "normalization")
        if stats["build_id"] != index["build_id"]:
            raise ValueError("normalization and index came from different builds")
        self.mean, self.std = stats["mean"], stats["std"]
        if (self.mean.shape != (25,) or self.std.shape != (25,)
                or not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all()
                or not (self.std > 0).all()):
            raise ValueError("invalid normalization statistics")
        self.length, self.scale = cfg["data"]["window_len"], cfg["data"]["acc_scale"]
        self.rows = index[f"{split}_index"]
        self.root = resolve_path(cfg["data"]["out_dir"])
        self.index = index
        self.clips = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        seq, variant, combo, start = self.rows[i].tolist()
        if seq not in self.clips:
            record = self.index["records"][seq]
            # Map storage once per motion. Keep only the training tensors alive.
            clip = read_clip(self.root, record, self.index)
            self.clips[seq] = {k: clip[k] for k in ("acceleration", "orientation", "uwb_distance_m")}
        clip = self.clips[seq]
        frames = slice(start, start + self.length)
        x = pair_features(clip, variant, combo, frames, self.scale)
        watch, phone = divmod(combo, 4)
        return (x - self.mean) / self.std, torch.tensor(watch), torch.tensor(phone)


def make_paraattach_loaders(cfg, stats):
    index = load_index(cfg)
    train = cfg["train"]
    return tuple(DataLoader(ParaAttachDataset(cfg, split, stats, index),
                            batch_size=train["batch_size"], shuffle=split == "train",
                            num_workers=train["num_workers"])
                 for split in ("train", "val"))
