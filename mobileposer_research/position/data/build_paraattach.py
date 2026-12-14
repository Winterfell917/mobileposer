"""Build a separate eight-placement cache from AMASS SMPL+H motions."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import uuid
from zipfile import BadZipFile

import torch

from mobileposer.articulate.model import ParametricModel
from mobileposer_research.common.paths import resolve_path
from . import load_config
from .paraattach import (JOINTS, META, PLACEMENTS, SPLITS, ParaAttach, acceleration_peaks,
                         configured_smooth_n, extract_motion, region_generator, sample_for_split, simulate)
from .paraattach_dataset import INDEX, SCHEMA, pair_features, recipe_id, validate_config

DEFAULT_CONFIG = "configs/position/amass_paraattach_eight_v7.yaml"
ANOMALY_LOG = "anomalies.jsonl"


def anomaly_counts(acceleration_m_s2=None):
    counts = {split: dict(flagged_motions=0, rotation_motions=0, rotation_jumps=0,
                          acceleration_motions=0, acceleration_peaks=0) for split in SPLITS}
    if isinstance(acceleration_m_s2, dict):
        for row in counts.values():
            row["peaks_by_placement"] = dict.fromkeys(PLACEMENTS, 0)
    return counts


def count_anomalies(counts, split, jumps, peaks):
    row = counts[split]
    row["flagged_motions"] += bool(jumps or peaks)
    row["rotation_motions"] += bool(jumps)
    row["rotation_jumps"] += len(jumps)
    row["acceleration_motions"] += bool(peaks)
    row["acceleration_peaks"] += len(peaks)
    if "peaks_by_placement" in row:
        for peak in peaks:
            row["peaks_by_placement"][peak["placement"]] += 1


def load_smpl_models(data):
    """Load each template once, preserving the single-model V1–V4 interface."""
    if "smpl_files" not in data:
        path = resolve_path(data["smpl_file"])
        return ParametricModel(str(path)), hashlib.sha256(path.read_bytes()).hexdigest()

    paths = {key: resolve_path(value) for key, value in data["smpl_files"].items()}
    hashes = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in paths.items()}
    if hashes["male"] == hashes["female"]:
        raise ValueError("smpl_files must reference distinct male and female templates")
    models = {key: ParametricModel(str(path)) for key, path in paths.items()}
    for key, model in models.items():
        if model._shapedirs.shape != (6890, 3, 10) or len(model.parent) != 24:
            raise ValueError(f"{key}: expected 24-joint SMPL with 10 shape parameters")
    return models, hashes


def split_for(source, data):
    subset, subject, _ = source.split("/")
    if subset in data["test_subsets"]:
        return "test"
    if f"{subset}/{subject}" in data["val_subjects"]:
        return "val"
    return "train"


def inventory(data):
    root = resolve_path(data["raw_dir"])
    sources = []
    for subset in data["amass_subsets"]:
        files = sorted((root / subset).glob("*/*_poses.npz"))
        if not files:
            raise FileNotFoundError(f"no SMPL+H motions under {root / subset}")
        sources.extend(p.relative_to(root).as_posix() for p in files)
    if len(set(sources)) != len(sources):
        raise ValueError("duplicate AMASS sources")
    groups = {s.rsplit("/", 1)[0] for s in sources}
    missing = set(data["val_subjects"]) - groups
    if missing or not set(data["test_subsets"]) <= set(data["amass_subsets"]):
        raise ValueError(f"invalid holdout groups: {missing} or unknown test subset")
    return sources


def window_rows(seq, n, variants, length, stride):
    # Only interior frames have two neighbours for the central difference.
    starts = torch.arange(1, max(1, n - length), stride)
    if not len(starts):
        return torch.empty((0, 4), dtype=torch.long)
    return torch.cartesian_prod(torch.tensor([seq]), torch.arange(variants), torch.arange(8), starts)


class TrainingMoments:
    """Count each frame once per overlapping training window, without copying windows."""
    def __init__(self):
        self.sum = torch.zeros(25, dtype=torch.float64)
        self.squares = torch.zeros_like(self.sum)
        self.count = 0

    def add(self, clip, data):
        n = len(clip["trans"])
        length = data["window_len"]
        starts = torch.arange(1, n - length, data["train_stride"])
        delta = torch.zeros(n, dtype=torch.float64)
        delta[starts] += 1
        delta[starts + length] -= 1
        weights = delta.cumsum(0)
        for v in range(clip["variants"]):
            for combo in range(8):
                x = pair_features(clip, v, combo, slice(None), data["acc_scale"]).double()
                self.sum += weights @ x
                self.squares += weights @ x.square()
                self.count += len(starts) * length

    def finish(self):
        if not self.count:
            raise ValueError("no complete training windows")
        mean = self.sum / self.count
        std = (self.squares / self.count - mean.square()).clamp_min(1e-8).sqrt()
        return dict(mean=mean.float(), std=std.float(), training_frame_occurrences=self.count)


@torch.no_grad()
def build(cfg):
    validate_config(cfg)
    data = cfg["data"]
    root, out = resolve_path(data["raw_dir"]), resolve_path(data["out_dir"])
    sources = inventory(data)
    body, model_hashes = load_smpl_models(data)
    generator = region_generator(data["regions"])
    simulator = ParaAttach()
    smooth_n = configured_smooth_n(data)
    thresholds = data.get("anomaly_thresholds", {})
    shared = dict(**META, schema=SCHEMA, recipe_id=recipe_id(cfg), build_id=uuid.uuid4().hex,
                  placements=PLACEMENTS, joint_ids=list(JOINTS), variants=data["variants"], smooth_n=smooth_n)
    out.mkdir(parents=True, exist_ok=False)
    (out / "motions").mkdir()
    if thresholds:
        anomalies = anomaly_counts(thresholds["acceleration_m_s2"])
        (out / ANOMALY_LOG).touch(exist_ok=False)
    moments = TrainingMoments()
    records, skipped, recovered = [], [], []
    indices = {key: [] for key in SPLITS}
    counts = Counter()
    print(f"Processing {len(sources)} motions -> {out}", flush=True)
    for i, source in enumerate(sources):
        split = split_for(source, data)
        path = root / source
        try:
            motion = extract_motion(path, body, rotation_jump_deg=thresholds.get("rotation_jump_deg"))
        except (BadZipFile, EOFError, OSError, ValueError, KeyError) as exc:
            backup = root / "_recovered" / source
            if not backup.exists():
                skipped.append({"source": source, "error": str(exc)})
                continue
            motion = extract_motion(backup, body, rotation_jump_deg=thresholds.get("rotation_jump_deg"))
            recovered.append(source)
        n = len(motion["trans"])
        if n < 3:
            skipped.append({"source": source, "error": "fewer than 3 resampled frames"})
            continue
        mounts = sample_for_split(generator, cfg, source, split)
        signals = simulate(motion, mounts, simulator, smooth_n=smooth_n)
        if thresholds:
            jumps = motion.pop("rotation_jumps")
            peaks = acceleration_peaks(signals["acceleration"], thresholds["acceleration_m_s2"])
            if jumps or peaks:
                count_anomalies(anomalies, split, jumps, peaks)
                report = dict(source=source, split=split, source_fps=motion["source_fps"], fps=motion["fps"],
                              rotation_jumps=jumps, acceleration_peaks=peaks)
                with (out / ANOMALY_LOG).open("a", encoding="utf-8") as log:
                    log.write(json.dumps(report, allow_nan=False) + "\n")
        clip = dict(shared, variants=len(mounts), source=source, split=split, **motion, **signals)
        dest = f"motions/{i:05d}.pt"
        torch.save(clip, out / dest)
        stride = data["train_stride" if split == "train" else "test_stride"]
        rows = window_rows(len(records), n, len(mounts), data["window_len"], stride)
        if len(rows):
            indices[split].append(rows)
            if split == "train":
                moments.add(clip, data)
        records.append(dict(source=source, file=dest, split=split, frames=n,
                            source_fps=motion["source_fps"], gender=motion["gender"], windows=len(rows)))
        counts[source.split("/")[0]] += 1
        if (i + 1) % 500 == 0:
            print(f"{i + 1}/{len(sources)} processed", flush=True)

    stats = moments.finish()
    tensors = {f"{split}_index": torch.cat(parts) if parts else torch.empty((0, 4), dtype=torch.long)
               for split, parts in indices.items()}
    if stats["training_frame_occurrences"] != len(tensors["train_index"]) * data["window_len"]:
        raise RuntimeError("training frame count differs from index")
    summary = dict(**shared, input_count=len(sources), processed=len(records), by_subset=dict(counts),
                   short_without_windows=sum(not r["windows"] for r in records),
                   windows={s: len(tensors[f"{s}_index"]) for s in SPLITS},
                   motions={s: sum(r["split"] == s for r in records) for s in SPLITS},
                   skipped=skipped, recovered=recovered, smpl_sha256=model_hashes)
    if "smpl_files" in data:
        summary["by_template"] = dict(Counter(r["gender"] for r in records))
    if thresholds:
        summary["anomalies"] = dict(file=ANOMALY_LOG, thresholds=thresholds, by_split=anomalies)
    torch.save(dict(**shared, **stats), out / "norm_stats.pt")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (out / "manifest.json").write_text(json.dumps(dict(config=cfg, records=records), ensure_ascii=False, indent=2))
    torch.save(dict(**shared, records=records, **tensors), out / INDEX)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    args = parser.parse_args()
    torch.set_num_threads(1)
    build(load_config(resolve_path(args.config)))


if __name__ == "__main__":
    main()
