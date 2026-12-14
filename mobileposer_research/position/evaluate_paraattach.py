"""Evaluate a validation-selected ParaAttach checkpoint on frozen eight-class windows."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from mobileposer_research.common.paths import resolve_path
from .data import load_config, make_rms_features
from .data.paraattach_dataset import ParaAttachDataset, load_index
from .metrics import eight_class_metrics
from .models import PosClassifier
from .placement import EIGHT_PROTOCOL, check_checkpoint, check_metadata
from .train_paraattach import WindowBank, predict


class RecordedWindows:
    """Original recorded windows for one subject with synthetic training normalization."""

    def __init__(self, root, cfg, stats, device, subject):
        partition = {"p01": "train", "p02": "train", "p03": "train", "p04": "val", "p05": "test"}[subject]
        area = "external_test" if partition == "test" else "development"
        manifest_path = root / "registry/splits" / f"{area}.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        check_metadata(manifest, EIGHT_PROTOCOL, context=subject)
        folder = root / area
        index = torch.load(folder / "window_sets" / area / "real_uwb_index.pt",
                           map_location="cpu", weights_only=True)
        names = index["clip_dirs"]
        data = cfg["data"]
        length = index["window_len"]
        if (names != manifest["clip_order"] or len(set(names)) != len(names)
                or length != data["window_len"] or index["stride"] != data["test_stride"]):
            raise ValueError("inconsistent real test index")
        clips = {}
        for i, name in enumerate(names):
            relative = Path(name.replace("\\", "/"))
            if relative.parts[:2] != ("clips", subject):
                continue
            if ".." in relative.parts or name not in manifest[f"{partition}_clips"]:
                raise ValueError(f"unexpected recorded clip {name}")
            path = folder / relative
            clip = torch.load(path / "labels.pt", weights_only=True, map_location="cpu")
            meta = json.loads((path / "meta.json").read_text(encoding="utf-8-sig"))
            w, p = int(clip["y_watch"]), int(clip["y_phone"])
            if (clip["devices"] != ["apple_watch", "iphone"] or clip["fps"] != data["fps"]
                    or meta["subject_id"] != subject or w not in range(2) or p not in range(4)
                    or manifest["joint_classes"][4*w+p] != meta["wear"]):
                raise ValueError(f"unexpected device or placement label {name}")
            acc, ori = clip["acceleration"], clip["orientation"]
            valid = clip["motion_valid"].all(1) & clip["uwb_valid"].any(1)
            d = clip["uwb_distance_m"]
            uwb = torch.where(clip["uwb_valid"][:, 1], d[:, 1], d[:, 0])
            x = make_rms_features(acc[:, 0], ori[:, 0], acc[:, 1], ori[:, 1], data["acc_scale"], uwb)
            x = (x - stats["mean"]) / stats["std"]
            clips[i] = x, w, p, valid, meta["action"]
        windows, labels, self.meta = [], [], []
        for split, i, start in index["windows"]:
            if i not in clips:
                continue
            x, w, p, valid, action = clips[i]
            sl = slice(start, start + length)
            if split != partition or start < 0 or sl.stop > len(x) or not valid[sl].all():
                raise ValueError("invalid frozen real window")
            windows.append(x[sl])
            labels.append((w, p))
            self.meta.append(dict(seq=(subject, i), action=action, start=start))
        if len({m["seq"] for m in self.meta}) != len(clips):
            raise ValueError("recorded clip missing from window index")
        self.x = torch.stack(windows).to(device)
        self.labels = torch.tensor(labels, device=device)
        if not torch.isfinite(self.x).all():
            raise ValueError("non-finite real features")

    def batches(self, batch):
        for x, y in zip(self.x.split(batch), self.labels.split(batch)):
            yield x, y[:, 0], y[:, 1]


def summarize(values, meta):
    pred = dict(zip(("yw", "yp", "pw", "pp"), values.T))
    result = eight_class_metrics(pred, meta, breakdown=False)
    joint = np.asarray(result["cm_joint8"])
    denom = joint.sum(1) + joint.sum(0)
    f1 = np.divide(2*joint.diagonal(), denom, out=np.zeros(8), where=denom != 0)
    result["macro_f1"] = f1.mean().item()
    result["macro_recall"] = float(np.mean(result["joint_recall"]))
    if "action" in meta[0]:
        actions = np.array([m["action"] for m in meta])
        correct = (values[:, :2] == values[:, 2:]).all(axis=1)
        result["actions"] = {name: dict(n=int((actions == name).sum()),
                                       joint_acc=float(correct[actions == name].mean()))
                             for name in sorted(set(actions))}
    return result


def evaluate(model, bank, batch, meta):
    basic, values = predict(model, bank, batch)
    result = summarize(values, meta)
    for key in ("watch_acc", "phone_acc", "joint_acc"):
        if abs(result[key] - basic[key]) > 1e-10:
            raise ValueError("metric count mismatch")
    result["loss"] = basic["loss"]
    return result, values


def test_breakdown(dataset, values):
    """Describe the unchanged test denominator, including acceleration alerts."""
    rows = dataset.rows.numpy()
    seq = rows[:, 0]
    correct = (values[:, :2] == values[:, 2:]).all(axis=1)
    records = dataset.index["records"]
    ids = np.unique(seq)
    sources = {records[i]["source"]: i for i in ids}

    def score(mask):
        n = int(mask.sum())
        return dict(n=n, joint_acc=float(correct[mask].mean()) if n else None)

    by_motion = {source: score(seq == i) for source, i in sources.items()}
    categories = {i: Path(source).stem.split("_")[0].rstrip("0123456789")
                  for source, i in sources.items()}
    by_action = {name: score(np.isin(seq, [i for i in ids if categories[i] == name]))
                 for name in sorted(set(categories.values()))}
    result = dict(by_motion=by_motion, by_action=by_action)
    log = dataset.root / "anomalies.jsonl"
    if log.exists():
        hit = np.zeros(len(seq), dtype=bool)
        with log.open() as f:
            for line in f:
                record = json.loads(line)
                if record["source"] not in sources:
                    continue
                i = sources[record["source"]]
                lo, hi = np.searchsorted(seq, [i, i + 1])
                _, variant, combo, start = rows[lo:hi].T
                for peak in record["acceleration_peaks"]:
                    j = dataset.index["placements"].index(peak["placement"])
                    paired = (combo // 4 == j) if j < 2 else (combo % 4 == j - 2)
                    t = peak["frame"]
                    hit[lo:hi] |= (variant == peak["variant"]) & paired & (start <= t) & (t < start + dataset.length)
        result["with_acceleration_alert"] = score(hit)
        result["without_acceleration_alert"] = score(~hit)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--real-root", help="optional pos_eight root for zero-shot evaluation")
    parser.add_argument("--out", help="new directory, defaults to evaluation under this run")
    args = parser.parse_args()
    start = monotonic()
    cfg = load_config(resolve_path(args.config))
    run = resolve_path(cfg["train"]["run_dir"])
    out = resolve_path(args.out) if args.out else run / "evaluation"
    if out.exists():
        raise FileExistsError(out)
    device = torch.device(args.device)
    batch = cfg["train"]["batch_size"]
    idx = load_index(cfg)
    path = resolve_path(cfg["train"]["ckpt_dir"]) / "best_joint_acc.pt"
    payload = torch.load(path, weights_only=True, map_location="cpu")
    check_checkpoint(payload, cfg)
    if payload["build_id"] != idx["build_id"] or payload["cfg"] != cfg:
        raise ValueError("checkpoint does not correspond to this experiment")
    with (resolve_path(cfg["train"]["log_dir"]) / "train_log.csv").open() as f:
        epochs = list(csv.DictReader(f))
    best = max(epochs, key=lambda row: float(row["joint_acc"]))
    if int(best["epoch"]) != payload["epoch"] or float(best["joint_acc"]) != payload["metrics"]["joint_acc"]:
        raise ValueError("checkpoint was not selected by validation joint accuracy")
    stats = torch.load(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt", weights_only=True, map_location="cpu")
    model = PosClassifier.from_config(cfg, evaluation=True)
    model.load_state_dict(payload["model"], strict=True)
    model.to(device).eval()
    results = dict(build_id=idx["build_id"], epoch=payload["epoch"], checkpoint_sha256=hashlib.sha256(
        path.read_bytes()).hexdigest(), normalization="ParaAttach train", device=str(device))
    preds = {}
    for split in ("val", "test"):
        ds = ParaAttachDataset(cfg, split, stats, idx)
        bank = WindowBank(ds, device)
        # A source motion can have multiple mounts and labels. Vote only within one fixed pair.
        meta = [dict(seq=(seq, v, combo)) for seq, v, combo, _ in ds.rows.tolist()]
        result, values = evaluate(model, bank, batch, meta)
        if split == "val" and abs(result["joint_acc"] - float(best["joint_acc"])) > 1e-4:
            raise ValueError("validation replay differs from checkpoint")
        result["source_motions"] = len(torch.unique(ds.rows[:, 0]))
        if not np.array_equal(ds.rows[:, 2].numpy(), 4*values[:, 0] + values[:, 1]):
            raise ValueError("evaluation window order mismatch")
        if split == "test":
            result.update(test_breakdown(ds, values))
        results[split] = result
        preds[split] = values
        del bank, ds, meta
    if args.real_root:
        subjects = ("p01", "p02", "p03", "p04", "p05")
        all_meta = []
        for subject in subjects:
            real = RecordedWindows(resolve_path(args.real_root), cfg, stats, device, subject)
            results[subject], preds[subject] = evaluate(model, real, batch, real.meta)
            all_meta.extend(real.meta)
        pooled = summarize(np.concatenate([preds[s] for s in subjects]), all_meta)
        pooled["subject_mean_joint_acc"] = float(np.mean([results[s]["joint_acc"] for s in subjects]))
        results["real_pooled"] = pooled
    results["elapsed_seconds"] = monotonic() - start
    results["prediction_columns"] = ["true_watch", "true_phone", "pred_watch", "pred_phone"]
    out.mkdir(parents=True, exist_ok=False)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    (out / "evaluate_source.py").write_bytes(Path(__file__).read_bytes())
    np.savez_compressed(out / "predictions.npz", **preds)
    for split in preds:
        print(split, {k: results[split][k] for k in (
            "n", "watch_acc", "phone_acc", "joint_acc", "macro_f1", "seq_joint_acc")})
    print("evaluation seconds", results["elapsed_seconds"])


if __name__ == "__main__":
    main()
