"""Train the eight-class ParaAttach BiLSTM with indexed frames resident on the GPU."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
from time import monotonic

import torch
from torch.nn.functional import cross_entropy
import yaml

from mobileposer_research.common.paths import resolve_path
from .data import load_config, set_seed
from .data.paraattach_dataset import ParaAttachDataset, load_index, read_clip
from .models import PosClassifier
from .placement import config_protocol, placement_metadata
from .selection import check_selection_split


class WindowBank:
    """Store each device frame once per pairing, sharing it across overlapping windows."""

    def __init__(self, dataset, device):
        rows = dataset.rows
        records = dataset.index["records"]
        # The indexed records have fixed variant counts per split.
        sequences = torch.unique_consecutive(rows[:, 0]).tolist()
        sizes = [records[i]["frames"] * (int(dataset.index["variants"][records[i]["split"]])
                 if isinstance(dataset.index["variants"], dict) else dataset.index["variants"]) * 8
                 for i in sequences]
        frames = torch.empty(sum(sizes), 25)
        offsets = torch.zeros(len(records), dtype=torch.long)
        lengths = torch.zeros_like(offsets)
        cursor = 0
        for i, size in zip(sequences, sizes):
            clip = read_clip(dataset.root, records[i], dataset.index)
            n = records[i]["frames"]
            offsets[i], lengths[i] = cursor, n
            imu = torch.cat((clip["acceleration"] / dataset.scale,
                             clip["orientation"].flatten(-2)), dim=-1)
            pair = frames[cursor:cursor + size].view(clip["variants"], 2, 4, n, 25)
            pair[..., :12] = imu[:, :, :2].transpose(1, 2).unsqueeze(2)
            pair[..., 12:24] = imu[:, :, 2:].transpose(1, 2).unsqueeze(1)
            pair[..., 24] = clip["uwb_distance_m"].transpose(1, 2).reshape(-1, 2, 4, n)
            cursor += size
        frames.sub_(dataset.mean).div_(dataset.std)
        seq, variant, combo, start = rows.unbind(1)
        if (start < 1).any() or (start + dataset.length >= lengths[seq]).any():
            raise ValueError("invalid window boundary")
        first = offsets[seq] + (variant * 8 + combo) * lengths[seq] + start
        self.frames = frames.to(device)
        self.first = first.to(device)
        self.labels = combo.to(device)
        self.time = torch.arange(dataset.length, device=device)
        self.device = device
        # Check feature order, labels and normalization against the reference reader.
        sample = torch.linspace(0, len(rows) - 1, min(64, len(rows))).long()
        x, w, p = self.batch(sample.to(device))
        ref = [dataset[i] for i in sample.tolist()]
        for actual, expected in zip((x, w, p), zip(*ref)):
            torch.testing.assert_close(actual.cpu(), torch.stack(expected), atol=1e-6, rtol=1e-6)
        dataset.clips.clear()

    def batch(self, ids):
        positions = self.first[ids, None] + self.time
        x = self.frames.index_select(0, positions.flatten()).view(len(ids), len(self.time), 25)
        y = self.labels[ids]
        return x, y // 4, y % 4

    def batches(self, batch_size, shuffle=False):
        n = len(self.labels)
        order = torch.randperm(n, device=self.device) if shuffle else torch.arange(n, device=self.device)
        for ids in order.split(batch_size):
            yield self.batch(ids)


@torch.no_grad()
def predict(model, bank, batch):
    model.eval()
    outputs = []
    for x, w, p in bank.batches(batch):
        lw, lp = model(x)
        losses = cross_entropy(lw, w, reduction="none") + cross_entropy(lp, p, reduction="none")
        outputs.append(torch.stack((w, p, lw.argmax(1), lp.argmax(1), losses), 1))
    predictions = torch.cat(outputs)
    if not torch.isfinite(predictions).all():
        raise ValueError("nonfinite predictions")
    yw, yp, pw, pp, losses = predictions.T
    correct = (yw == pw) & (yp == pp)
    metrics = dict(loss=losses.double().mean().item(), watch_acc=(yw == pw).double().mean().item(),
                   phone_acc=(yp == pp).double().mean().item(), joint_acc=correct.double().mean().item())
    return metrics, predictions[:, :4].long().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    started = monotonic()
    cfg = load_config(resolve_path(args.config))
    t = cfg["train"]
    device = torch.device(t["device"])
    set_seed(cfg["experiment"]["seed"])
    idx = load_index(cfg)
    root = resolve_path(cfg["data"]["out_dir"])
    stats = torch.load(root / "norm_stats.pt", map_location="cpu", weights_only=True)
    check_selection_split(cfg, len(idx["train_index"]), len(idx["val_index"]))
    metadata = placement_metadata(config_protocol(cfg))
    gpu = torch.cuda.get_device_name(device)
    print("loading", idx["build_id"], gpu, "windows", len(idx["train_index"]), len(idx["val_index"]))
    out = resolve_path(t["run_dir"])
    out.mkdir(parents=True, exist_ok=False)
    ckpt, logs = resolve_path(t["ckpt_dir"]), resolve_path(t["log_dir"])
    ckpt.mkdir()
    logs.mkdir()
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    (out / "train_source.py").write_bytes(Path(__file__).read_bytes())
    manifest = dict(**metadata, experiment=cfg["experiment"], build_id=idx["build_id"],
                    recipe_id=idx["recipe_id"], normalization=str(root / "norm_stats.pt"),
                    git_commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip(),
                    gpu=gpu, torch=str(torch.__version__), training_precision="AMP float16", validation_precision="float32")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    train, val = [WindowBank(ParaAttachDataset(cfg, s, stats, idx), device) for s in ("train", "val")]
    model = PosClassifier.from_config(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"], fused=True)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=t["lr_patience"], factor=t["lr_factor"], threshold=0, min_lr=1e-5)
    scaler = torch.cuda.amp.GradScaler(init_scale=1024)
    best, best_epoch = -1., 0
    batch = t["batch_size"]
    print(f"verified input against reference reader; setup {monotonic()-started:.1f}s; "
          f"model parameters {sum(p.numel() for p in model.parameters())}")
    with (logs / "train_log.csv").open("x", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch","train_loss","val_loss","watch_acc","phone_acc","joint_acc","lr","seconds"])
        for epoch in range(1, t["epochs"] + 1):
            model.train()
            loss_sum = torch.zeros((), device=device)
            n = 0
            lr = opt.param_groups[0]["lr"]
            begin = monotonic()
            for step, (x, w, p) in enumerate(train.batches(batch, shuffle=True), 1):
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast():
                    lw, lp = model(x)
                    loss = cross_entropy(lw, w) + cross_entropy(lp, p)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), t["clip_grad_norm"])
                scaler.step(opt)
                scaler.update()
                loss_sum += loss.detach() * len(x)
                n += len(x)
                if step % t["log_every"] == 0 or (epoch == 1 and step in (50, 200)):
                    current = loss_sum.item() / n
                    if not math.isfinite(current):
                        raise FloatingPointError("non-finite training loss")
                    print(f"epoch={epoch} step={step} n={n} loss={current:.5f} "
                          f"windows/s={n/(monotonic()-begin):.0f} scale={scaler.get_scale()}")
            train_loss = loss_sum.item() / n
            if n != len(train.labels) or not math.isfinite(train_loss):
                raise ValueError("invalid training epoch")
            metrics, _ = predict(model, val, batch)
            score = metrics["joint_acc"]
            scheduler.step(score)
            elapsed = monotonic() - begin
            log.writerow([epoch, train_loss, metrics["loss"], metrics["watch_acc"], metrics["phone_acc"],
                          score, lr, elapsed])
            f.flush()
            payload = dict(**metadata, build_id=idx["build_id"], epoch=epoch, cfg=cfg,
                           model=model.state_dict(), metrics=metrics)
            path = ckpt / f"epoch_{epoch:02d}.pt"
            torch.save(payload, path)
            if score > best:
                best, best_epoch = score, epoch
            print(f"epoch={epoch} training_loss={train_loss:.5f} val={metrics} lr={lr:.6g} "
                  f"best_epoch={best_epoch} seconds={elapsed:.1f} total={monotonic()-started:.1f}")
            if epoch - best_epoch >= t["early_stop_patience"]:
                print("validation patience reached")
                break
    for name, number in (("best_joint_acc", best_epoch), ("last", epoch)):
        (ckpt / (name + ".pt")).hardlink_to(ckpt / f"epoch_{number:02d}.pt")
    result = dict(best_epoch=best_epoch, best_joint_acc=best, epochs=epoch,
                  elapsed_seconds=monotonic()-started, peak_gpu_bytes=torch.cuda.max_memory_allocated())
    (out / "training.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
