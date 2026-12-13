#!/usr/bin/env python3
"""Train position classification from a_M + R_MS + UWB meters.

``data.source`` selects synthetic AMASS windows or recorded real-UWB windows.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import torch
import torch.nn as nn
from tqdm import tqdm

from mobileposer_research.position.data import load_config, load_norm_stats, resolve_path, set_seed
from mobileposer_research.position.data.live import load_real_uwb_pack, make_real_uwb_loaders
from mobileposer_research.position.data.pos_dataset import load_amass_rms_pack, make_amass_rms_loaders
from mobileposer_research.position.data.uwb import use_uwb_from_cfg
from mobileposer_research.position.models import PosClassifier
from mobileposer_research.position.placement import config_protocol, placement_metadata, check_checkpoint, check_metadata
from mobileposer_research.position.selection import selection_policy, check_selection_split


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    n = 0
    correct_w = correct_p = correct_j = 0
    total_loss = 0.0
    ce = nn.CrossEntropyLoss()
    for x, yw, yp in loader:
        x = x.to(device)
        yw = yw.to(device)
        yp = yp.to(device)
        lw, lp = model(x)
        loss = ce(lw, yw) + ce(lp, yp)
        total_loss += loss.item() * x.size(0)
        pw = lw.argmax(dim=-1)
        pp = lp.argmax(dim=-1)
        correct_w += (pw == yw).sum().item()
        correct_p += (pp == yp).sum().item()
        correct_j += ((pw == yw) & (pp == yp)).sum().item()
        n += x.size(0)
    return {
        "loss": total_loss / max(n, 1),
        "watch_acc": correct_w / max(n, 1),
        "phone_acc": correct_p / max(n, 1),
        "joint_acc": correct_j / max(n, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default="configs/position/split_uwb.yaml",
    )
    parser.add_argument(
        "--yaw-align",
        action="store_true",
        help="suggestion 1: sequence-level yaw-only left-multiply before inject",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="explicitly resume from ckpt_dir/last.pt",
    )
    args = parser.parse_args()
    cfg = load_config(resolve_path(args.config))
    selection = selection_policy(cfg)
    if selection == "fixed_epochs" and args.resume:
        raise ValueError("fixed_epochs refits must start from scratch; no model-only resume")
    protocol = config_protocol(cfg)
    set_seed(cfg["experiment"]["seed"])

    data_source = str(cfg["data"].get("source", "amass")).strip().lower()
    if data_source not in {"amass", "real_uwb", "amass_paraattach"}:
        raise ValueError(f"unsupported data.source={data_source!r}")
    if data_source != "amass" and args.yaw_align:
        raise ValueError("--yaw-align is only supported for legacy AMASS")

    data_dir = resolve_path(cfg["data"]["out_dir"])
    stats_pt = data_dir / "norm_stats.pt"
    idx_name, builder = {
        "amass": ("amass_index.pt", "build_amass"),
        "real_uwb": ("real_uwb_index.pt", "build_real_uwb"),
        "amass_paraattach": ("paraattach_index.pt", "build_paraattach"),
    }[data_source]
    idx_pt = data_dir / idx_name
    for p in (idx_pt, stats_pt):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run python -m mobileposer_research.position.data.{builder} first."
            )

    stats = load_norm_stats(stats_pt)
    check_metadata(stats, protocol, context="normalization")
    if data_source == "real_uwb":
        pack = load_real_uwb_pack(cfg)
    elif data_source == "amass_paraattach":
        from mobileposer_research.position.data.paraattach_dataset import make_paraattach_loaders
        train_loader, val_loader = make_paraattach_loaders(cfg, stats)

    ckpt_dir = resolve_path(cfg["train"]["ckpt_dir"])
    log_dir = resolve_path(cfg["train"]["log_dir"])
    run_dir = resolve_path(cfg["train"].get("run_dir", cfg["train"]["log_dir"]))
    legacy_auto_resume = os.environ.get("MOBILEPOSER_LEGACY_AUTO_RESUME") == "1"
    resume = ckpt_dir / "last.pt"
    if resume.exists() and not (args.resume or legacy_auto_resume):
        raise FileExistsError(
            f"{resume} already exists. Use --resume to continue it, or select a new "
            "ckpt_dir/log_dir for a fresh run."
        )
    if not resume.exists() and not legacy_auto_resume:
        occupied = [p for p in (ckpt_dir, log_dir) if p.exists() and any(p.iterdir())]
        if occupied:
            raise FileExistsError(
                "refusing to mix a fresh run with existing output: "
                + ", ".join(map(str, occupied))
            )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    config_snapshot = run_dir / "config.yaml"
    if not config_snapshot.exists():
        import yaml

        config_snapshot.write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=resolve_path("."), text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        manifest_path.write_text(
            json.dumps(
                {
                    **placement_metadata(protocol),
                    "schema_version": 1,
                    "experiment": cfg.get("experiment", {}),
                    "data_source": cfg["data"].get("source"),
                    "subject_id": cfg["data"].get("subject_id"),
                    "split_manifest": cfg["data"].get("split_manifest"),
                    "data_dir": str(data_dir),
                    "normalization": str(stats_pt),
                    "heading_aug": cfg["data"].get("heading_aug", "none"),
                    "phone_orientation_aug": cfg["data"].get("phone_orientation_aug", "none"),
                    "checkpoint_dir": str(ckpt_dir),
                    "log_dir": str(log_dir),
                    "git_commit": commit,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    device_name = args.device or (
        cfg["train"]["device"] if torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device_name)
    if data_source == "real_uwb" and str(stats.get("heading_aug", "none")) != str(
        cfg["data"].get("heading_aug", "none")
    ):
        raise ValueError("normalization heading_aug does not match config")
    if data_source == "real_uwb":
        train_loader, val_loader = make_real_uwb_loaders(cfg, stats, pack)
        data_protocol = (
            "recorded true mount; no synthetic R_BS; "
            + ("recorded UWB" if use_uwb_from_cfg(cfg["data"]) else "IMU only")
            + f"; train heading_aug={cfg['data'].get('heading_aug', 'none')}"
            + f"; phone_orientation_aug={cfg['data'].get('phone_orientation_aug', 'none')}"
        )
    elif data_source == "amass_paraattach":
        data_protocol = "AMASS ParaAttach; clip-constant R_MS mount; ideal device distance"
    else:
        pack = load_amass_rms_pack(cfg)
        train_loader, val_loader = make_amass_rms_loaders(
            cfg, stats, pack, yaw_align=bool(args.yaw_align)
        )
        data_protocol = (
            "synthetic AMASS; R_BS unknown/window-constant; synthetic UWB"
        )
    n_in = int(cfg["data"]["input_dim"])
    use_uwb = use_uwb_from_cfg(cfg["data"])
    stats_dim = int(stats["mean"].shape[0])
    if stats_dim != n_in:
        raise RuntimeError(
            f"norm_stats dim={stats_dim} != config input_dim={n_in}. "
            f"Re-run mobileposer_research.position.data.{builder} with this config."
        )
    print(
        f"[position] source={data_source} "
        f"train_windows={len(train_loader.dataset)} "
        f"val_windows={len(val_loader.dataset)} "
        f"input={'a_M+R_MS+uwb_m' if use_uwb else 'a_M+R_MS'} "
        f"({n_in}) use_uwb={use_uwb} "
        f"protocol={data_protocol} yaw_align={bool(args.yaw_align)}"
    )

    model = PosClassifier.from_config(cfg).to(device)
    check_selection_split(cfg, len(train_loader.dataset), len(val_loader.dataset))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"]["weight_decay"],
    )
    ce = nn.CrossEntropyLoss()

    log_path = log_dir / "train_log.csv"
    start_epoch = 1
    best_joint = -1.0
    if resume.exists():
        payload = torch.load(resume, map_location=device)
        check_checkpoint(payload, cfg)
        model.load_state_dict(payload["model"])
        start_epoch = int(payload.get("epoch", 0)) + 1
        best_joint = float(payload.get("metrics", {}).get("joint_acc", -1.0))
        print(f"resume from {resume} epoch={start_epoch - 1} best_joint={best_joint:.4f}")

    log_mode = "a" if start_epoch > 1 and log_path.exists() else "w"
    with open(log_path, log_mode, newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if log_mode == "w":
            writer.writerow(
                ["epoch", "train_loss", "val_loss", "watch_acc", "phone_acc", "joint_acc"]
            )

        for epoch in range(start_epoch, cfg["train"]["epochs"] + 1):
            model.train()
            running = 0.0
            n = 0
            pbar = tqdm(train_loader, desc=f"epoch {epoch}")
            for step, (x, yw, yp) in enumerate(pbar, start=1):
                x = x.to(device)
                yw = yw.to(device)
                yp = yp.to(device)
                opt.zero_grad(set_to_none=True)
                lw, lp = model(x)
                loss = ce(lw, yw) + ce(lp, yp)
                loss.backward()
                opt.step()
                running += loss.item() * x.size(0)
                n += x.size(0)
                if step % cfg["train"]["log_every"] == 0:
                    pbar.set_postfix(loss=running / max(n, 1))

            train_loss = running / max(n, 1)
            metrics = evaluate(model, val_loader, device) if selection == "best_joint_acc" else {}
            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{metrics['loss']:.6f}" if metrics else "",
                    f"{metrics['watch_acc']:.4f}" if metrics else "",
                    f"{metrics['phone_acc']:.4f}" if metrics else "",
                    f"{metrics['joint_acc']:.4f}" if metrics else "",
                ]
            )
            f.flush()
            if metrics: print(
                f"[epoch {epoch}] train_loss={train_loss:.4f} "
                f"val_loss={metrics['loss']:.4f} "
                f"watch={metrics['watch_acc']:.3f} "
                f"phone={metrics['phone_acc']:.3f} "
                f"joint={metrics['joint_acc']:.3f}"
            )
            else: print(f"[epoch {epoch}] train_loss={train_loss:.4f}; fixed_epochs, no validation")

            torch.save(
                {**placement_metadata(protocol), "epoch": epoch, "model": model.state_dict(), "cfg": cfg, "metrics": metrics},
                ckpt_dir / "last.pt",
            )
            if metrics and metrics["joint_acc"] > best_joint:
                best_joint = metrics["joint_acc"]
                torch.save(
                    {
                        **placement_metadata(protocol),
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "cfg": cfg,
                        "metrics": metrics,
                    },
                    ckpt_dir / "best_joint_acc.pt",
                )
                print(f"  -> saved best_joint_acc.pt ({best_joint:.4f})")
            if selection == "fixed_epochs" and epoch == cfg["train"]["epochs"]:
                torch.save({**placement_metadata(protocol), "epoch": epoch, "model": model.state_dict(),
                            "cfg": cfg, "metrics": {}, "selection": selection,
                            "epoch_selection_source": cfg["train"]["epoch_selection_source"]},
                           ckpt_dir / "final.pt")

    print(f"done. best joint_acc={best_joint:.4f}" if selection == "best_joint_acc"
          else f"done. fixed_epochs={cfg['train']['epochs']}; final.pt")
    print(f"log: {log_path}")


if __name__ == "__main__":
    main()
