"""Versioned physical placement contracts, shared by real-data train/eval."""
from __future__ import annotations

from functools import lru_cache
import copy
import yaml

from mobileposer_research.common.paths import resolve_path

POCKET_PROTOCOL = "watch_wrist_phone_pocket_v1"
EIGHT_PROTOCOL = "watch_wrist_phone_hand_pocket_v2"


@lru_cache(maxsize=None)
def _contract(protocol: str) -> dict:
    registry = yaml.safe_load(resolve_path("registry/datasets/real_uwb.yaml").read_text())
    if protocol not in registry["placement_protocols"]:
        raise ValueError(f"unknown placement_protocol={protocol!r}")
    return registry["placement_protocols"][protocol]


def placement_metadata(protocol: str = POCKET_PROTOCOL) -> dict:
    """Return protocol identity and ordered classes, never inferred from samples."""
    c = _contract(protocol)
    return {"placement_protocol": protocol, **{
        k: copy.deepcopy(c[k]) for k in ("watch_classes", "phone_classes", "joint_classes")
    }}


def phone_class_count(protocol: str) -> int:
    return len(_contract(protocol)["phone_classes"])


def check_metadata(value: dict, protocol: str, *, context: str) -> None:
    """Old artifacts may omit metadata; new artifacts must include class order."""
    actual = value.get("placement_protocol", POCKET_PROTOCOL)
    if actual != protocol:
        raise ValueError(f"{context}: placement protocol {actual!r} != {protocol!r}")
    for key, expected in placement_metadata(protocol).items():
        if key in value and value[key] != expected:
            raise ValueError(f"{context}: incompatible {key}")
        if protocol == EIGHT_PROTOCOL and key not in value:
            raise ValueError(f"{context}: missing {key}")


def config_protocol(cfg: dict, *, allow_template: bool = False) -> str:
    if cfg.get("template_only") and not allow_template:
        raise ValueError("Copy the eight-class template, set real data/split/run paths, and remove template_only before running")
    protocol = cfg.get("data", {}).get("placement_protocol", POCKET_PROTOCOL)
    count = phone_class_count(protocol)
    model_cfg = cfg.get("model", {})
    if int(model_cfg.get("n_phone_classes", count)) != count:
        raise ValueError("model.n_phone_classes conflicts with data.placement_protocol")
    source = cfg.get("data", {}).get("source")
    if protocol == EIGHT_PROTOCOL and source not in ("real_uwb", "amass_paraattach"):
        raise ValueError("eight-class data requires real_uwb or amass_paraattach")
    if source == "amass_paraattach" and protocol != EIGHT_PROTOCOL:
        raise ValueError("amass_paraattach requires the eight-class placement protocol")
    return protocol


def placement_labels(lab: dict, meta: dict, protocol: str) -> tuple[int, int]:
    """New labels come from physical placements, never guessed from body slots."""
    merged = dict(lab)
    for key in ("placement_protocol", "watch_placement", "phone_placement", "watch_classes", "phone_classes", "joint_classes"):
        if key in meta:
            if key in merged and merged[key] != meta[key]:
                raise ValueError(f"labels.pt and meta.json disagree on {key}")
            merged[key] = meta[key]
    check_metadata(merged, protocol, context="clip")
    c = _contract(protocol)
    try:
        return (c["watch_classes"].index(merged["watch_placement"]),
                c["phone_classes"].index(merged["phone_placement"]))
    except (KeyError, ValueError) as exc:
        raise ValueError("missing/unsupported explicit watch_placement or phone_placement") from exc


def check_checkpoint(payload: dict, cfg: dict) -> None:
    protocol = config_protocol(cfg)
    if config_protocol(payload.get("cfg", {})) != protocol:
        raise ValueError("checkpoint placement protocol differs from requested configuration")
    check_metadata(payload, protocol, context="checkpoint")
    saved = payload.get("cfg", {})
    architecture = cfg.get("model", {}).get("architecture", "bilstm")
    if saved.get("model", {}).get("architecture", "bilstm") != architecture:
        raise ValueError("checkpoint architecture mismatch")
    if architecture == "transformer":
        # Changing the head count preserves tensor shapes but changes attention.
        for section, key in (("model", "n_heads"), ("data", "window_len")):
            if saved[section][key] != cfg[section][key]:
                raise ValueError(f"checkpoint Transformer {key} mismatch")
    from .data.phone_augmentation import check_aug_metadata
    check_aug_metadata(payload.get("cfg", {}).get("data", {}), cfg)
    count = phone_class_count(protocol)
    if payload["model"]["head_phone.weight"].shape[0] != count:
        raise ValueError("checkpoint phone head does not match placement protocol")
