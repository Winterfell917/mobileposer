"""Window-constant pocket-phone remounts in sensor axes; model-frame a_M is fixed."""
from __future__ import annotations

import torch

PHONE_AUG_MODES = ("none", "pocket_flip4")
FLIP_NAMES = ("identity", "x180", "y180", "z180")
FLIP_SIGNS = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))


def check_phone_aug(mode: str) -> str:
    if mode not in PHONE_AUG_MODES:
        raise ValueError(f"phone_orientation_aug={mode!r}; expected {PHONE_AUG_MODES}")
    return mode


def check_aug_metadata(record: dict, cfg: dict) -> None:
    """Reject normalization/index metadata from a different augmentation recipe."""
    for key in ("heading_aug", "phone_orientation_aug"):
        if record.get(key, "none") != cfg["data"].get(key, "none"):
            raise ValueError(f"{key} differs between artifact and config")


def flip_matrix(index: int, reference: torch.Tensor) -> torch.Tensor:
    if index not in range(4):
        raise ValueError("phone flip must be one of 0,1,2,3")
    return torch.diag(reference.new_tensor(FLIP_SIGNS[index]))


def flip_phone_orientation(orientation: torch.Tensor, phone_label: int, index: int) -> torch.Tensor:
    """R_MS'[t] = R_MS[t] F; F maps new sensor axes into original sensor axes.

    Labels 0/1 are pockets in both supported contracts. Labels 2/3 are hands
    and remain unchanged. Under the fixed-point approximation, a_M and UWB
    stay fixed; a_S would change to F.T @ a_S if using sensor-frame inputs.
    """
    if phone_label not in range(4):
        raise ValueError("invalid phone label")
    f = flip_matrix(index, orientation)
    return orientation @ f if phone_label < 2 and index else orientation


def augmentation_recipe(heading: str, phone: str) -> dict:
    check_phone_aug(phone)
    return {"schema_version": 1, "heading_aug": heading, "phone_orientation_aug": phone,
            "yaw_axis": "model_Y_up", "yaw_sampling": "one shared angle per window/read",
            "phone_matrix_side": "right", "phone_axes": "sensor axes (columns of R_MS)",
            "flip_names": list(FLIP_NAMES), "flip_diagonals": [list(s) for s in FLIP_SIGNS],
            "probabilities": [.25] * 4 if phone == "pocket_flip4" else [1., 0., 0., 0.],
            "phone_labels_affected": [0, 1], "unchanged": ["hand-phone remount", "a_M under remount", "UWB", "labels", "validity", "window membership"],
            "normalization": "equal weight per original training frame occurrence; exact uniform-yaw and discrete-flip moments",
            "limits": "Ideal orientation remount, not a simulation of lever arms, pocket motion, RF occlusion or real sensor errors."}
