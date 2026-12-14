"""Read the five-subject pos_eight delivery and print diagnostic limits only."""
from __future__ import annotations

from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_metadata
from .paraattach import ACC_GROUPS, FPS, META


def subject_limits(samples):
    """Give each subject a separate upper tail, independent of recording duration."""
    values = {subject: np.concatenate(parts) for subject, parts in samples.items()}
    tails = {subject: float(np.percentile(x, 99.99)) for subject, x in values.items()}
    threshold = 5 * math.ceil(max(tails.values()) / 5)
    return dict(p99_99_by_subject=tails, threshold_m_s2=threshold,
                frames=sum(len(x) for x in values.values()),
                max_m_s2=max(float(x.max()) for x in values.values()),
                above_threshold=sum(int((x > threshold).sum()) for x in values.values()))


def calibrate(root: Path):
    """Include p04 and p05 explicitly for reporting, never for a training transform."""
    groups = {group: defaultdict(list) for group in ACC_GROUPS}
    clips = Counter()
    # Read the delivery's frozen lists. Its paths use Windows separators.
    for area, splits in (("development", ("train", "val")), ("external_test", ("test",))):
        path = root / "registry" / "splits" / f"{area}.json"
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        check_metadata(manifest, EIGHT_PROTOCOL, context=area)
        names = [name for split in splits for name in manifest[f"{split}_clips"]]
        if len(set(names)) != len(names) or sorted(names) != sorted(manifest["clip_order"]):
            raise ValueError(f"{area}: duplicated or missing clips")
        for name in names:
            relative = Path(name.replace("\\", "/"))
            folder, subject, wear, _ = relative.parts
            if folder != "clips" or ".." in relative.parts:
                raise ValueError(f"unexpected clip path: {name}")
            clip = torch.load(root / area / relative / "labels.pt", map_location="cpu", weights_only=True)
            w, p = int(clip["y_watch"]), int(clip["y_phone"])
            if (clip["fps"] != FPS or clip["devices"] != ["apple_watch", "iphone"]
                    or w not in range(2) or p not in range(4) or META["joint_classes"][4 * w + p] != wear):
                raise ValueError(f"unexpected label or device protocol: {name}")
            clips[subject] += 1
            for device, group in enumerate((ACC_GROUPS[w], ACC_GROUPS[2 + p])):
                valid = clip["motion_valid"][:, device]
                norms = clip["acceleration"][valid, device].double().norm(dim=-1).numpy()
                if not len(norms) or not np.isfinite(norms).all():
                    raise ValueError(f"missing or invalid acceleration: {name}")
                groups[group][subject].append(norms)
    if set(clips) != {"p01", "p02", "p03", "p04", "p05"} or any(set(s) != set(clips) for s in groups.values()):
        raise ValueError("expected all five subjects in every placement group")
    return dict(clips=dict(clips), groups={g: subject_limits(s) for g, s in groups.items()})


if __name__ == "__main__":
    print(json.dumps(calibrate(resolve_path("data/raw/real_uwb/pos_eight")), indent=2))
