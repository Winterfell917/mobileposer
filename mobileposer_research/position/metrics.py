"""Eight-placement metrics; no side-only encoding or mirror assumptions."""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from mobileposer_research.position.placement import EIGHT_PROTOCOL, placement_metadata


def confusion(true, pred, classes):
    true, pred = np.asarray(true), np.asarray(pred)
    if true.shape != pred.shape or true.ndim != 1:
        raise ValueError("labels must be matching one-dimensional arrays")
    if not np.issubdtype(true.dtype, np.integer) or not np.issubdtype(pred.dtype, np.integer):
        raise ValueError("labels must be integer arrays")
    if np.any((true < 0) | (true >= classes) | (pred < 0) | (pred >= classes)):
        raise ValueError("labels outside declared class range")
    out = np.zeros((classes, classes), dtype=np.int64)
    np.add.at(out, (true, pred), 1)
    return out


def eight_class_metrics(pred: dict, meta: list[dict], *, breakdown: bool = True) -> dict:
    yw, yp, pw, pp = [np.asarray(pred[k]) for k in ("yw", "yp", "pw", "pp")]
    n = len(yw)
    if not (len(meta) == len(yp) == len(pw) == len(pp) == n):
        raise ValueError("prediction and window metadata counts differ")
    cw, cp = confusion(yw, pw, 2), confusion(yp, pp, 4)
    joint = confusion(4*yw+yp, 4*pw+pp, 8)
    def accuracy(mask):
        return float(np.mean(mask)) if n else None
    phone_side, predicted_side = yp % 2, pp % 2
    phone_type, predicted_type = yp // 2, pp // 2
    ew, ep = yw != pw, yp != pp
    mirror = (pw == 1-yw) & (pp == (yp ^ 1))
    out = {
        **placement_metadata(EIGHT_PROTOCOL), "n": n,
        "watch_acc": accuracy(~ew), "phone_acc": accuracy(~ep),
        "joint_acc": accuracy(~(ew | ep)),
        "cm_watch": cw.tolist(), "cm_phone": cp.tolist(), "cm_joint8": joint.tolist(),
        "cm_phone_side": confusion(phone_side, predicted_side, 2).tolist(),
        "cm_phone_type": confusion(phone_type, predicted_type, 2).tolist(),
        "phone_side_acc": accuracy(phone_side == predicted_side),
        "phone_type_acc": accuracy(phone_type == predicted_type),
        "phone_type_order": ["pocket", "hand"], "phone_side_order": ["left", "right"],
        "joint_support": joint.sum(1).tolist(),
        "joint_recall": [float(joint[i,i]/total) if total else None for i,total in enumerate(joint.sum(1))],
        "errors": {"correct": int((~(ew | ep)).sum()), "phone_only": int((ep & ~ew).sum()),
                   "watch_only": int((ew & ~ep).sum()), "both_wrong": int((ew & ep).sum()),
                   "complete_mirror": int(mirror.sum())},
    }
    if "loss" in pred:
        out["loss"] = float(pred["loss"])
    buckets = defaultdict(list)
    for i, m in enumerate(meta):
        buckets[m["path"] if "path" in m else m["seq"]].append(i)
    correct = 0
    for ids in buckets.values():
        truth = 4*yw[ids]+yp[ids]
        if len(set(truth.tolist())) != 1:
            raise ValueError("a clip contains changing placement labels; segment it first")
        voted = np.bincount(4*pw[ids]+pp[ids], minlength=8).argmax()
        correct += int(voted == truth[0])
    out.update(n_seq=len(buckets), seq_joint_acc=correct/len(buckets) if buckets else None)
    if breakdown:
        classes = out["joint_classes"]
        for dimension in ("combo", "action", "clip"):
            groups = defaultdict(list)
            if dimension == "combo":
                groups.update({key: [] for key in classes})
            for i, m in enumerate(meta):
                key = classes[4*int(yw[i])+int(yp[i])] if dimension == "combo" else (
                    str(m["path"] if "path" in m else m["seq"]) if dimension == "clip" else str(m.get("action", "unknown")))
                groups[key].append(i)
            out["by_"+dimension] = {
                key: eight_class_metrics({k: pred[k][np.asarray(ids, dtype=int)] for k in ("yw", "yp", "pw", "pp")},
                                         [meta[i] for i in ids], breakdown=False)
                for key, ids in groups.items()
            }
    return out
