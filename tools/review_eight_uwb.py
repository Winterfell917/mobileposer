"""Flag and plot unusual delivered UWB without filtering or changing labels."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip
from mobileposer_research.position.placement import EIGHT_PROTOCOL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",required=True)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    root,output=resolve_path(args.root),resolve_path(args.output)
    if output.exists():
        raise FileExistsError(output)
    rows=[]
    for path in sorted(root.rglob("labels.pt")):
        c=load_live_clip(path.parent,placement_protocol=EIGHT_PROTOCOL)
        lab=torch.load(path,map_location="cpu",weights_only=False)
        meta=json.loads((path.parent/"meta.json").read_text())
        valid=c["valid"]
        starts=[s for s in range(0,c["n_frames"]-90+1,15) if bool(valid[s:s+90].all())]
        used=torch.zeros(c["n_frames"],dtype=torch.bool)
        for s in starts: used[s:s+90]=True
        high=(c["uwb"]>3)&used
        any_high=(c["uwb"]>3)&(lab["uwb_valid"].any(1))
        if not any_high.any(): continue
        stamps=lab["uwb_timestamp_s"]
        selected_source=torch.where(lab["uwb_valid"][:,1],1,0)
        held_records={(int(selected_source[i]),float(stamps[i,selected_source[i]])) for i in high.nonzero().flatten().tolist()}
        both_high=(lab["uwb_distance_m"]>3)&lab["uwb_valid"]
        both_valid=lab["uwb_valid"].all(1)&high
        diff=(lab["uwb_distance_m"][:,0]-lab["uwb_distance_m"][:,1]).abs()
        rows.append({"path":path.parent.relative_to(root).as_posix(),"subject":meta["subject_id"],
            "partition":"test" if meta["subject_id"]=="p05" else "val" if meta["subject_id"]=="p04" else "train",
            "action":meta["action"],"combo":meta["wear"],"max_selected_m":float(c["uwb"].max()),
            "all_valid_frames_gt3":int(any_high.sum()),"used_frames_gt3":int(high.sum()),
            "windows_gt3":sum(bool((c["uwb"][s:s+90]>3).any()) for s in starts),
            "distinct_selected_held_records_gt3":len(held_records),
            "both_channels_gt3_used_frames":int((both_high.all(1)&high).sum()),
            "both_valid_at_high_frames":int(both_valid.sum()),
            "median_held_channel_difference_m":float(diff[both_valid].median()) if both_valid.any() else None})
    output.mkdir(parents=True)
    with (output/"flagged_clips.csv").open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    figures=[]
    for part in ("train","val","test"):
        row=max((r for r in rows if r["partition"]==part and r["used_frames_gt3"]),key=lambda r:r["max_selected_m"])
        path=root/row["path"]
        lab=torch.load(path/"labels.pt",map_location="cpu",weights_only=False)
        c=load_live_clip(path,placement_protocol=EIGHT_PROTOCOL)
        starts=[s for s in range(0,c["n_frames"]-90+1,15) if bool(c["valid"][s:s+90].all())]
        used=np.zeros(c["n_frames"],dtype=bool)
        for s in starts:used[s:s+90]=True
        t=lab["grid_time_s"].numpy()
        fig,axes=plt.subplots(2,1,figsize=(12,5),sharex=True,gridspec_kw={"height_ratios":[4,1]},layout="constrained")
        for idx,name,color in ((0,"Watch held UWB","#d68c20"),(1,"Phone held UWB","#087e8b")):
            d=lab["uwb_distance_m"][:,idx].numpy().copy();d[~lab["uwb_valid"][:,idx].numpy()]=np.nan
            axes[0].plot(t,d,label=name,color=color,lw=1)
        axes[0].axhline(3,color="crimson",ls="--",label="3 m review flag (not a filter)")
        axes[0].set(ylabel="Distance (m)",title=f"{part}: {row['subject']} / {row['action']} / {row['combo']}\n{row['windows_gt3']} retained overlapping windows contain >3 m")
        axes[0].legend(loc="upper right",fontsize=8);axes[0].grid(alpha=.2)
        axes[1].fill_between(t,0,used.astype(int),step="post",alpha=.3,label="Covered by retained windows")
        axes[1].plot(t,np.where(used & (c["uwb"].numpy()>3),.5,np.nan),"r.",markersize=2,label="Selected UWB >3 m")
        axes[1].set(ylim=(0,1.1),yticks=[],xlabel="Seconds from clip start")
        axes[1].legend(loc="lower right",fontsize=8)
        name=f"uwb_review_{part}.png";fig.savefig(output/name,dpi=160);plt.close(fig);figures.append(name)
    summary={"threshold_m":3,"action":"flag_only_no_filter","clips":len(rows),
        "clips_with_used_high":sum(r["used_frames_gt3"]>0 for r in rows),
        "windows_with_high":sum(r["windows_gt3"] for r in rows),
        "partition_counts":{p:{"clips":sum(r["used_frames_gt3"]>0 for r in rows if r["partition"]==p),
                              "windows":sum(r["windows_gt3"] for r in rows if r["partition"]==p)} for p in ("train","val","test")},
        "figures":figures,"interpretation":"Channel agreement is for held samples on a common grid; it is not independent ground truth. Distinct held records are callback identities, not independent window samples."}
    (output/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":main()
