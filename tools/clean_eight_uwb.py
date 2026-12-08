"""Create a versioned >3 m UWB cleaning view using frozen split membership.

Distances remain stored for provenance. Rejected selected measurements disable
both sources for that frame, so phone fallback cannot rescue a rejected window.
No smoothing, clipping, time compression, or repartitioning is performed.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil

import torch
import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip, pick_uwb_m
from mobileposer_research.position.evaluate_real import audit_clips
from mobileposer_research.position.placement import EIGHT_PROTOCOL


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open("x",encoding="utf-8") as f: json.dump(value,f,indent=2,ensure_ascii=False)


def filtered_mask(distance, valid, maximum=3.0):
    selected, available = pick_uwb_m(distance,valid,0,1)
    rejected = available & (selected > maximum)
    mask = valid.bool() & torch.isfinite(distance) & (distance <= maximum)
    mask[rejected] = False
    return mask,rejected


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-config',required=True)
    p.add_argument('--test-split',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--config',required=True)
    p.add_argument('--report',required=True)
    args=p.parse_args()
    config_path=resolve_path(args.source_config)
    cfg=yaml.safe_load(config_path.read_text())
    source=resolve_path(cfg['data']['raw_real_uwb_dir']).parent
    output,report,new_config=map(resolve_path,(args.output,args.report,args.config))
    dataset_id=output.name
    splits={a:resolve_path(f'registry/splits/{dataset_id}_{a}.json') for a in ('development','external_test')}
    for dest in (output,report,new_config,*splits.values()):
        if dest.exists():raise FileExistsError(dest)
    rel=lambda path:path.relative_to(resolve_path('.')).as_posix()
    policy={'id':'selected_uwb_max3m_drop_window_v1','max_distance_m':3.0,'comparison':'>',
            'window_len':90,'stride':15,'reject_entire_window_if_any_selected_frame_exceeds':True,
            'fallback_after_rejection':False,'raw_distances_preserved':True}
    rows,removed,part_summary,source_hashes=[],[],{},{}
    for area,source_split in (('development',resolve_path(cfg['data']['split_manifest'])),('external_test',resolve_path(args.test_split))):
        manifest=json.loads(source_split.read_text())
        src_root=resolve_path(manifest['source_root'])
        membership={s:k for k in ('train','val','test') for s in manifest[k+'_clips']}
        assert len(membership)==len(manifest['clip_order']) and set(membership)==set(manifest['clip_order'])
        destinations=[]
        for clip_rel in manifest['clip_order']:
            old,new=src_root/clip_rel,output/area/clip_rel
            original=load_live_clip(old,placement_protocol=EIGHT_PROTOCOL)
            lab=torch.load(old/'labels.pt',map_location='cpu',weights_only=False)
            meta=json.loads((old/'meta.json').read_text());quality=json.loads((old/'quality.json').read_text())
            hashes={name:sha(old/name) for name in ('labels.pt','meta.json','quality.json')}
            source_hashes[rel(old)]=hashes
            clean=dict(lab)
            clean['source_uwb_valid']=lab['uwb_valid'].clone()
            clean['uwb_valid'],clean['uwb_range_rejected']=filtered_mask(lab['uwb_distance_m'],lab['uwb_valid'])
            meta['source_dataset_id']=meta['dataset_id'];meta['dataset_id']=dataset_id
            meta['uwb_cleaning']={**policy,'source_clip':rel(old),'source_sha256':hashes}
            quality['uwb_cleaning']={**policy,'rejected_frames':int(clean['uwb_range_rejected'].sum())}
            quality['source_uwb_valid_fraction']=quality.get('uwb_valid_fraction')
            quality['uwb_valid_fraction']=clean['uwb_valid'].double().mean(0).tolist()
            new.mkdir(parents=True)
            torch.save(clean,new/'labels.pt');write(new/'meta.json',meta);write(new/'quality.json',quality)
            cal=Path(meta['calibration_file']);target=output/area/cal
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src_root/cal,target)
            c=load_live_clip(new,placement_protocol=EIGHT_PROTOCOL)
            old_starts={s for s in range(0,c['n_frames']-90+1,15) if original['valid'][s:s+90].all()}
            new_starts={s for s in range(0,c['n_frames']-90+1,15) if c['valid'][s:s+90].all()}
            expected={s for s in old_starts if not (original['uwb'][s:s+90]>3).any()}
            assert new_starts==expected and new_starts<=old_starts
            assert not (c['uwb'][c['valid']]>3).any()
            for key,value in lab.items():
                if torch.is_tensor(value) and key!='uwb_valid':
                    torch.testing.assert_close(clean[key],value,atol=0,rtol=0,equal_nan=True)
            part=membership[clip_rel]
            item={'partition':part,'subject':meta['subject_id'],'action':meta['action'],'combo':meta['wear'],
                  'path':rel(new),'before':len(old_starts),'after':len(new_starts),'removed':len(old_starts-new_starts),
                  'rejected_frames':int(clean['uwb_range_rejected'].sum())}
            rows.append(item)
            for start in sorted(old_starts-new_starts):removed.append({**item,'start_frame':start,'start_s':start/30,'end_s':(start+90)/30})
            summary=part_summary.setdefault(part,{'clips':0,'before':0,'after':0,'removed':0,'zero_window_clips':0})
            summary['clips']+=1;summary['zero_window_clips']+=int(not new_starts)
            for key in ('before','after','removed'):summary[key]+=item[key]
            destinations.append(new)
        converted={**manifest,'dataset_id':dataset_id,'source_root':rel(output/area),
                   'source_split':rel(source_split),'source_split_sha256':sha(source_split),'uwb_cleaning':policy}
        write(splits[area],converted)
        audit=audit_clips(destinations,placement_protocol=EIGHT_PROTOCOL)
        write(output/f'audit/{area}.json',audit)
        assert audit['n_errors']==0,audit['errors'][:3]
    # Ensure the source version has not changed while preparing the new one.
    for path,hashes in source_hashes.items():
        for name,digest in hashes.items():assert sha(resolve_path(path)/name)==digest
    new_cfg=copy.deepcopy(cfg)
    run='position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1'
    new_cfg['experiment']['name']=run
    new_cfg['data'].update(dataset_id=dataset_id,raw_real_uwb_dir=rel(output/'development'),
        split_manifest=rel(splits['development']),out_dir='data/processed/position/real_uwb_controlled_front_v1_eight_max3m_yaw_v1')
    new_cfg['train'].update(run_dir=f'runs/position/{run}',ckpt_dir=f'runs/position/{run}/checkpoints',log_dir=f'runs/position/{run}/logs')
    new_cfg['eval'].update(checkpoint=f'runs/position/{run}/checkpoints/best_joint_acc.pt',log_dir=f'runs/position/{run}/evaluations/p04')
    with new_config.open('x') as f:yaml.safe_dump(new_cfg,f,sort_keys=False)
    record={'dataset_id':dataset_id,'policy':policy,'partitions':part_summary,'source_config_sha256':sha(config_path),
            'script_sha256':sha(Path(__file__)),'source_files':source_hashes,
            'output_files':{row['path']:{name:sha(resolve_path(row['path'])/name) for name in ('labels.pt','meta.json','quality.json')} for row in rows},
            'config':rel(new_config),'split_sha256':{rel(path):sha(path) for path in splits.values()}}
    write(output/'cleaning_manifest.json',record)
    write(report/'summary.json',{'dataset_id':dataset_id,'policy':policy,'partitions':part_summary,'config':rel(new_config)})
    for name,items in (('clips',rows),('removed_windows',removed)):
        with (report/f'{name}.csv').open('x',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(items[0]));writer.writeheader();writer.writerows(items)
    print(json.dumps(part_summary,indent=2))


if __name__=='__main__':main()
