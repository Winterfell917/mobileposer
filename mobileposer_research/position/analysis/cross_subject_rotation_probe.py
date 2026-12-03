"""Coherent rotation probes preserving UWB and inter-device relative orientation."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.analysis.cross_subject_mechanism import CASES, CODE, LOGS, save
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import load_live_clip, live_window_features
from mobileposer_research.position.models import PosClassifier

def rotate(x,q,devices=('watch','phone')):
    z=x.clone();q=torch.as_tensor(q,dtype=x.dtype)
    for device in devices:
        start=0 if device=='watch' else 12
        z[:,:,start:start+3]=torch.einsum('ij,btj->bti',q,x[:,:,start:start+3])
        r=x[:,:,start+3:start+12].reshape(len(x),90,3,3)
        z[:,:,start+3:start+12]=torch.einsum('ij,btjk->btik',q,r).reshape(len(x),90,9)
    return z

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--analysis-dir',required=True);ap.add_argument('--output-dir',required=True);args=ap.parse_args()
    src=resolve_path(args.analysis_dir);out=resolve_path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    features=pd.read_csv(src/'clip_features.csv');p1=features[features.subject=='p01']
    manifest=json.loads(resolve_path('registry/splits/p01_g12_train_g3_val.json').read_text())
    base=pd.read_csv(resolve_path(f'{LOGS}/p02_test/window_predictions_seed42.csv')).sort_values(['clip_path','start_frame']).reset_index(drop=True)
    cache={r:load_live_clip(resolve_path('data/raw/real_uwb/p02/test_p02')/r) for r in base.clip_path.unique()}
    xb=torch.stack([live_window_features(cache[r.clip_path],int(r.start_frame),90,30.,use_uwb=True) for r in base.itertuples()])
    true=base.combo.map(CODE).to_numpy();rows=[];checks=[]
    for seed in (42,43,44):
        cfg=load_config(resolve_path(f'configs/position/real_uwb'+('' if seed==42 else f'_seed{seed}')+'.yaml'))
        payload=torch.load(resolve_path(cfg['eval']['checkpoint']),map_location='cpu',weights_only=False)
        model=PosClassifier(n_input=25,n_hidden=128,n_lstm_layers=2,bidirectional=True,dropout=0);model.load_state_dict(payload['model']);model.eval()
        norm=load_norm_stats(resolve_path(cfg['data']['out_dir'])/'norm_stats.pt');mean=norm['mean'].reshape(1,1,-1);std=norm['std'].clamp_min(1e-6).reshape(1,1,-1)
        def record(name,ids,x,donor=''):
            pred=[];prob=[]
            with torch.inference_mode():
                for b in x.split(128):
                    w,p=model((b-mean)/std);pred.extend((w.argmax(-1)*2+p.argmax(-1)).tolist());prob.extend(p.softmax(-1)[:,1].tolist())
            for i,pr,pb in zip(ids,pred,prob):
                rows.append(dict(seed=seed,clip=base.clip_path.iloc[i],start_frame=int(base.start_frame.iloc[i]),condition=name,donor=donor,true=int(true[i]),prediction=int(pr),p_right=float(pb)))
        record('baseline',np.arange(len(base)),xb)
        for angle in (90,180,270):
            q=Rotation.from_rotvec([0,np.radians(angle),0]).as_matrix()
            z=rotate(xb,q)
            # Verify that this is a representation probe, not a change in relative geometry.
            w0=xb[:,:,3:12].reshape(-1,3,3);p0=xb[:,:,15:24].reshape(-1,3,3)
            w1=z[:,:,3:12].reshape(-1,3,3);p1r=z[:,:,15:24].reshape(-1,3,3)
            err=float((w0.transpose(1,2)@p0-w1.transpose(1,2)@p1r).abs().max())
            checks.append(dict(seed=seed,angle=angle,relative_orientation_max_error=err,uwb_max_error=float((z[:,:,24]-xb[:,:,24]).abs().max())))
            record(f'global_yaw_{angle}',np.arange(len(base)),z)
        for rel in CASES:
            ids=np.where(base.clip_path.to_numpy()==rel)[0];x=xb[ids]
            f=features[(features.subject=='p02')&(features['clip']==rel)].iloc[0]
            refs=p1[(p1.action==f.action)&(p1.combo==f.combo)&(p1.facing==f.facing)]
            rp=np.array([f[f'p_r{i}'] for i in range(9)]).reshape(3,3)
            for angle in (-90,-60,-30,30,60):
                q=Rotation.from_rotvec([0,np.radians(angle),0]).as_matrix();record(f'global_yaw_{angle}',ids,rotate(x,q))
            for _,ref in refs.iterrows():
                rt=np.array([ref[f'p_r{i}'] for i in range(9)]).reshape(3,3)
                q=rt@rp.T;yaw=np.arctan2(q[0,2],q[0,0]);qy=Rotation.from_rotvec([0,yaw,0]).as_matrix()
                record('global_yaw_to_train_phone',ids,rotate(x,qy),ref['clip'])
                record('global_rotation_to_train_phone',ids,rotate(x,q),ref['clip'])
                for name,r in [('own_phone_orientation_constant',rp),('train_phone_orientation_constant',rt)]:
                    z=x.clone();z[:,:,15:24]=torch.tensor(r.ravel(),dtype=z.dtype);record(name,ids,z,ref['clip'])
        save(out,'rotation_predictions',rows);print('rotation seed',seed,'done',flush=True)
    save(out,'invariance_checks',checks)

if __name__=='__main__':main()
