"""Matched phone-orientation transplantation across p02; diagnostic use of true labels."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.analysis.cross_subject_mechanism import CODE, LOGS, save
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import load_live_clip, build_live_index, live_window_features
from mobileposer_research.position.models import PosClassifier

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',required=True);args=ap.parse_args()
    out=resolve_path(args.output_dir);out.mkdir(parents=True,exist_ok=False);torch.set_num_threads(4)
    manifest=json.loads(resolve_path('registry/splits/p01_g12_train_g3_val.json').read_text())
    train=[]
    for rel in manifest['train_clips']:
        c=load_live_clip(resolve_path(manifest['source_root'])/rel);idx,_,_=build_live_index([c],90,15)
        if len(idx):train.append((rel,c,idx[:,1].tolist()))
    d=pd.read_csv(resolve_path(f'{LOGS}/p02_test/window_predictions_seed42.csv')).sort_values(['clip_path','start_frame']).reset_index(drop=True)
    xs=[];desc=[]
    for rel,g in d.groupby('clip_path',sort=False):
        c=load_live_clip(resolve_path('data/raw/real_uwb/p02/test_p02')/rel)
        x=torch.stack([live_window_features(c,int(s),90,30.,use_uwb=True) for s in g.start_frame])
        for label in ['true_phone','opposite_phone']:
            refs=[(r,t,ss) for r,t,ss in train if t['action']==c['action'] and t['phone_facing']==c['phone_facing'] and t['y_watch']==c['y_watch'] and t['y_phone']==(c['y_phone'] if label=='true_phone' else 1-c['y_phone'])]
            for donor,t,ss in refs:
                take=np.rint(np.linspace(0,len(ss)-1,len(x))).astype(int)
                z=x.clone()
                for j,k in enumerate(take):z[j,:,15:24]=t['ori_p'][ss[k]:ss[k]+90].reshape(90,9)
                for name,xx in [('baseline',x),(label,z)]:
                    xs.append(xx)
                    desc.extend([dict(clip=rel,start_frame=int(s),donor=donor,donor_label=label,condition=name,true=CODE[g.combo.iloc[0]]) for s in g.start_frame])
    x=torch.cat(xs);meta=pd.DataFrame(desc);rows=[]
    for seed in (42,43,44):
        for mode in ('imu','uwb'):
            cfg=load_config(resolve_path(f'configs/position/real_{mode}'+('' if seed==42 else f'_seed{seed}')+'.yaml'))
            cp=torch.load(resolve_path(cfg['eval']['checkpoint']),map_location='cpu',weights_only=False)
            model=PosClassifier(n_input=cfg['data']['input_dim'],n_hidden=128,n_lstm_layers=2,bidirectional=True,dropout=0);model.load_state_dict(cp['model']);model.eval()
            norm=load_norm_stats(resolve_path(cfg['data']['out_dir'])/'norm_stats.pt');mean=norm['mean'].reshape(1,1,-1);std=norm['std'].clamp_min(1e-6).reshape(1,1,-1)
            pred=[];prob=[]
            with torch.inference_mode():
                for batch in x.split(128):
                    batch=batch[:,:,:cfg['data']['input_dim']]
                    w,p=model((batch-mean)/std);pred.extend((2*w.argmax(-1)+p.argmax(-1)).tolist());prob.extend(p.softmax(-1)[:,1].tolist())
            result=meta.copy();result['seed']=seed;result['model']=mode;result['prediction']=pred;result['p_right']=prob
            # Baseline copies must reproduce the appropriate saved predictions exactly.
            expected=pd.read_csv(resolve_path(f'{LOGS}/p02_test/window_predictions_seed{seed}.csv')).set_index(['clip_path','start_frame'])[mode+'_prediction'].map(CODE)
            b=result[result.condition=='baseline'];assert np.array_equal(b.prediction.to_numpy(),expected.loc[list(zip(b['clip'],b.start_frame))].to_numpy())
            rows.extend(result.to_dict('records'));save(out,'predictions',rows);print('orientation probe',seed,mode,flush=True)

if __name__=='__main__':main()
