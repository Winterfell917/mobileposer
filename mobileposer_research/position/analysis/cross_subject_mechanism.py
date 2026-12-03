"""Label-informed frozen-model diagnostics; interventions are not deployable corrections."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.spatial.transform import Rotation
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import load_live_clip, live_window_features, build_live_index
from mobileposer_research.position.models import PosClassifier

COMBOS = ['LW+LP','LW+RP','RW+LP','RW+RP']
CODE = dict(zip(COMBOS, range(4)))
LOGS = 'experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs'
CASES = ['ArmCrossing/rw_rp/g01_screen_out','Waving/lw_lp/g01_screen_out',
         'Boxing/rw_lp/g01_screen_in','Sitting/lw_lp/g01_screen_in']

def save(out, name, rows):
    pd.DataFrame(rows).to_csv(out / (name+'.csv'), index=False, encoding='utf-8-sig')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',required=True)
    args=ap.parse_args();out=resolve_path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4)
    manifest=json.loads(resolve_path('registry/splits/p01_g12_train_g3_val.json').read_text())
    roots={'p01':resolve_path(manifest['source_root']), 'p02':resolve_path('data/raw/real_uwb/p02/test_p02')}
    ledgers={s:pd.read_csv(resolve_path(f'{LOGS}/p02_test/window_predictions_seed{s}.csv')) for s in (42,43,44)}
    ledger=ledgers[42].sort_values(['clip_path','start_frame']).reset_index(drop=True)
    keys=list(zip(ledger.clip_path,ledger.start_frame))
    for s,d in ledgers.items():
        assert not d.duplicated(['clip_path','start_frame']).any()
        assert set(zip(d.clip_path,d.start_frame))==set(keys)
        ledgers[s]=d.set_index(['clip_path','start_frame']).loc[keys].reset_index()
    clips={}; windows={}; clipstats=[]
    for subject,paths in [('p01',manifest['train_clips']),('p02',sorted(ledger.clip_path.unique()))]:
        for rel in paths:
            c=load_live_clip(roots[subject]/rel);clips[subject,rel]=c
            ix,_,_=build_live_index([c],90,15)
            starts=ix[:,1].tolist() if subject=='p01' else ledger[ledger.clip_path==rel].start_frame.tolist()
            if not starts: continue
            x=torch.stack([live_window_features(c,s,90,30.,use_uwb=True) for s in starts])
            windows[subject,rel]=(starts,x)
            code=2*c['y_watch']+c['y_phone']
            valid=c['valid'].numpy()
            row=dict(subject=subject,clip=rel,action=c['action'],facing=c['phone_facing'],combo=COMBOS[code],n_windows=len(starts),uwb_mean=float(x[:,:,24].mean()))
            for device in ['p','w']:
                r=c['ori_'+device].numpy()[valid].astype(float)
                mr=Rotation.from_matrix(r).mean().as_matrix()
                row.update({f'{device}_r{i}':v for i,v in enumerate(mr.ravel())})
                row[device+'_acc_norm']=float(c['acc_'+device][valid].norm(dim=-1).mean())
            clipstats.append(row)
        print('loaded',subject,flush=True)
    cs=pd.DataFrame(clipstats);save(out,'clip_features',cs)
    p1=cs[cs.subject=='p01']
    match={}
    orirows=[]
    for rel in ledger.clip_path.unique():
        c=clips['p02',rel];combo=COMBOS[2*c['y_watch']+c['y_phone']]
        rr=p1[(p1.action==c['action'])&(p1.facing==c['phone_facing'])&(p1.combo==combo)]
        match[rel]=rr['clip'].tolist()
        target=cs[(cs.subject=='p02')&(cs['clip']==rel)].iloc[0]
        for label,co in [('true',combo),('opposite_phone',COMBOS[CODE[combo]^1])]:
            donors=p1[(p1.action==c['action'])&(p1.facing==c['phone_facing'])&(p1.combo==co)]
            for _,r in donors.iterrows():
                record=dict(clip=rel,reference=r['clip'],reference_label=label)
                for device in ['p','w']:
                    a=np.array([target[f'{device}_r{i}'] for i in range(9)]).reshape(3,3)
                    b=np.array([r[f'{device}_r{i}'] for i in range(9)]).reshape(3,3)
                    record[device+'_orientation_gap_deg']=float(np.degrees(Rotation.from_matrix(a.T@b).magnitude()))
                record['uwb_gap_m']=float(target.uwb_mean-r.uwb_mean)
                orirows.append(record)
    save(out,'matched_orientation_gaps',orirows)
    # Descriptive composition, both conditional rates and equal-recording rates.
    strat=[]; byclip=[]
    for seed,d in ledgers.items():
        d=d.copy();d['phone_side']=d.combo.str[-2:];d['watch_side']=d.combo.str[:2]
        for dim in ['phone_side','watch_side','action','phone_facing','clip_path']:
            for condition,g in d.groupby(dim):
                n0=int((g.imu_state==0).sum());n1=int((g.imu_state==1).sum())
                reg=(g.imu_state==0)&(g.uwb_state==1);pers=(g.imu_state==1)&(g.uwb_state==1)
                strat.append(dict(seed=seed,dimension=dim,condition=condition,n=len(g),clips=g.clip_path.nunique(),regression=int(reg.sum()),regression_denom=n0,regression_rate=float(reg.sum()/n0) if n0 else np.nan,persistent=int(pers.sum()),persistent_denom=n1,persistent_rate=float(pers.sum()/n1) if n1 else np.nan,imu_phone_error=float((g.imu_state%2==1).mean()),uwb_phone_error=float((g.uwb_state%2==1).mean())))
        for rel,g in d.groupby('clip_path'):
            byclip.append(dict(seed=seed,clip=rel,action=g.action.iloc[0],watch=g.combo.iloc[0][:2],phone=g.combo.iloc[0][-2:],facing=g.phone_facing.iloc[0],n=len(g),n0=int((g.imu_state==0).sum()),n1=int((g.imu_state==1).sum()),reg=int(((g.imu_state==0)&(g.uwb_state==1)).sum()),persistent=int(((g.imu_state==1)&(g.uwb_state==1)).sum()),phone_error=float((g.uwb_state%2==1).mean())))
    save(out,'stratified',strat);save(out,'per_clip',byclip)
    overlap=[]
    for rel,g in ledger.groupby('clip_path',sort=False):
        ids=g.index.to_numpy();rr=[];pp=[]
        for seed in (42,43,44):
            d=ledgers[seed].iloc[ids]
            rr.append(((d.imu_state==0)&(d.uwb_state==1)).to_numpy())
            pp.append(((d.imu_state==1)&(d.uwb_state==1)).to_numpy())
        overlap.append(dict(clip=rel,reg_all3=int(np.all(rr,axis=0).sum()),reg_atleast2=int((np.sum(rr,axis=0)>=2).sum()),persistent_all3=int(np.all(pp,axis=0).sum()),n=len(ids)))
    save(out,'overlap',overlap)
    # Index all p02 windows in ledger order.
    xb=torch.stack([live_window_features(clips['p02',r.clip_path],int(r.start_frame),90,30.,use_uwb=True) for r in ledger.itertuples()])
    matched_ids=np.array([i for i,r in enumerate(ledger.clip_path) if match[r]])
    truth=ledger.combo.map(CODE).to_numpy()
    transformed=xb[matched_ids].clone()
    # Per-recording shift, determined with true labels; never fitted as a deployed rule.
    for rel in ledger.clip_path.unique():
        ids=np.where(ledger.clip_path.to_numpy()==rel)[0]
        if not match[rel]:continue
        ref=float(p1[p1['clip'].isin(match[rel])].uwb_mean.mean())
        delta=ref-float(xb[ids,:,24].mean())
        mask=np.isin(matched_ids,ids)
        transformed[mask,:,24]=(transformed[mask,:,24]+delta).clamp_min(0)
    summary=[];details=[];sweep=[];provenance=[]
    for seed in (42,43,44):
        suffix='' if seed==42 else f'_seed{seed}'
        cfg=load_config(resolve_path(f'configs/position/real_uwb{suffix}.yaml'))
        cp=resolve_path(cfg['eval']['checkpoint']);payload=torch.load(cp,map_location='cpu',weights_only=False)
        model=PosClassifier(n_input=25,n_hidden=cfg['model']['n_hidden'],n_lstm_layers=cfg['model']['n_lstm_layers'],bidirectional=cfg['model']['bidirectional'],dropout=0)
        model.load_state_dict(payload['model']);model.eval()
        norm=load_norm_stats(resolve_path(cfg['data']['out_dir'])/'norm_stats.pt')
        mean=norm['mean'].reshape(1,1,-1);std=norm['std'].clamp_min(1e-6).reshape(1,1,-1)
        def infer(x):
            preds=[];prob=[]
            with torch.inference_mode():
                for batch in x.split(128):
                    w,p=model((batch-mean)/std)
                    preds.extend((2*w.argmax(-1)+p.argmax(-1)).tolist());prob.extend(p.softmax(-1)[:,1].tolist())
            return np.array(preds),np.array(prob)
        baseline,bprob=infer(xb)
        assert np.array_equal(baseline,ledgers[seed].uwb_prediction.map(CODE).to_numpy()),'Baseline mismatch'
        provenance.append(dict(seed=seed,checkpoint=str(cp),sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),epoch=int(payload['epoch']),baseline_mismatches=0))
        def record(name,ids,x,donor=''):
            pred,prob=infer(x)
            for j,i in enumerate(ids):
                details.append(dict(seed=seed,clip=ledger.clip_path.iloc[i],start_frame=int(ledger.start_frame.iloc[i]),condition=name,donor=donor,true=int(truth[i]),baseline=int(baseline[i]),prediction=int(pred[j]),p_right=float(prob[j]),imu_state=int(ledgers[seed].imu_state.iloc[i]),uwb_state=int(ledgers[seed].uwb_state.iloc[i])))
            return pred,prob
        record('baseline',np.arange(len(ledger)),xb)
        record('matched_clip_uwb_mean_shift',matched_ids,transformed)
        for rel in CASES:
            ids=np.where(ledger.clip_path.to_numpy()==rel)[0];x=xb[ids]
            ref=float(p1[p1['clip'].isin(match[rel])].uwb_mean.mean())
            z=x.clone();z[:,:,24]=x[:,:,24].mean(dim=1,keepdim=True);record('uwb_own_window_constant',ids,z)
            z=x.clone();z[:,:,24]=ref;record('uwb_train_true_constant',ids,z)
            z=x.clone();z[:,:,24]=torch.flip(x[:,:,24],[1]);record('uwb_time_reverse',ids,z)
            distances=np.linspace(.1,1.3,13)
            for distance in distances:
                z=x.clone();z[:,:,24]=float(distance)
                pred,prob=infer(z)
                reg=(ledgers[seed].iloc[ids].imu_state.to_numpy()==0)&(ledgers[seed].iloc[ids].uwb_state.to_numpy()==1)
                sweep.append(dict(seed=seed,clip=rel,distance_m=float(distance),phone_acc=float((pred%2==truth[ids]%2).mean()),joint_acc=float((pred==truth[ids]).mean()),p_right=float(prob.mean()),regression_phone_fixed=float((pred[reg]%2==truth[ids][reg]%2).mean()) if reg.any() else np.nan))
            for donor in match[rel]:
                _,dx=windows['p01',donor]
                # Map window order to donor's temporal position, not claimed to align action phase.
                take=np.rint(np.linspace(0,len(dx)-1,len(ids))).astype(int);donorx=dx[take]
                for name,sl in [('phone_acc',slice(12,15)),('phone_ori',slice(15,24)),('phone_imu',slice(12,24)),('watch_acc',slice(0,3)),('watch_ori',slice(3,12)),('watch_imu',slice(0,12)),('all_imu',slice(0,24)),('uwb',slice(24,25)),('all_inputs',slice(0,25))]:
                    z=x.clone();z[:,:,sl]=donorx[:,:,sl];record('donor_'+name,ids,z,donor)
        save(out,'intervention_predictions',details);save(out,'uwb_sweep',sweep)
        print('completed frozen seed',seed,flush=True)
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))
    d=pd.DataFrame(details)
    for (seed,rel,condition,donor),g in d.groupby(['seed','clip','condition','donor'],dropna=False):
        pred=g.prediction.to_numpy();target=g.true.to_numpy();reg=(g.imu_state==0)&(g.uwb_state==1)
        summary.append(dict(seed=seed,clip=rel,condition=condition,donor=donor,n=len(g),phone_acc=float((pred%2==target%2).mean()),watch_acc=float((pred//2==target//2).mean()),joint_acc=float((pred==target).mean()),p_right=float(g.p_right.mean()),regression_n=int(reg.sum()),regression_fully_fixed=int((reg&(g.prediction==g.true)).sum())))
    save(out,'intervention_summary',summary)
    print('finished',out,flush=True)

if __name__=='__main__':main()
