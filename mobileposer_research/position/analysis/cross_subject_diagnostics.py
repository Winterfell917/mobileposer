"""Frozen-ledger stratification, capture audit, and matched UWB diagnostics."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import load_live_clip, LiveRmsPosDataset, build_live_index
from mobileposer_research.position.evaluate_real import audit_clip
from mobileposer_research.position.models import PosClassifier

LOGS = 'experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs'
COMBOS = ['LW+LP', 'LW+RP', 'RW+LP', 'RW+RP']
TRANS = {'regression': (0,1), 'recovery': (1,0), 'persistent': (1,1), 'mirror_to_phone': (3,1), 'retained': (0,0)}

def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')

def csv(out, name, df):
    df.to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig')

def stratify(df):
    rows = []
    dimensions = [('phone_side',), ('watch_side',), ('action',), ('phone_facing',), ('clip_path',),
                  ('combo',), ('action','phone_facing','combo')]
    for dims in dimensions:
        for key, g in df.groupby(list(dims)):
            key = key if isinstance(key, tuple) else (key,)
            for name, (a,b) in TRANS.items():
                base = g[g.imu_state == a]
                target = base[base.uwb_state == b]
                rows.append(dict(dimension='+'.join(dims), condition='|'.join(map(str,key)), transition=name,
                    count=len(target), denominator=len(base), rate_pct=100*len(target)/len(base) if len(base) else np.nan,
                    n_clips=target.clip_path.nunique(), denominator_clips=base.clip_path.nunique(),
                    n_windows=len(g), all_clips=g.clip_path.nunique()))
    return pd.DataFrame(rows)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-dir', default='runs/position/cross_subject_diagnostics_s42_20261101_v2')
    args=parser.parse_args()
    out=resolve_path(args.output_dir); out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    manifest=json.loads(resolve_path('registry/splits/p01_g12_train_g3_val.json').read_text())
    frames=[]; sources={}
    for seed in (42,43,44):
        path=resolve_path(f'{LOGS}/p02_test/window_predictions_seed{seed}.csv')
        d=pd.read_csv(path); assert not d.duplicated(['clip_path','start_frame']).any()
        assert len(d)==2959
        d['phone_side']=d.combo.str.split('+').str[1]; d['watch_side']=d.combo.str.split('+').str[0]
        for mode in ('imu','uwb'):
            code=d[mode+'_prediction'].map(dict(zip(COMBOS,range(4)))).to_numpy() ^ d.combo.map(dict(zip(COMBOS,range(4)))).to_numpy()
            assert np.array_equal(code,d[mode+'_state'])
        frames.append(d); sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    ledger=frames[0].copy()
    assert [int(((ledger.imu_state==a)&(ledger.uwb_state==b)).sum()) for a,b in list(TRANS.values())[:4]]==[163,371,607,193]
    for seed,d in zip((42,43,44),frames):
        assert set(zip(d.clip_path,d.start_frame))==set(zip(ledger.clip_path,ledger.start_frame))
        csv(out,f'stratified_seed{seed}',stratify(d))
    roots={'p01':resolve_path(manifest['source_root']), 'p02':resolve_path('data/raw/real_uwb/p02/test_p02')}
    paths={'p01':manifest['clip_order'], 'p02':sorted(ledger.clip_path.unique())}
    train=set(manifest['train_clips']); clips={}; audits=[]; stats=[]; windows=[]; native_rows=[]
    for subject in ('p01','p02'):
        for rel in paths[subject]:
            path=roots[subject]/rel; c=load_live_clip(path); clips[subject,rel]=c
            lab=torch.load(path/'labels.pt',map_location='cpu',weights_only=False)
            meta=json.loads((path/'meta.json').read_text()); quality=json.loads((path/'quality.json').read_text())
            audit=audit_clip(path); audit.update(subject=subject,clip_path=rel)
            combo=COMBOS[2*c['y_watch']+c['y_phone']]
            expected=rel.split('/')[1].upper().replace('_','+')
            checks={'directory_label':combo==expected,
                'meta_slots':list(meta['model_slots'][k] for k in lab['devices'])==list(lab['model_slots']),
                'watch_label':meta.get('watch','').upper()==combo.split('+')[0],
                'pocket_label':meta.get('phone_pocket','').upper()==combo.split('+')[1],
                'facing_label':meta.get('phone_facing')==lab.get('phone_facing')==('_'.join(rel.split('/')[-1].split('_')[1:])),
                'action_label':meta.get('action')==lab.get('action')==rel.split('/')[0]}
            audit['label_checks']=checks; audits.append(audit)
            device=list(lab['devices']); wi=device.index('apple_watch'); pi=device.index('iphone')
            raw=lab['uwb_distance_m'].numpy(); valid=lab['uwb_valid'].numpy().astype(bool)&np.isfinite(raw)
            selected_valid=valid[:,pi]|valid[:,wi]
            values=c['uwb'].numpy()[selected_valid]
            if not len(values): values=np.array([np.nan])
            split='p02' if subject=='p02' else ('p01_train' if rel in train else 'p01_val')
            base=dict(subject=subject,split=split,clip_path=rel,action=c['action'],combo=combo,phone_facing=c['phone_facing'])
            native_t=lab['uwb_native_timestamp_s'].numpy(); native_d=lab['uwb_native_distance_m'].numpy(); native_s=np.asarray(lab['uwb_native_source'],dtype=str)
            for source in ('iphone','apple_watch'):
                choose=native_s==source; times=np.sort(np.unique(native_t[choose & np.isfinite(native_t)])); gaps=np.diff(times)
                nd=native_d[choose]; ok=np.isfinite(nd)&(nd>0)
                native_rows.append({**base,'source':source,'n_samples':len(nd),'valid_ratio':float(ok.mean()) if len(nd) else np.nan,
                    'interval_median_s':float(np.median(gaps)) if len(gaps) else np.nan,'interval_p95_s':float(np.quantile(gaps,.95)) if len(gaps) else np.nan,
                    'interval_max_s':float(gaps.max()) if len(gaps) else np.nan})
            offsets=meta.get('offline_import',{}).get('time_offset_resolution',{})
            stats.append({**base,'uwb_mean':float(np.mean(values)), 'uwb_median':float(np.median(values)),
                'uwb_std':float(np.std(values)), 'uwb_p05':float(np.quantile(values,.05)), 'uwb_p95':float(np.quantile(values,.95)),
                'selected_valid_ratio':float(selected_valid.mean()),'phone_valid_ratio':float(valid[:,pi].mean()),
                'watch_valid_ratio':float(valid[:,wi].mean()), 'fallback_frames':int((~valid[:,pi]&valid[:,wi]).sum()),
                'nonpositive_valid':int((valid&(raw<=0)).sum()), 'motion_valid_ratio':float(lab['motion_valid'].all(-1).float().mean()),
                'offset_mad_s':offsets.get('live_udp_estimate',{}).get('median_absolute_deviation_s'),
                'sanitized_frames':meta.get('export_audit',{}).get('sanitized_originally_valid_uwb_frames',quality.get('export_audit',{}).get('sanitized_originally_valid_uwb_frames',0)),
                'schema':c['schema_version'], 'feature_schema':c['feature_schema'],
                'orientation_convention':meta.get('convention',{}).get('orientation'),
                'uwb_convention':meta.get('convention',{}).get('uwb'),
                'facing_convention':meta.get('convention',{}).get('phone_facing')})
            idx,_,_=build_live_index([c],90,15)
            for _,s in idx.tolist():
                v=c['uwb'][s:s+90].numpy()
                windows.append({**base,'start_frame':s,'uwb_mean':float(v.mean()),'uwb_median':float(np.median(v)),
                    'uwb_std':float(v.std()),'uwb_p05':float(np.quantile(v,.05)), 'uwb_p95':float(np.quantile(v,.95))})
        print('Loaded/audited',subject,len(paths[subject]),flush=True)
    cs=pd.DataFrame(stats); ws=pd.DataFrame(windows); ns=pd.DataFrame(native_rows)
    csv(out,'clip_uwb_statistics',cs); csv(out,'window_uwb_statistics',ws); csv(out,'native_uwb_quality',ns)
    dump(out/'capture_audit.json',audits)
    # Check exact inclusion against both frozen p01 index and p02 prediction identities.
    pack=torch.load(resolve_path(f'{LOGS}/../data/real_uwb/real_uwb_index.pt'),map_location='cpu',weights_only=False)
    for split,indexkey in [('p01_train','train_index'),('p01_val','val_index')]:
        expected={(pack['clip_dirs'][i],s) for i,s in pack[indexkey].tolist()}
        actual=set(zip(ws[ws.split==split].clip_path,ws[ws.split==split].start_frame)); assert expected==actual
    pws=ws[ws.split=='p02']; assert set(zip(pws.clip_path,pws.start_frame))==set(zip(ledger.clip_path,ledger.start_frame))
    ledger=ledger.merge(pws[['clip_path','start_frame','uwb_mean','uwb_median','uwb_std']],on=['clip_path','start_frame'],validate='one_to_one')
    # Frozen models: expose probabilities, never refit normalization.
    pclips=[clips['p02',r] for r in paths['p02']]; ids={r:i for i,r in enumerate(paths['p02'])}
    index=torch.tensor([(ids[r.clip_path],int(r.start_frame)) for r in ledger.itertuples()])
    infer={}
    for mode in ('imu','uwb'):
        cfg=load_config(resolve_path(f'configs/position/real_{mode}.yaml')); norm=load_norm_stats(resolve_path(cfg['data']['out_dir'])/'norm_stats.pt')
        cp=resolve_path(cfg['eval']['checkpoint']); payload=torch.load(cp,map_location='cpu',weights_only=False)
        model=PosClassifier(n_input=cfg['data']['input_dim'],n_hidden=cfg['model']['n_hidden'],n_lstm_layers=cfg['model']['n_lstm_layers'],bidirectional=cfg['model']['bidirectional'],dropout=0)
        model.load_state_dict(payload['model']); model.eval()
        ds=LiveRmsPosDataset(pclips,index,window_len=90,acc_scale=cfg['data']['acc_scale'],mean=norm['mean'],std=norm['std'],use_uwb=cfg['data']['use_uwb'])
        probabilities=[]; predictions=[]
        with torch.inference_mode():
            for x,_,_ in DataLoader(ds,batch_size=128,shuffle=False):
                w,p=model(x); probabilities.extend(p.softmax(-1)[:,1].tolist());predictions.extend((2*w.argmax(-1)+p.argmax(-1)).tolist())
        ledger[mode+'_p_right']=probabilities
        mismatches=int(np.sum(np.array(predictions)!=ledger[mode+'_prediction'].map(dict(zip(COMBOS,range(4)))).to_numpy()))
        infer[mode]={'checkpoint':str(cp),'sha256':hashlib.sha256(cp.read_bytes()).hexdigest(),'epoch':int(payload['epoch']),'prediction_mismatches':mismatches}
        assert mismatches==0, f'probability inference differs from saved {mode} predictions: {mismatches}'
        print('Probability inference agrees:',mode,flush=True)
    # Clip-balanced training references, matched action+facing+combo. No p02 fitting.
    keys=['action','phone_facing','combo']; refs=cs[(cs.split=='p01_train')&cs.uwb_mean.notna()].groupby(keys).agg(ref_mean=('uwb_mean','mean'), ref_clips=('clip_path','size')).reset_index()
    matched=cs[cs.split=='p02'].merge(refs,on=keys,how='left',validate='many_to_one')
    matched['shift_m']=matched.uwb_mean-matched.ref_mean
    csv(out,'matched_clip_shifts',matched)
    ledger=ledger.merge(refs,on=keys,how='left',validate='many_to_one')
    other=refs.rename(columns={'combo':'flipped_combo','ref_mean':'opposite_mean','ref_clips':'opposite_clips'})
    ledger['flipped_combo']=ledger.combo.map({c:COMBOS[i^1] for i,c in enumerate(COMBOS)})
    ledger=ledger.merge(other,on=['action','phone_facing','flipped_combo'],how='left',validate='many_to_one')
    ledger['distance_true_m']=abs(ledger.uwb_mean-ledger.ref_mean)
    ledger['distance_opposite_m']=abs(ledger.uwb_mean-ledger.opposite_mean)
    ledger['opposite_margin_m']=ledger.distance_true_m-ledger.distance_opposite_m
    csv(out,'p02_windows_enriched_seed42',ledger)
    associations=[]
    for name,(a,b) in TRANS.items():
        for combo in COMBOS:
            g=ledger[(ledger.imu_state==a)&(ledger.uwb_state==b)&(ledger.combo==combo)]
            valid=g.dropna(subset=['distance_true_m','distance_opposite_m'])
            perclip=valid.groupby('clip_path')[['distance_true_m','opposite_margin_m']].mean()
            associations.append(dict(transition=name,combo=combo,n_windows=len(g),n_matched=len(valid),n_clips=g.clip_path.nunique(),
                mean_distance_true_m=valid.distance_true_m.mean(),clip_equal_distance_true_m=perclip.distance_true_m.mean(),
                opposite_closer_pct=100*(valid.opposite_margin_m>0).mean(),clip_equal_margin_m=perclip.opposite_margin_m.mean()))
    csv(out,'transition_distance_association',pd.DataFrame(associations))
    # Same-condition retained vs regressed comparison; missing comparator is explicit.
    contrasts=[]
    for key,g in ledger.groupby(keys):
        a=g[(g.imu_state==0)&(g.uwb_state==1)].dropna(subset=['distance_true_m'])
        b=g[(g.imu_state==0)&(g.uwb_state==0)].dropna(subset=['distance_true_m'])
        contrasts.append(dict(zip(keys,key))|dict(regressed=len(a),retained=len(b),n_clips=g.clip_path.nunique(),
            distance_regressed=a.distance_true_m.mean(),distance_retained=b.distance_true_m.mean(),
            difference_m=a.distance_true_m.mean()-b.distance_true_m.mean(),
            margin_regressed=a.opposite_margin_m.mean(),margin_retained=b.opposite_margin_m.mean()))
    csv(out,'matched_regression_retention',pd.DataFrame(contrasts))
    plt.rcParams.update({'font.size':10,'svg.fonttype':'none'})
    def savefig(name):
        plt.savefig(out/(name+'.png'),dpi=160,bbox_inches='tight');plt.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close()
    fig,axs=plt.subplots(1,4,figsize=(16,4),sharey=True)
    for ax,combo in zip(axs,COMBOS):
        groups=[cs[(cs.combo==combo)&(cs.split==s)].uwb_mean.dropna() for s in ('p01_train','p01_val','p02')]
        ax.boxplot(groups,labels=['p01 train','p01 val','p02']);
        for i,g in enumerate(groups): ax.scatter(np.full(len(g),i+1),g,s=9,alpha=.5)
        ax.set_title(combo); ax.set_ylabel('Clip mean UWB (m)');ax.tick_params(axis='x',rotation=25)
    fig.suptitle('One point per recording (equal clip weight)');fig.tight_layout();savefig('uwb_overall')
    fig,axs=plt.subplots(2,2,figsize=(14,10))
    for ax,combo in zip(axs.flat,COMBOS):
        g=matched[(matched.combo==combo)&matched.ref_mean.notna()].sort_values(['action','phone_facing'])
        labels=g.action+' / '+g.phone_facing; x=np.arange(len(g))
        ax.plot(x,g.ref_mean,'o-',label='p01 train clip mean');ax.plot(x,g.uwb_mean,'o-',label='p02 clip mean')
        ax.set_xticks(x,labels,rotation=90,fontsize=7);ax.set_ylabel('UWB (m)');ax.set_title(combo);ax.legend(fontsize=8)
    fig.tight_layout();savefig('uwb_matched_conditions')
    st=stratify(ledger); top=st[(st.dimension=='clip_path')&(st.transition=='regression')].sort_values('count',ascending=False)
    # Up to four regression clips: prefer within-clip recovery (all conditions identical), then highest count.
    counts=ledger.groupby('clip_path').apply(lambda g:pd.Series({k:int(((g.imu_state==a)&(g.uwb_state==b)).sum()) for k,(a,b) in TRANS.items()}))
    paired=counts[(counts.regression>0)&(counts.recovery>0)].sort_values('regression',ascending=False).head(2).index.tolist()
    selected=list(dict.fromkeys(paired+top[top['count']>0].condition.head(2).tolist()+counts.sort_values('recovery',ascending=False).head(1).index.tolist()))
    examples=[]
    for i,rel in enumerate(selected):
        g=ledger[ledger.clip_path==rel].sort_values('start_frame'); c=clips['p02',rel]; t=(g.start_frame+45)/30
        fig,axs=plt.subplots(4,1,figsize=(12,9),sharex=True)
        for head,title in [('phone','Phone side'),('watch','Watch side')]:
            ax=axs[0 if head=='phone' else 1]; bit=1 if head=='phone' else 0
            truth=int(g.combo.iloc[0].split('+')[bit].startswith('R'));ax.axhline(truth,color='black',linestyle=':',label='GT')
            for mode,color in [('imu','#777777'),('uwb','#5654db')]:
                y=g[mode+'_prediction'].str.split('+').str[bit].str.startswith('R').astype(int)
                ax.step(t,y,where='mid',label=mode,color=color,alpha=.8)
            ax.set_yticks([0,1],['L','R']);ax.set_ylabel(title);ax.legend(loc='upper right',ncol=3)
        for mode,color in [('imu','#777777'),('uwb','#5654db')]:axs[2].plot(t,g[mode+'_p_right'],label=mode,color=color)
        axs[2].axhline(.5,color='black',linestyle=':');axs[2].set_ylabel('P(phone=R)');axs[2].set_ylim(-.05,1.05)
        d=c['uwb'].numpy().copy();d[~c['valid'].numpy()]=np.nan
        axs[3].plot(np.arange(len(d))/30,d,label='30 Hz held UWB',color='teal');axs[3].set_ylabel('UWB (m)')
        if g.ref_mean.notna().any():axs[3].axhline(g.ref_mean.iloc[0],label='Matched p01 train GT mean',color='green',linestyle='--')
        if g.opposite_mean.notna().any():axs[3].axhline(g.opposite_mean.iloc[0],label='Matched phone-flipped mean',color='red',linestyle='--')
        axs[3].legend(fontsize=8);axs[3].set_xlabel('Seconds from action start; predictions placed at 3 s window center')
        fig.suptitle(rel);fig.tight_layout();name=f'timeline_{i+1}';savefig(name)
        examples.append(dict(clip_path=rel,figure=name+'.png',**counts.loc[rel].astype(int).to_dict()))
    errors=[(r['subject'],r['clip_path'],e) for r in audits for e in r['errors']]
    labels_bad=[(r['subject'],r['clip_path'],k) for r in audits for k,v in r['label_checks'].items() if not v]
    summary={'sources_sha256':sources,'probability_inference':infer,'n_clips':cs.groupby('split').size().to_dict(),
        'n_windows':ws.groupby('split').size().to_dict(),'audit_errors':errors,'label_mismatches':labels_bad,
        'audit_warnings':dict(Counter(w for r in audits for w in r['warnings'])),
        'matched_p02_clips':int(matched.ref_mean.notna().sum()),'unmatched_p02_clips':matched[matched.ref_mean.isna()].clip_path.tolist(),
        'examples':examples}
    dump(out/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
