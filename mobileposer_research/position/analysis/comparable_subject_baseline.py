"""Audit frozen splits and compare existing predictions on common support."""
from __future__ import annotations
import argparse
import hashlib
import json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip, build_live_index

LOGS = 'experiments/week3_pos_rsb/pos_cls+uwb/outputs/logs'
COMBOS = ['LW+LP', 'LW+RP', 'RW+LP', 'RW+RP']
STATES = ['correct', 'phone_only', 'watch_only', 'mirror']
KEYS = ['action', 'combo', 'phone_facing']

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(out, name, frame):
    frame.to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig')

def load_predictions():
    v = pd.read_csv(resolve_path(f'{LOGS}/multiseed_real/regression_overlap/all_windows.csv'))
    frames = []
    for seed in (42, 43, 44):
        a = v[['clip','start_frame','action','true_combo','phone_facing',f'imu_seed{seed}',f'uwb_seed{seed}']].rename(
            columns={'clip':'clip_path','true_combo':'combo',f'imu_seed{seed}':'imu_prediction',f'uwb_seed{seed}':'uwb_prediction'})
        a['subject'] = 'p01_val'; a['seed'] = seed
        b = pd.read_csv(resolve_path(f'{LOGS}/p02_test/window_predictions_seed{seed}.csv'))
        b['subject'] = 'p02'
        frames.extend([a,b])
    d = pd.concat(frames, ignore_index=True)
    code = dict(zip(COMBOS,range(4)))
    truth = d.combo.map(code).to_numpy(dtype=int)
    for mode in ('imu','uwb'):
        state = truth ^ d[f'{mode}_prediction'].map(code).to_numpy(dtype=int)
        existing=d[f'{mode}_state'] if f'{mode}_state' in d else pd.Series(np.nan,index=d.index)
        ok=existing.notna()
        assert np.array_equal(existing[ok].to_numpy(dtype=int),state[ok])
        d[f'{mode}_state']=state
    assert not d.duplicated(['subject','seed','clip_path','start_frame']).any()
    for subject,n in [('p01_val',2535),('p02',2959)]:
        identities=[]
        for seed in (42,43,44):
            g=d[(d.subject==subject)&(d.seed==seed)]
            assert len(g)==n
            identities.append(set(zip(g.clip_path,g.start_frame)))
        assert identities[0]==identities[1]==identities[2]
    return d

def audit(d, out):
    mp=resolve_path('registry/splits/p01_g12_train_g3_val.json')
    m=json.loads(mp.read_text()); ip=resolve_path(m['source_index'])
    pack=torch.load(ip,map_location='cpu',weights_only=False)
    assert sha(ip)==m['source_index_sha256']
    assert pack['clip_dirs']==m['clip_order']
    train=set(m['train_clips']); val=set(m['val_clips'])
    assert not train & val
    expected={s:set((pack['clip_dirs'][i],int(t)) for i,t in pack[s+'_index'].tolist()) for s in ('train','val')}
    for s,n in [('train',4975),('val',2535)]:
        assert len(expected[s])==len(pack[s+'_index'])==n
    assert not expected['train'] & expected['val']
    actual={'train':set(),'val':set(),'p02':set()}
    hashes=defaultdict(list); rows=[]; errors=[]
    roots={'p01':resolve_path(m['source_root']),'p02':resolve_path('data/raw/real_uwb/p02/test_p02')}
    p02=d[(d.subject=='p02')&(d.seed==42)]
    for subject,rels in [('p01',m['clip_order']),('p02',sorted(p02.clip_path.unique()))]:
        for rel in rels:
            p=roots[subject]/rel
            c=load_live_clip(p)
            lab=torch.load(p/'labels.pt',map_location='cpu',weights_only=False)
            split=('train' if rel in train else 'val' if rel in val else 'excluded') if subject=='p01' else 'p02'
            combo=COMBOS[2*int(c['y_watch'])+int(c['y_phone'])]
            assert combo==rel.split('/')[1].upper().replace('_','+')
            assert c['action']==rel.split('/')[0]
            assert c['phone_facing']=='_'.join(rel.split('/')[-1].split('_')[1:])
            group=int(rel.split('/')[-1].split('_')[0][1:])
            if subject=='p01' and split!='excluded':
                assert group in m[split+'_groups']
            idx,_,_=build_live_index([c],90,15)
            if split in actual:actual[split].update((rel,int(s)) for _,s in idx.tolist())
            h=hashlib.sha256()
            for k in ('acceleration','orientation','motion_valid','uwb_distance_m','uwb_valid'):
                a=lab[k].detach().cpu().contiguous().numpy()
                h.update(k.encode()); h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
            digest=h.hexdigest(); hashes[digest].append((subject,split,rel))
            rows.append(dict(subject=subject,split=split,clip_path=rel,group=group,windows=len(idx),signal_sha256=digest,labels_sha256=sha(p/'labels.pt')))
    assert actual['train']==expected['train']
    assert actual['val']==expected['val']
    pv=d[(d.subject=='p01_val')&(d.seed==42)]
    assert actual['val']==set(zip(pv.clip_path,pv.start_frame))
    assert actual['p02']==set(zip(p02.clip_path,p02.start_frame))
    duplicates=[v for v in hashes.values() if len(v)>1]
    sources={str(mp.relative_to(resolve_path('.'))):sha(mp),m['source_index']:sha(ip)}
    for p in [resolve_path(f'{LOGS}/multiseed_real/regression_overlap/all_windows.csv')]+[resolve_path(f'{LOGS}/p02_test/window_predictions_seed{s}.csv') for s in (42,43,44)]:
        sources[str(p.relative_to(resolve_path('.')))]=sha(p)
    result=dict(train_clips=len(train),val_clips=len(val),p02_clips=p02.clip_path.nunique(),
                train_windows=len(actual['train']),val_windows=len(actual['val']),p02_windows=len(actual['p02']),
                split_clip_overlap=0,split_window_overlap=0,raw_index_matches=True,all_seed_window_identity_matches=True,
                duplicate_signal_recordings=duplicates,sources_sha256=sources,
                limitation='Exact full-recording duplicate checks cannot exclude cropped/near duplicates or shared continuous recording origins without capture provenance.')
    save(out,'recording_audit',pd.DataFrame(rows))
    (out/'audit.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    return result

def evaluate(g, scope, weighting):
    weights=np.ones(len(g)) if weighting=='window' else 1/g.groupby(KEYS).clip_path.transform('size').to_numpy()
    weights=weights/weights.sum()
    result=dict(scope=scope,weighting=weighting,subject=g.subject.iloc[0],seed=int(g.seed.iloc[0]),
                windows=len(g),clips=g.clip_path.nunique(),actions=g.action.nunique(),conditions=len(g[KEYS].drop_duplicates()))
    for mode in ('imu','uwb'):
        s=g[f'{mode}_state'].to_numpy(dtype=int)
        for key,b in [('joint',s==0),('phone',(s&1)==0),('watch',(s&2)==0),('relation',(s==0)|(s==3))]:
            result[f'{mode}_{key}']=float(np.sum(weights*b))
    a=g.imu_state.to_numpy(dtype=int);b=g.uwb_state.to_numpy(dtype=int)
    result['net_joint_gain']=result['uwb_joint']-result['imu_joint']
    for label,base,target in [('regression',a==0,b!=0),('phone_regression',a==0,b==1),('phone_repair',a==1,b==0),('watch_repair',a==2,b==0),('mirror_repair',a==3,b==0)]:
        denom=weights[base].sum()
        result[label+'_rate']=float(weights[base&target].sum()/denom) if denom else np.nan
        result[label+'_n']=int((base&target).sum());result[label+'_denom']=int(base.sum())
        result[label+'_clips']=g.loc[base&target,'clip_path'].nunique()
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',required=True);args=parser.parse_args()
    out=resolve_path(args.output_dir);out.mkdir(parents=True,exist_ok=False)
    d=load_predictions();a=audit(d,out)
    train=pd.read_csv(resolve_path('runs/position/cross_subject_diagnostics_s42_20261101_v2/clip_uwb_statistics.csv'))
    train=train[train.split=='p01_train']
    actions=set(train.action)&set(d[d.subject=='p01_val'].action)&set(d[d.subject=='p02'].action)
    sets=[set(map(tuple,z[KEYS].to_numpy())) for z in (train,d[d.subject=='p01_val'],d[d.subject=='p02'])]
    conditions=set.intersection(*sets)
    scopes={'all':d,'common_actions':d[d.action.isin(actions)],'matched_conditions':d[[tuple(x) in conditions for x in d[KEYS].to_numpy()]]}
    coverage=[]
    for c in sorted(set.union(*sets)):
        coverage.append(dict(zip(KEYS,c))|dict(p01_train=c in sets[0],p01_val=c in sets[1],p02=c in sets[2],matched=c in conditions))
    save(out,'condition_coverage',pd.DataFrame(coverage))
    metrics=[];trans=[]
    for scope,frame in scopes.items():
        for (_,seed),g in frame.groupby(['subject','seed']):
            for weighting in ('window','condition_equal'):
                metrics.append(evaluate(g,scope,weighting))
            for i in range(4):
                base=g[g.imu_state==i]
                for j in range(4):
                    t=base[base.uwb_state==j]
                    trans.append(dict(scope=scope,subject=g.subject.iloc[0],seed=seed,from_state=STATES[i],to_state=STATES[j],count=len(t),denominator=len(base),rate=len(t)/len(base) if len(base) else np.nan,clips=t.clip_path.nunique(),denominator_clips=base.clip_path.nunique()))
    met=pd.DataFrame(metrics);save(out,'metrics',met);save(out,'transitions',pd.DataFrame(trans))
    detail=[]
    for (subject,seed,*_),g in d.groupby(['subject','seed']+KEYS):
        detail.append(evaluate(g,'per_condition','window')|dict(zip(KEYS,g[KEYS].iloc[0])))
    save(out,'per_condition',pd.DataFrame(detail))
    detail=[]
    for (subject,seed,action),g in d.groupby(['subject','seed','action']):
        detail.append(evaluate(g,'per_action','window')|dict(action=action))
    save(out,'per_action',pd.DataFrame(detail))
    extra=d[(d.subject=='p02')&~d.action.isin(actions)]
    save(out,'novel_actions',pd.DataFrame([evaluate(g,'novel_actions','window') for _,g in extra.groupby('seed')]))
    labels=['All / window','Common actions / window','Matched / window','Matched / condition equal']
    pairs=[('all','window'),('common_actions','window'),('matched_conditions','window'),('matched_conditions','condition_equal')]
    fig,axs=plt.subplots(1,3,figsize=(15,4.5),sharey=True)
    for ax,seed in zip(axs,(42,43,44)):
        for subject,mode,color,ls in [('p01_val','imu','#888888','--'),('p01_val','uwb','#4278b0','--'),('p02','imu','#888888','-'),('p02','uwb','#4278b0','-')]:
            vals=[100*met[(met.seed==seed)&(met.subject==subject)&(met.scope==s)&(met.weighting==w)][mode+'_joint'].iloc[0] for s,w in pairs]
            ax.plot(range(4),vals,marker='o',color=color,ls=ls,label=subject+' '+mode)
        ax.set_xticks(range(4),labels,rotation=25,ha='right');ax.set_title(f'seed {seed}');ax.set_ylim(0,100);ax.grid(alpha=.2)
    axs[0].set_ylabel('Joint accuracy (%)');axs[-1].legend(fontsize=8);fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'01_comparable_accuracy.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,seed in zip(axs,(42,43,44)):
        q=met[(met.seed==seed)&(met.scope=='matched_conditions')&(met.weighting=='condition_equal')].set_index('subject')
        x=np.arange(4)
        for i,(subject,mode,color) in enumerate([('p01_val','imu','#bbc4ce'),('p01_val','uwb','#558bb8'),('p02','imu','#d8b9a3'),('p02','uwb','#dd8240')]):
            ax.bar(x+(i-1.5)*.18,[100*q.loc[subject,mode+'_'+k] for k in ('watch','phone','relation','joint')],.18,label=subject+' '+mode,color=color)
        ax.set_xticks(x,['Watch','Phone','Relation*','Joint']);ax.set_title(f'seed {seed}');ax.set_ylim(0,100)
    axs[0].set_ylabel('Accuracy (%)');axs[-1].legend(fontsize=7);fig.suptitle('Matched conditions, equal condition weights; *relation inferred from two heads')
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'02_modality_metrics.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,seed in zip(axs,(42,43,44)):
        q=met[(met.seed==seed)&(met.scope=='matched_conditions')&(met.weighting=='window')].set_index('subject')
        for i,sub in enumerate(['p01_val','p02']):
            ax.bar(np.arange(4)+(i-.5)*.35,[100*q.loc[sub,k+'_rate'] for k in ['phone_repair','watch_repair','mirror_repair','regression']],.35,label=sub)
        ax.set_xticks(range(4),['Phone repair','Watch repair','Mirror repair','Regression'],rotation=25,ha='right');ax.set_title(f'seed {seed}');ax.set_ylim(0,100)
    axs[0].set_ylabel('Conditional rate (%)');axs[-1].legend();fig.suptitle('Matched conditions; repairs end with both devices correct; regression = any error')
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'03_transitions.{ext}',dpi=180)
    plt.close(fig)
    print(json.dumps(a,ensure_ascii=False,indent=2));print(met[['scope','weighting','subject','seed','windows','conditions','imu_joint','uwb_joint']].to_string(index=False))

if __name__=='__main__':main()
