"""Additional distribution and selected-channel checks for diagnostic artifacts."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.analysis.cross_subject_diagnostics import csv, dump, TRANS, COMBOS

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',default='runs/position/cross_subject_diagnostics_s42_20261101_v2')
    out=resolve_path(parser.parse_args().output_dir)
    assert not (out/'additional_checks.json').exists(), 'Do not overwrite analysis'
    cs=pd.read_csv(out/'clip_uwb_statistics.csv');ws=pd.read_csv(out/'window_uwb_statistics.csv')
    ledger=pd.read_csv(out/'p02_windows_enriched_seed42.csv')
    quality=[]
    for row in cs.itertuples():
        root='data/raw/real_uwb/p01' if row.subject=='p01' else 'data/raw/real_uwb/p02/test_p02'
        lab=torch.load(resolve_path(root)/row.clip_path/'labels.pt',weights_only=False,map_location='cpu')
        raw=lab['uwb_distance_m'].numpy();v=lab['uwb_valid'].numpy().astype(bool)&np.isfinite(raw)
        p=list(lab['devices']).index('iphone');w=list(lab['devices']).index('apple_watch')
        values=np.where(v[:,p],raw[:,p],raw[:,w]);valid=v[:,p]|v[:,w]
        bad=valid&(values<=0);covered=np.zeros(len(bad),bool)
        g=ws[(ws.subject==row.subject)&(ws.clip_path==row.clip_path)]
        nbad=0
        for start in g.start_frame:
            covered[start:start+90]=True;nbad+=int(bad[start:start+90].any())
        quality.append(dict(split=row.split,clip_path=row.clip_path,selected_nonpositive_frames=int(bad.sum()),
            used_nonpositive_frames=int((bad&covered).sum()),affected_windows=nbad,n_windows=len(g),
            positive_only_mean_m=float(values[valid&(values>0)].mean()) if (valid&(values>0)).any() else np.nan,
            current_mean_m=row.uwb_mean))
    q=pd.DataFrame(quality);csv(out,'selected_nonpositive_audit',q)
    keys=['action','phone_facing','combo']
    references={}
    for key,g in ws[ws.split=='p01_train'].groupby(keys):
        # Each training clip contributes equal total mass, despite different valid window counts.
        weights=1/g.groupby('clip_path').clip_path.transform('size').to_numpy()
        order=np.argsort(g.uwb_mean.to_numpy());x=g.uwb_mean.to_numpy()[order];weights=weights[order];cdf=np.cumsum(weights)/weights.sum()
        references[key]=(x,weights/weights.sum(),np.interp([.05,.95],cdf,x))
    values=[]
    for r in ledger.itertuples():
        ref=references.get((r.action,r.phone_facing,r.combo))
        if ref is None:values.append((np.nan,np.nan,np.nan,np.nan));continue
        x,w,interval=ref;percentile=float(w[x<=r.uwb_mean].sum())
        values.append((percentile,float(interval[0]),float(interval[1]),float(r.uwb_mean<interval[0] or r.uwb_mean>interval[1])))
    ledger[['train_ecdf','train_q05_m','train_q95_m','outside_train_90pct']]=values
    csv(out,'p02_matched_distribution_scores',ledger)
    association=[]
    for name,(a,b) in TRANS.items():
        for combo in COMBOS:
            g=ledger[(ledger.imu_state==a)&(ledger.uwb_state==b)&(ledger.combo==combo)].dropna(subset=['train_ecdf'])
            perclip=g.groupby('clip_path').outside_train_90pct.mean()
            association.append(dict(transition=name,combo=combo,matched_windows=len(g),matched_clips=g.clip_path.nunique(),
                outside_pct=100*g.outside_train_90pct.mean(),outside_clip_equal_pct=100*perclip.mean()))
    csv(out,'distribution_tail_association',pd.DataFrame(association))
    contrasts=[]
    for key,g in ledger.groupby(keys):
        a=g[(g.imu_state==0)&(g.uwb_state==1)].dropna(subset=['train_ecdf'])
        b=g[(g.imu_state==0)&(g.uwb_state==0)].dropna(subset=['train_ecdf'])
        if len(a) and len(b):contrasts.append(dict(zip(keys,key))|dict(regressed=len(a),retained=len(b),regression_outside_pct=100*a.outside_train_90pct.mean(),retained_outside_pct=100*b.outside_train_90pct.mean()))
    csv(out,'matched_tail_regression_retention',pd.DataFrame(contrasts))
    fig,axs=plt.subplots(2,2,figsize=(13,8))
    names=list(TRANS);colors=['#c74848','#24936e','#888888','#d99832','#3970aa']
    for ax,combo in zip(axs.flat,COMBOS):
        for i,(name,(a,b)) in enumerate(TRANS.items()):
            g=ledger[(ledger.combo==combo)&(ledger.imu_state==a)&(ledger.uwb_state==b)].dropna(subset=['train_ecdf'])
            # Plot recording means; windows do not become independent dots.
            points=g.groupby('clip_path').train_ecdf.mean()
            ax.scatter(np.full(len(points),i),points,color=colors[i],s=28,alpha=.8)
        ax.axhspan(.05,.95,color='#eeeeee',zorder=-1);ax.set_xticks(range(5),names,rotation=25,ha='right');ax.set_ylim(-.04,1.04);ax.set_title(combo);ax.set_ylabel('Mean matched train CDF percentile per clip')
    fig.suptitle('Transition association (one dot per clip/state; matched action + facing + combo)');fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'transition_distribution_association.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)
    # Show within-recording comparisons with identical action, facing and wearing condition.
    examples=['Waving/lw_lp/g01_screen_out','Sitting/lw_lp/g01_screen_in','Boxing/rw_lp/g01_screen_in','Standing/rw_lp/g01_screen_in']
    fig,axs=plt.subplots(2,2,figsize=(14,8))
    for ax,rel in zip(axs.flat,examples):
        g=ledger[ledger.clip_path==rel];r=g.iloc[0];ref=references.get((r.action,r.phone_facing,r.combo))
        if ref:
            x,w,_=ref;ax.hist(x,bins=15,weights=w,alpha=.35,label='Matched p01 train (clip-balanced)')
        for name,(a,b),color in zip(names,TRANS.values(),colors):
            sub=g[(g.imu_state==a)&(g.uwb_state==b)]
            if len(sub):ax.plot(sub.uwb_mean,np.zeros(len(sub)), '|',markersize=15,color=color,label=f'{name} n={len(sub)}')
        ax.set_title(rel,fontsize=9);ax.set_xlabel('3 s window mean UWB (m)');ax.set_ylabel('Training probability mass');ax.legend(fontsize=7)
    fig.tight_layout()
    for ext in ('png','svg'):fig.savefig(out/f'matched_case_distributions.{ext}',dpi=160,bbox_inches='tight')
    plt.close(fig)
    m=pd.read_csv(out/'matched_clip_shifts.csv').dropna(subset=['ref_mean'])
    # Sensitivity of clip-level shifts to excluding invalid physical distances from p01.
    clean=cs.merge(q[['split','clip_path','positive_only_mean_m']],on=['split','clip_path'],validate='one_to_one')
    ref=clean[clean.split=='p01_train'].groupby(keys).positive_only_mean_m.mean().reset_index(name='positive_ref_mean')
    m=m.merge(ref,on=keys,how='left');m['positive_shift_m']=m.uwb_mean-m.positive_ref_mean
    csv(out,'matched_shift_positive_sensitivity',m)
    stats={'selected_nonpositive':q.groupby('split')[['selected_nonpositive_frames','used_nonpositive_frames','affected_windows','n_windows']].sum().to_dict('index'),
        'matched_shift_mean_m':float(m.shift_m.mean()),'matched_shift_median_m':float(m.shift_m.median()),
        'matched_shift_positive_count':int((m.shift_m>0).sum()),'matched_count':len(m),
        'positive_clean_shift_mean_m':float(m.positive_shift_m.mean()),
        'shift_by_combo':m.groupby('combo').shift_m.agg(['count','mean','median','min','max']).to_dict('index'),
        'matched_regression_retention_strata':len(contrasts)}
    dump(out/'additional_checks.json',stats);print(json.dumps(stats,indent=2))

if __name__=='__main__':main()
