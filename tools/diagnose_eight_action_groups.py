"""Frozen-model diagnostics: paired errors, seen-action controls and sensor features.

No training, intervention on test inputs, or checkpoint selection is performed.
Run with python -m tools.diagnose_eight_action_groups --device cuda:0.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip, build_live_index, LiveRmsPosDataset
from mobileposer_research.position.models import PosClassifier
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_checkpoint
from tools.eight_action_group_cv import RUN, PARENT, GROUPS
from tools.eight_generalization_cv import DATA, SUBJECTS
from tools.eight_subject_cv import digest
from tools.summarize_eight_generalization import aggregate

OUT = 'analyses/position-eight-action-diagnostics-20261207-v1'
FEATURES = ['watch_acc_rms', 'phone_acc_rms', 'watch_angular_speed', 'phone_angular_speed',
            'acc_norm_correlation', 'uwb_mean', 'uwb_std', 'relative_ori_angle']
COMBOS = [f'{w}_{p}' for w in ('lw', 'rw') for p in ('lp', 'rp', 'lh', 'rh')]
GROUP_NAMES = ['Walking', 'Waving L/R', 'Arm raises', 'Arms crossing', 'Boxing', 'Leg raises', 'Squats', 'Jumping jacks']


def read(p):
    return json.loads(Path(p).read_text())


def save(p, data):
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if p.exists():
        assert p.read_text() == text, f'Refusing changed artifact: {p}'
    else:
        p.write_text(text)


def csvwrite(p, rows):
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    content=stream.getvalue().encode('utf-8-sig')
    if p.exists():
        assert p.read_text(encoding='utf-8-sig').splitlines()==content.decode('utf-8-sig').splitlines(), f'Refusing changed artifact: {p}'
    else:
        p.write_bytes(content)


def state(w, p, yw, yp):
    return (p != yp).astype(int) + 2 * (w != yw).astype(int)


def describe_windows(clip, starts):
    """Physical summaries; independent of model normalization and shared heading."""
    ix = np.asarray(starts)[:, None] + np.arange(90)
    aw, ap = [clip[k].numpy()[ix] for k in ('acc_w', 'acc_p')]
    rw, rp = [clip[k].numpy()[ix] for k in ('ori_w', 'ori_p')]
    nw, np_ = np.linalg.norm(aw, axis=-1), np.linalg.norm(ap, axis=-1)
    def angular(r):
        delta = np.swapaxes(r[:, :-1], -1, -2) @ r[:, 1:]
        return np.arccos(np.clip((np.trace(delta, axis1=-2, axis2=-1)-1)/2, -1, 1)).mean(1)*30
    a, b = nw-nw.mean(1, keepdims=True), np_-np_.mean(1, keepdims=True)
    denom = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    corr = np.divide((a*b).sum(1), denom, out=np.zeros(len(ix)), where=denom>1e-8)
    rel = np.swapaxes(rw, -1, -2) @ rp
    angle = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1)-1)/2, -1, 1)).mean(1)
    d = clip['uwb'].numpy()[ix]
    return np.column_stack([np.sqrt((nw*nw).mean(1)), np.sqrt((np_*np_).mean(1)),
        angular(rw), angular(rp), corr, d.mean(1), d.std(1), angle])


@torch.inference_mode()
def infer(run, paths, clips_by_path, device, destination):
    v = read(run/'verification.json')
    cfg = yaml.safe_load(resolve_path(v['final_config']).read_text())
    checkpoint = resolve_path(cfg['eval']['checkpoint'])
    assert digest(checkpoint) == v['final_checkpoint_sha256']
    assert cfg['data']['heading_aug']=='uniform_yaw' and cfg['data']['phone_orientation_aug']=='none'
    assert digest(resolve_path(cfg['data']['out_dir'])/'norm_stats.pt') == v['cache_sha256']['final']['norm_stats.pt']
    if destination.exists():
        with np.load(destination) as cached:
            return {k:cached[k] for k in cached.files}
    clips = [clips_by_path[p] for p in paths]
    index, _, _ = build_live_index(clips, 90, 15)
    stats = torch.load(resolve_path(cfg['data']['out_dir'])/'norm_stats.pt', weights_only=False)
    ds = LiveRmsPosDataset(clips, index, window_len=90, acc_scale=cfg['data']['acc_scale'],
                           mean=stats['mean'], std=stats['std'], use_uwb=True)
    model = PosClassifier.from_config(cfg, evaluation=True)
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    check_checkpoint(ckpt, cfg)
    model.load_state_dict(ckpt['model']); model.to(device).eval()
    pw, pp = [], []
    for x, _, _ in DataLoader(ds, batch_size=256, shuffle=False, num_workers=0):
        w, p = model(x.to(device))
        pw.append(w.softmax(-1).cpu().numpy()); pp.append(p.softmax(-1).cpu().numpy())
    result = dict(path=np.asarray([paths[i] for i, _ in index.tolist()]), start=index[:, 1].numpy(),
                  watch_prob=np.concatenate(pw), phone_prob=np.concatenate(pp))
    np.savez_compressed(destination, **result)
    return result


def weighted_quantiles(x, weights, quantiles=(.05, .5, .95)):
    result = []
    for col in x.T:
        order = np.argsort(col); values = col[order]; w = weights[order]
        centers = (np.cumsum(w)-.5*w)/w.sum()
        result.append(np.interp(quantiles, centers, values))
    return np.asarray(result).T


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--finish', action='store_true', help='Finish an interrupted analysis using verified prediction exports')
    parser.add_argument('--supplement', action='store_true', help='Add matched-action references and source quality summaries after completion')
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.supplement:
        supplement()
        return
    out = resolve_path(OUT)
    if out.exists() and (not args.finish or (out/'completion.json').exists()):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=args.finish)
    (out/'predictions').mkdir(exist_ok=args.finish); (out/'figures').mkdir(exist_ok=args.finish)
    root = resolve_path(RUN); parent = resolve_path(PARENT)
    suite = read(root/'suite_manifest.json'); inventory = read(root/'source_inventory.json')
    source = resolve_path(f'data/processed/position/{DATA}')
    rows = {r['path']: r for r in inventory if r['subject'] in SUBJECTS and r['windows']}
    clips, features, starts = {}, {}, {}
    source_hashes = {}
    for path, row in rows.items():
        p = source/path
        for name, key in [('labels.pt', 'labels_sha256'), ('meta.json', 'meta_sha256')]:
            sha = digest(p/name); assert sha == row[key]
            source_hashes[str((p/name).relative_to(resolve_path('.')))] = sha
        c = load_live_clip(p, placement_protocol=EIGHT_PROTOCOL)
        index, _, _ = build_live_index([c], 90, 15)
        assert len(index) == row['windows']
        clips[path] = c; starts[path] = index[:, 1].numpy()
        features[path] = describe_windows(c, starts[path])
    save(out/'source_hashes.json', source_hashes)
    print(f'Loaded {len(clips)} clips; {sum(len(s) for s in starts.values())} windows', flush=True)
    baseline, base_metrics = {}, {}
    for s in SUBJECTS:
        run = parent/f'same_actions/test-{s}'
        paths = sorted(p for p,r in rows.items() if r['subject']==s)
        baseline[s] = infer(run, paths, clips, args.device, out/f'predictions/baseline_{s}.npz')
        base_metrics[s] = read(run/'evaluations/test_all/metrics_real_live.json')
        validate_prediction(baseline[s], rows, base_metrics[s], source)
        print(f'Baseline verified {s}', flush=True)
    all_windows, clip_rows, combo_rows, controls, transition_rows, feature_rows = [], [], [], [], [], []
    references, paired_models = {}, {}
    for j in suite['jobs']:
        group, person = j['group'], j['test_subject']; run = resolve_path(j['run_dir'])
        paths = sorted(p for p,r in rows.items() if r['subject']==person and r['action'] in j['held_actions'])
        pred = infer(run, paths, clips, args.device, out/f'predictions/{group}_{person}.npz')
        m = read(run/'evaluations/test_unseen/metrics_real_live.json')
        validate_prediction(pred, rows, m, source)
        b = baseline[person]
        base_idx = {(p,int(t)):i for i,(p,t) in enumerate(zip(b['path'], b['start']))}
        ii = np.asarray([base_idx[p,int(t)] for p,t in zip(pred['path'],pred['start'])])
        bpw, bpp = b['watch_prob'][ii], b['phone_prob'][ii]
        yw = np.array([rows[p]['y_watch'] for p in pred['path']]); yp = np.array([rows[p]['y_phone'] for p in pred['path']])
        bs = state(bpw.argmax(1), bpp.argmax(1), yw, yp)
        hs = state(pred['watch_prob'].argmax(1), pred['phone_prob'].argmax(1), yw, yp)
        paired_models[group,person] = (pred,bpw,bpp,bs,hs)
        for role in ('test_unseen','test_seen'):
            mm=read(run/f'evaluations/{role}/metrics_real_live.json')
            bm=aggregate([base_metrics[person]['by_clip'][p] for p in mm['by_clip']])
            controls.append(dict(group=group,subject=person,role=role,windows=mm['n'],clips=mm['n_seq'],
                baseline_joint=bm['joint_acc'],holdout_joint=mm['joint_acc'],delta_pp=100*(mm['joint_acc']-bm['joint_acc'])))
        for dim in ('all','combo','action','clip'):
            vals = ['all'] if dim=='all' else sorted(set(rows[p]['wear' if dim=='combo' else 'action'] if dim!='clip' else p for p in paths))
            for value in vals:
                mask=np.array([True if dim=='all' else (p==value if dim=='clip' else rows[p]['wear' if dim=='combo' else 'action']==value) for p in pred['path']])
                ids=np.flatnonzero(mask); n=len(ids)
                sb,sh=bs[ids],hs[ids]; affected=lambda mask_:len(set(pred['path'][ids[mask_]]))
                rec=dict(group=group,subject=person,dimension=dim,condition=value,windows=n,clips=len(set(pred['path'][ids])),
                    baseline_joint=float((sb==0).mean()),holdout_joint=float((sh==0).mean()),
                    lost=int(((sb==0)&(sh!=0)).sum()),retained=int(((sb==0)&(sh==0)).sum()),
                    repaired=int(((sb!=0)&(sh==0)).sum()),both_wrong=int(((sb!=0)&(sh!=0)).sum()),
                    lost_clips=affected((sb==0)&(sh!=0)),both_wrong_clips=affected((sb!=0)&(sh!=0)))
                rec['regression_rate']=rec['lost']/(rec['lost']+rec['retained']) if rec['lost']+rec['retained'] else None
                rec['delta_pp']=100*(rec['holdout_joint']-rec['baseline_joint'])
                if dim=='clip':
                    rec.update(action=rows[value]['action'],combo=rows[value]['wear'])
                    clip_rows.append(rec)
                elif dim=='combo': combo_rows.append(rec)
                for a in range(4):
                    for z in range(4):
                        transition_rows.append(dict(group=group,subject=person,dimension=dim,condition=value,baseline_state=a,holdout_state=z,
                            count=int(((sb==a)&(sh==z)).sum()),source_count=int((sb==a).sum()),clips=affected((sb==a)&(sh==z))))
        train_paths=read(resolve_path(j['splits']['final']))['train_clips']
        assert all(rows[p]['subject']!=person and rows[p]['action'] not in j['held_actions'] for p in train_paths)
        for combo in COMBOS:
            train=[p for p in train_paths if rows[p]['wear']==combo]
            x=np.concatenate([features[p] for p in train]); weights=np.concatenate([np.full(len(features[p]),1/len(features[p])) for p in train])
            qs=weighted_quantiles(x,weights)
            references[group,person,combo]=qs
            for fi, name in enumerate(FEATURES):
                feature_rows.append(dict(group=group,subject=person,combo=combo,feature=name,train_clips=len(train),q05=qs[0,fi],median=qs[1,fi],q95=qs[2,fi]))
        for k,(p,t) in enumerate(zip(pred['path'],pred['start'])):
            fi=int(np.searchsorted(starts[p],t)); assert starts[p][fi]==t
            f=features[p][fi]; qs=references[group,person,rows[p]['wear']]
            rec=dict(group=group,subject=person,action=rows[p]['action'],combo=rows[p]['wear'],clip=p,start=int(t),time_center_s=(int(t)+45)/30,
                y_watch=int(yw[k]),y_phone=int(yp[k]),baseline_watch=int(bpw[k].argmax()),baseline_phone=int(bpp[k].argmax()),
                holdout_watch=int(pred['watch_prob'][k].argmax()),holdout_phone=int(pred['phone_prob'][k].argmax()),
                baseline_state=int(bs[k]),holdout_state=int(hs[k]),
                pair_category='retained' if bs[k]==0 and hs[k]==0 else 'lost' if bs[k]==0 else 'repaired' if hs[k]==0 else 'both_wrong')
            rec.update(zip(FEATURES,f.tolist()))
            for a,name in enumerate(FEATURES):rec[name+'_outside']=int(f[a]<qs[0,a] or f[a]>qs[2,a])
            all_windows.append(rec)
        print(f'Paired and verified {j["id"]}',flush=True)
    for name,data in [('seen_unseen_controls',controls),('clip_pairs',clip_rows),('combo_pairs',combo_rows),('error_transitions',transition_rows),('paired_windows_features',all_windows),('training_feature_reference',feature_rows)]:
        csvwrite(out/f'{name}.csv',data)
    summarize(out,all_windows,clip_rows,combo_rows,controls,paired_models,clips,rows,references,features)
    audit_artifacts()
    save(out/'completion.json',dict(status='complete',models=36,paired_windows=len(all_windows),paired_clips=len(clip_rows),
        source_manifest_sha256=digest(root/'suite_manifest.json'),source_unchanged=all(digest(resolve_path(p))==h for p,h in source_hashes.items()),
        note='Frozen checkpoints; inference reproduced original confusion matrices; no training or causal intervention.'))


def validate_prediction(pred, rows, expected, source):
    yw=np.array([rows[p]['y_watch'] for p in pred['path']]); yp=np.array([rows[p]['y_phone'] for p in pred['path']])
    pw=pred['watch_prob'].argmax(1); pp=pred['phone_prob'].argmax(1)
    cm=np.zeros((8,8),dtype=int);np.add.at(cm,(4*yw+yp,4*pw+pp),1)
    assert cm.tolist()==expected['cm_joint8'], 'Inference does not reproduce original evaluation'
    for path in set(pred['path']):
        ids=pred['path']==path
        assert int(ids.sum())==expected['by_clip'][str(source/path)]['n']
        cm=np.zeros((8,8),dtype=int);np.add.at(cm,(4*yw[ids]+yp[ids],4*pw[ids]+pp[ids]),1)
        assert cm.tolist()==expected['by_clip'][str(source/path)]['cm_joint8']


def summarize(out,windows,clip_rows,combo_rows,controls,paired_models,clips,rows,references,features):
    # Import kept local so collection can be independently reused without plotting.
    import pandas as pd
    df=pd.DataFrame(windows); cf=pd.DataFrame(clip_rows); co=pd.DataFrame(controls)
    summaries=[]
    for group in GROUPS:
        g=df[df.group==group]; c=cf[cf.group==group]
        r=dict(group=group,windows=len(g),clips=len(c),lost_windows=int((g.pair_category=='lost').sum()),
            lost_clips=int((c.lost>0).sum()),both_wrong_windows=int((g.pair_category=='both_wrong').sum()),
            both_wrong_clips=int((c.both_wrong>0).sum()),
            unseen_delta_pp=float(co[(co.group==group)&(co.role=='test_unseen')].delta_pp.mean()),
            seen_delta_pp=float(co[(co.group==group)&(co.role=='test_seen')].delta_pp.mean()),
            top3_lost_share=float(c.lost.nlargest(3).sum()/max(c.lost.sum(),1)))
        summaries.append(r)
    csvwrite(out/'diagnostic_summary.csv',summaries)
    # Clip-level aggregates prevent long recordings dominating descriptive feature associations.
    frows=[]
    for (group,person,combo,clip,category), g in df.groupby(['group','subject','combo','clip','pair_category']):
        for f in FEATURES:
            frows.append(dict(group=group,subject=person,combo=combo,clip=clip,category=category,feature=f,n=len(g),
                              mean=float(g[f].mean()),outside_rate=float(g[f+'_outside'].mean())))
    fd=pd.DataFrame(frows);csvwrite(out/'feature_by_clip_state.csv',frows)
    # Within SAME clip comparison only when both categories are actually present.
    contrast=[]
    for (group,person,clip,f),g in fd.groupby(['group','subject','clip','feature']):
        vals=g.set_index('category')
        if 'lost' in vals.index and 'retained' in vals.index:
            contrast.append(dict(group=group,subject=person,clip=clip,feature=f,lost_n=int(vals.loc['lost','n']),retained_n=int(vals.loc['retained','n']),
                lost_minus_retained_outside_pp=100*float(vals.loc['lost','outside_rate']-vals.loc['retained','outside_rate']),
                lost_minus_retained_mean=float(vals.loc['lost','mean']-vals.loc['retained','mean'])))
    csvwrite(out/'within_clip_feature_contrast.csv',contrast)
    # Error directions with windows and independent clips; same-side != phone side.
    direction=[]
    for keys,g in df.groupby(['group','subject','combo','holdout_watch','holdout_phone']):
        group,person,combo,pw,pp=keys
        direction.append(dict(group=group,subject=person,true_combo=combo,pred_combo=COMBOS[4*pw+pp],
            windows=len(g),clips=g['clip'].nunique(),lost_windows=int((g.pair_category=='lost').sum()),
            both_wrong_windows=int((g.pair_category=='both_wrong').sum())))
    csvwrite(out/'confusion_directions.csv',direction)
    # Group comparison of seen/unseen degradation, all four people visible.
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained')
    x=np.arange(8)
    for offset,role,label,color in [(-.18,'test_unseen','Held-out actions','#c35345'),(.18,'test_seen','Other (seen) actions','#458a9a')]:
        means=[]
        for i,group in enumerate(GROUPS):
            vals=co[(co.group==group)&(co.role==role)].delta_pp.to_numpy();means.append(vals.mean())
            ax.scatter(np.full(4,i+offset)+np.linspace(-.06,.06,4),vals,color='black',s=12,zorder=3)
        bars=ax.bar(x+offset,means,width=.35,label=label,color=color,alpha=.8);ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8)
    ax.axhline(0,color='gray',lw=.8);ax.set(xticks=x,xticklabels=GROUP_NAMES,ylabel='Change vs all-action baseline (pp)',title='Same held-out person and identical test windows; bars = person-equal means')
    ax.tick_params(axis='x',rotation=20);ax.legend();savefig(fig,out/'figures/seen_vs_unseen')
    combo=pd.DataFrame(combo_rows)
    mat=np.array([[combo[(combo.group==group)&(combo.condition==c)].holdout_joint.mean()*100 for c in COMBOS] for group in GROUPS])
    fig,ax=plt.subplots(figsize=(11,7),layout='constrained');im=ax.imshow(mat,vmin=0,vmax=100,cmap='Blues')
    for i in range(8):
        for k in range(8):
            n=len(combo[(combo.group==list(GROUPS)[i])&(combo.condition==COMBOS[k])]);ax.text(k,i,f'{mat[i,k]:.1f}%'+('*' if n<4 else ''),ha='center',va='center',color='white' if mat[i,k]>60 else 'black',fontsize=8)
    ax.set(xticks=range(8),xticklabels=COMBOS,yticks=range(8),yticklabels=GROUP_NAMES,title='Held-action joint accuracy by placement; person-equal (* fewer than 4 people)');fig.colorbar(im,ax=ax);savefig(fig,out/'figures/placement_accuracy')
    # Cases: one maximally lost clip, one same-person/action better placement control, and one persistent failure per priority group.
    case_rows=[]
    for group in ('g02_waving','g05_boxing','g07_squats','g08_jumping_jacks'):
        c=cf[cf.group==group]
        lost=c.sort_values(['lost','regression_rate'],ascending=False).iloc[0]
        candidates=c[(c.subject==lost.subject)&(c.action==lost.action)&(c.condition!=lost.condition)]
        selected=[('lost',lost)]
        if len(candidates):selected.append(('same_person_action_control',candidates.sort_values(['holdout_joint','windows'],ascending=False).iloc[0]))
        pers=c.sort_values('both_wrong',ascending=False).iloc[0]
        if pers.condition not in [r.condition for _,r in selected]:selected.append(('persistent',pers))
        for kind,r in selected:
            name=f'{group}_{r.subject}_{r.combo}_{kind}'
            case_rows.append(dict(case=name,selection=kind,clip=r.condition,group=group,subject=r.subject,combo=r.combo,action=r.action,
                windows=int(r.windows),baseline_joint=r.baseline_joint,holdout_joint=r.holdout_joint,lost=int(r.lost),both_wrong=int(r.both_wrong)))
            plot_case(out/'figures'/name,r,paired_models[group,r.subject],clips[r.condition],references[group,r.subject,r.combo],features,rows)
    csvwrite(out/'representative_cases.csv',case_rows)
    print(json.dumps(summaries,ensure_ascii=False,indent=2),flush=True)


def savefig(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=160);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)


def plot_case(path,row,pair,clip,qs,features,rows):
    pred,bpw,bpp,bs,hs=pair
    ix=np.flatnonzero(pred['path']==row.condition);t=(pred['start'][ix]+45)/30
    raw_t=np.arange(clip['n_frames'])/30
    fig,axes=plt.subplots(7,1,figsize=(13,16),sharex=True,layout='constrained')
    truth=[clip['y_watch'],clip['y_phone']]
    for ax,gt,base,hold,labels,title in [(axes[0],truth[0],bpw[ix],pred['watch_prob'][ix],['LW','RW'],'Watch'),(axes[1],truth[1],bpp[ix],pred['phone_prob'][ix],['LP','RP','LH','RH'],'Phone')]:
        ax.axhline(gt,color='black',ls=':',label='GT');ax.step(t,base.argmax(1),where='mid',color='gray',label='All-action baseline');ax.step(t,hold.argmax(1),where='mid',color='#6b4db4',label='Held-action model')
        ax.set(yticks=range(len(labels)),yticklabels=labels,ylabel=title,ylim=(-.25,len(labels)-.75));ax.legend(fontsize=8,loc='upper right')
    axes[2].plot(t,bpw[ix,truth[0]],'--',color='gray',label='Baseline watch true-class P')
    axes[2].plot(t,pred['watch_prob'][ix,truth[0]],color='#1c99aa',label='Holdout watch true-class P')
    axes[2].plot(t,bpp[ix,truth[1]],'--',color='black',label='Baseline phone true-class P')
    axes[2].plot(t,pred['phone_prob'][ix,truth[1]],color='#6b4db4',label='Holdout phone true-class P')
    axes[2].set(ylabel='P(true class)',ylim=(-.03,1.03));axes[2].legend(fontsize=8,ncol=2)
    for d,ax,idx in [('w',axes[3],0),('p',axes[4],1)]:
        for k,axis in enumerate('XYZ'):ax.plot(raw_t,clip['acc_'+d][:,k],label=axis,alpha=.75,lw=.8)
        ax.plot(t,describe_windows(clip,pred['start'][ix])[:,idx],color='black',label='Window norm RMS',lw=1.6)
        ax.axhspan(qs[0,idx],qs[2,idx],color='#e2b65b',alpha=.18,label='Train RMS 5–95% (same placement)')
        ax.set(ylabel=f'{"Watch" if d=="w" else "Phone"} a_M (m/s²)');ax.legend(fontsize=7,ncol=3)
    # Absolute yaw-free temporal angular speed; does not identify a body-joint angle.
    for d,idx,color in [('w',2,'#1c99aa'),('p',3,'#6b4db4')]:
        r=clip['ori_'+d].numpy();delta=np.swapaxes(r[:-1],-1,-2)@r[1:]
        omega=np.arccos(np.clip((np.trace(delta,axis1=-2,axis2=-1)-1)/2,-1,1))*30
        axes[5].plot(raw_t[1:],omega,color=color,alpha=.6,lw=.8,label=('Watch' if d=='w' else 'Phone')+' orientation rate')
        axes[5].axhline(qs[2,idx],color=color,ls='--',label='Train window mean 95% '+d)
    axes[5].set(ylabel='Rotation rate (rad/s)');axes[5].legend(fontsize=7,ncol=2)
    axes[6].plot(raw_t,clip['uwb'],color='teal',lw=1,label='30 Hz held UWB')
    axes[6].axhspan(qs[0,5],qs[2,5],color='#e2b65b',alpha=.25,label='Training window-mean 5–95%')
    axes[6].axhline(qs[1,5],color='orange',ls='--',label='Training median window mean')
    axes[6].set(ylabel='UWB (m)',xlabel='Seconds from exported clip start; predictions at 3 s window centers');axes[6].legend(fontsize=8)
    for ax in axes:
        for k in ix:
            if bs[k]==0 and hs[k]!=0:
                center=(pred['start'][k]+45)/30;ax.axvspan(center-.25,center+.25,color='red',alpha=.06)
        ax.grid(alpha=.2)
    fig.suptitle(f'{row.subject} / {row.action} / {row.combo}\nBaseline {row.baseline_joint:.1%} → held-action {row.holdout_joint:.1%}; lost {row.lost}/{row.windows} windows\nRed: baseline correct → holdout wrong. Train references: other 3 people, allowed actions, clips equal-weight.',fontsize=12)
    savefig(fig,path)


def supplement():
    import pandas as pd
    out=resolve_path(OUT); assert read(out/'completion.json')['status']=='complete'
    dest=out/'supplement'
    if (dest/'completion.json').exists():
        raise FileExistsError(dest)
    dest.mkdir(exist_ok=True)
    df=pd.read_csv(out/'paired_windows_features.csv')
    suite=read(resolve_path(RUN)/'suite_manifest.json')
    inventory={r['path']:r for r in read(resolve_path(RUN)/'source_inventory.json')}
    trainrefs=pd.read_csv(out/'training_feature_reference.csv')
    # Compare the same eight descriptors to OTHER people's held actions. These
    # reference actions are NOT available to the held-action model.
    result=[]
    for j in suite['jobs']:
        test=df[(df.group==j['group'])&(df.subject==j['test_subject'])]
        reference=df[(df.action.isin(j['held_actions']))&(df.subject.isin(j['train_subjects']))]
        for combo,g in test.groupby('combo'):
            train=reference[reference.combo==combo]
            weights=1/train.groupby('clip')['start'].transform('count').to_numpy()
            quant=weighted_quantiles(train[FEATURES].to_numpy(),weights)
            allowed=trainrefs[(trainrefs.group==j['group'])&(trainrefs.subject==j['test_subject'])&(trainrefs.combo==combo)].set_index('feature')
            for idx,f in enumerate(FEATURES):
                for category,z in g.groupby('pair_category'):
                    q=allowed.loc[f]
                    rates=[]
                    for clip,zclip in z.groupby('clip'):
                        rates.append([((zclip[f]<q.q05)|(zclip[f]>q.q95)).mean(),
                                      ((zclip[f]<quant[0,idx])|(zclip[f]>quant[2,idx])).mean(),
                                      (zclip[f]>q.q95).mean()])
                    means=np.mean(rates,axis=0)
                    result.append(dict(group=j['group'],subject=j['test_subject'],combo=combo,category=category,feature=f,
                        clips=z['clip'].nunique(),windows=len(z),allowed_outside=float(means[0]),same_action_outside=float(means[1]),
                        allowed_above95=float(means[2]),same_action_ref_clips=train['clip'].nunique()))
    csvwrite(dest/'same_action_reference_comparison.csv',result)
    # One row per recording, descriptive statistics over valid prediction windows.
    c=df.groupby(['group','subject','action','combo','clip'])[FEATURES].median().reset_index()
    c['relation']=np.where(c.combo.str[:2].str[0]==c.combo.str[3:].str[0],'same','opposite')
    clip_csv=c.to_csv(index=False).encode('utf-8-sig')
    if (dest/'clip_feature_medians.csv').exists():
        assert (dest/'clip_feature_medians.csv').read_bytes()==clip_csv
    else:
        (dest/'clip_feature_medians.csv').write_bytes(clip_csv)
    # UWB sample age is based on the exact selected channel, on frames actually
    # used by retained windows; timestamps are exports, not independent sync proof.
    quality=[]
    source=resolve_path(f'data/processed/position/{DATA}')
    for path,g in df.groupby('clip'):
        lab=torch.load(source/path/'labels.pt',map_location='cpu',weights_only=False)
        valid=lab['uwb_valid'].numpy().astype(bool)&np.isfinite(lab['uwb_distance_m'].numpy())
        use_phone=valid[:,1];ts=lab['uwb_timestamp_s'].numpy();d=lab['uwb_distance_m'].numpy()
        selected_ts=np.where(use_phone,ts[:,1],ts[:,0]);selected_d=np.where(use_phone,d[:,1],d[:,0])
        grid=lab['grid_time_s'].numpy();age=grid-selected_ts
        used=np.zeros(len(grid),bool)
        for start in g.start:used[int(start):int(start)+90]=True
        assert valid.any(1)[used].all() and lab['motion_valid'].numpy()[used].all()
        assert np.isfinite(lab['acceleration'].numpy()[used]).all() and np.isfinite(lab['orientation'].numpy()[used]).all()
        assert (selected_d[used]>0).all() and (selected_d[used]<=3).all()
        assert age[used].max()<=.50001 and age[used].min()>=-.00001
        # Source-specific positive differences avoid confusing source fallback with updates.
        steps=[]
        for ch in range(2):
            times=np.unique(ts[used&valid[:,ch],ch]);delta=np.diff(times)
            steps.extend(delta[(delta>0)&(delta<=.5)].tolist())
        quality.append(dict(clip=path,group=g.group.iloc[0],subject=g.subject.iloc[0],combo=g.combo.iloc[0],
            windows=len(g),used_frames=int(used.sum()),selected_distance_max=float(selected_d[used].max()),
            selected_uwb_age_p95=float(np.quantile(age[used],.95)),selected_uwb_age_max=float(age[used].max()),
            phone_source_fraction=float(use_phone[used].mean()),export_update_interval_median=float(np.median(steps)) if steps else None,
            n_unique_export_timestamps_phone=int(len(np.unique(ts[used&valid[:,1],1]))),
            note='Retained frames only; interval omits >0.5s gaps and derives from exported held timestamps, not raw ranging logs'))
    csvwrite(dest/'retained_frame_quality.csv',quality)
    # Training/held descriptor distributions: one median per recording, no long-clip dominance.
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,f,label in zip(axes.flat,FEATURES[:4],['Watch acceleration RMS (m/s²)','Phone acceleration RMS (m/s²)','Watch orientation rate (rad/s)','Phone orientation rate (rad/s)']):
        vals=[c.loc[c.group==group,f].to_numpy() for group in GROUPS]
        ax.boxplot(vals,showfliers=False)
        ax.set_xticks(np.arange(1,9),GROUP_NAMES)
        for i,v in enumerate(vals):ax.scatter(np.full(len(v),i+1)+np.linspace(-.15,.15,len(v)),v,s=5,alpha=.3)
        ax.set(ylabel=label,title='Each dot = one clip median');ax.tick_params(axis='x',rotation=65)
    savefig(fig,dest/'action_sensor_distributions')
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
    actions=list(dict.fromkeys(df.action));hand=c[c.combo.str.endswith(('lh','rh'))]
    for ax,f in zip(axes,['acc_norm_correlation','uwb_mean']):
        for relation,color,offset in [('same','#458a9a',-.12),('opposite','#c35345',.12)]:
            med=[]
            for i,a in enumerate(actions):
                vals=hand[(hand.action==a)&(hand.relation==relation)][f].to_numpy();med.append(np.median(vals))
                ax.scatter(np.full(len(vals),i)+offset,vals,s=12,alpha=.4,color=color)
            ax.plot(np.arange(len(actions))+offset,med,'o-',color=color,label=relation+' side')
        ax.set(xticks=range(len(actions)),xticklabels=actions,ylabel=f,title='Hand-held phone only; clip medians, dots = recordings');ax.tick_params(axis='x',rotation=80);ax.legend()
    savefig(fig,dest/'hand_motion_relationship')
    # Explicit paired correct / persistent / lost joint states aggregated by clip.
    groups=['g02_waving','g05_boxing','g07_squats','g08_jumping_jacks']
    fig,axes=plt.subplots(1,4,figsize=(15,4),layout='constrained')
    for ax,group in zip(axes,groups):
        sub=df[df.group==group];cm=np.zeros((4,4),int)
        np.add.at(cm,(sub.baseline_state,sub.holdout_state),1)
        den=cm.sum(1,keepdims=True);rates=np.divide(cm,den,out=np.zeros_like(cm,float),where=den>0)*100
        ax.imshow(rates,vmin=0,vmax=100,cmap='Blues')
        for i in range(4):
            for k in range(4):ax.text(k,i,f'{cm[i,k]}\n{rates[i,k]:.0f}%',ha='center',va='center',fontsize=8,color='white' if rates[i,k]>60 else 'black')
        ax.set(xticks=range(4),xticklabels=['Correct','Phone','Watch','Both'],yticks=range(4),yticklabels=['Correct','Phone','Watch','Both'],title=group,xlabel='Held-action model',ylabel='All-action baseline')
    savefig(fig,dest/'error_transition_matrices')
    save(dest/'completion.json',dict(status='complete',source_windows=len(df),source_clips=len(c),quality_clips=len(quality),
        all_retained_frames_passed=True,note='Other-person same-action references are explanatory only, never fed to held-action models.'))


def audit_artifacts():
    out=resolve_path(OUT)
    suite=read(resolve_path(RUN)/'suite_manifest.json')
    runs=[resolve_path(j['run_dir']) for j in suite['jobs']]
    runs += [resolve_path(PARENT)/f'same_actions/test-{s}' for s in SUBJECTS]
    records=[]
    for run in runs:
        v=read(run/'verification.json');cfg=yaml.safe_load(resolve_path(v['final_config']).read_text())
        ckpt=resolve_path(cfg['eval']['checkpoint']);norm=resolve_path(cfg['data']['out_dir'])/'norm_stats.pt'
        assert digest(ckpt)==v['final_checkpoint_sha256']
        assert digest(norm)==v['cache_sha256']['final']['norm_stats.pt']
        records.append(dict(run=str(run.relative_to(resolve_path('.'))),config=v['final_config'],
            config_sha256=digest(resolve_path(v['final_config'])),checkpoint_sha256=digest(ckpt),normalization_sha256=digest(norm)))
    save(out/'artifact_provenance.json',dict(models=records,
        prediction_sha256={p.name:digest(p) for p in sorted((out/'predictions').glob('*.npz'))},
        script_sha256=digest(resolve_path('tools/diagnose_eight_action_groups.py'))))


if __name__=='__main__':
    main()
