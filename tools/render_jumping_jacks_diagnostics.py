"""Render frozen jumping-jack predictions and physical time series, without inference."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip
from mobileposer_research.position.placement import EIGHT_PROTOCOL
from tools.diagnose_eight_action_groups import OUT, describe_windows
from tools.eight_generalization_cv import DATA
from tools.eight_subject_cv import digest

DEST = OUT + '/jumping_jacks_curves_v1'
NAMES = {'lw_lp':'左腕＋左袋','lw_rp':'左腕＋右袋','lw_lh':'左腕＋左手持',
         'lw_rh':'左腕＋右手持','rw_lp':'右腕＋左袋','rw_rp':'右腕＋右袋',
         'rw_lh':'右腕＋左手持','rw_rh':'右腕＋右手持'}


def render_column(axes, row, data, baseline, ref, clip, windows):
    path=row.condition
    ids=np.flatnonzero(data['path']==path)
    lookup={(p,int(t)):i for i,(p,t) in enumerate(zip(baseline['path'],baseline['start']))}
    bi=np.array([lookup[path,int(t)] for t in data['start'][ids]])
    starts=data['start'][ids];t=(starts+45)/30
    assert np.array_equal(starts,windows.start.to_numpy())
    pp=data['phone_prob'][ids].argmax(1);pw=data['watch_prob'][ids].argmax(1)
    bp=baseline['phone_prob'][bi].argmax(1);bw=baseline['watch_prob'][bi].argmax(1)
    assert np.array_equal(pp,windows.holdout_phone) and np.array_equal(pw,windows.holdout_watch)
    assert np.array_equal(bp,windows.baseline_phone) and np.array_equal(bw,windows.baseline_watch)
    good=(pw==clip['y_watch'])&(pp==clip['y_phone'])
    before=(bw==clip['y_watch'])&(bp==clip['y_phone'])
    assert int(good.sum())==round(row.holdout_joint*len(ids))
    raw_t=np.arange(clip['n_frames'])/30
    lost=before&~good
    # Merge adjacent center-display cells. This is not the full 3-second window span.
    spans=[]
    for center in t[lost]:
        if spans and abs(center-.25-spans[-1][1])<1e-6:spans[-1][1]=center+.25
        else:spans.append([center-.25,center+.25])
    for ax,truth,b,h,labels,ylabel in [(axes[0],clip['y_phone'],bp,pp,['左袋','右袋','左手持','右手持'],'手机位置'),
                                       (axes[1],clip['y_watch'],bw,pw,['左腕','右腕'],'手表位置')]:
        for a,z in spans:ax.axvspan(a,z,color='#e89d91',alpha=.25,lw=0)
        ax.step(t,b,where='mid',color='#777777',ls='--',lw=2.1,zorder=3)
        ax.step(t,h,where='mid',color='#5747d5',lw=1.7,zorder=4)
        ax.axhline(truth,color='black',ls=':',lw=2,zorder=5)
        ax.set(yticks=range(len(labels)),yticklabels=labels,ylabel=ylabel,ylim=(-.3,len(labels)-.7))
    axes[0].set_title(f"{row.subject}｜{NAMES[row.combo]}｜{Path(path).name.rsplit('_',1)[-1]}\n联合准确率：全动作 {row.baseline_joint:.1%} → 留出 {row.holdout_joint:.1%}；回退 {row.lost}/{row.windows}",fontsize=11)
    uwb=clip['uwb'].numpy().copy();valid=clip['valid'].numpy();uwb[~valid]=np.nan
    feature=describe_windows(clip,starts)
    q=ref.loc['uwb_mean']
    axes[2].axhspan(q.q05,q.q95,color='#e6c57f',alpha=.20,label='训练窗口均值5%–95%')
    axes[2].plot(raw_t,uwb,color='#17888d',lw=.9,label='30Hz保持的UWB')
    axes[2].plot(t,feature[:,5],color='#12545a',lw=1.5,label='3秒窗口均值')
    axes[2].set(ylabel='UWB距离（米）');axes[2].legend(loc='upper right',fontsize=7,ncol=2)
    for ax,device,feature_index,name in [(axes[3],'p',1,'手机'),(axes[4],'w',0,'手表')]:
        acc=clip['acc_'+device].numpy().copy();acc[~valid]=np.nan
        for k,(axis,color) in enumerate(zip('XYZ',['#477ab5','#d48a35','#58a168'])):
            ax.plot(raw_t,acc[:,k],label=axis,color=color,lw=.7,alpha=.85)
        ax.plot(t,feature[:,feature_index],color='black',lw=1.5,label='3秒幅值RMS')
        ax.set(ylabel=f'{name}加速度 a_M\n（m/s²）');ax.legend(loc='upper right',fontsize=7,ncol=4)
    for ax in axes:ax.grid(alpha=.18);ax.set_xlim(0,raw_t[-1])
    axes[-1].set_xlabel('距导出片段起点的时间（秒）；预测标在3秒窗口中心，步长0.5秒')


def main():
    font=FontProperties(fname='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf').get_name()
    plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.unicode_minus':False,'font.size':9})
    root=resolve_path(OUT);out=resolve_path(DEST)
    out.mkdir();(out/'all_clips').mkdir();(out/'paired_comparisons').mkdir()
    df=pd.read_csv(root/'paired_windows_features.csv');df=df[df.group=='g08_jumping_jacks']
    cases=pd.read_csv(root/'clip_pairs.csv');cases=cases[cases.group=='g08_jumping_jacks'].sort_values(['subject','combo','condition'])
    refs=pd.read_csv(root/'training_feature_reference.csv');refs=refs[refs.group=='g08_jumping_jacks']
    provenance=json.loads((root/'artifact_provenance.json').read_text())['prediction_sha256']
    hashes=json.loads((root/'source_hashes.json').read_text())
    predictions={};baselines={};clips={};source=resolve_path(f'data/processed/position/{DATA}')
    for s in sorted(cases.subject.unique()):
        for dest,name in [(predictions,f'g08_jumping_jacks_{s}.npz'),(baselines,f'baseline_{s}.npz')]:
            p=root/'predictions'/name;assert digest(p)==provenance[name]
            with np.load(p) as z:dest[s]={k:z[k] for k in z.files}
    def column(axes,row):
        path=source/row.condition
        if row.condition not in clips:
            for name in ('labels.pt','meta.json'):
                rel=(path/name).relative_to(resolve_path('.')).as_posix()
                assert digest(path/name)==hashes[rel]
            clips[row.condition]=load_live_clip(path,placement_protocol=EIGHT_PROTOCOL)
        ref=refs[(refs.subject==row.subject)&(refs.combo==row.combo)].set_index('feature')
        windows=df[df['clip']==row.condition].sort_values('start')
        render_column(axes,row,predictions[row.subject],baselines[row.subject],ref,clips[row.condition],windows)
    def finish(fig,path,title):
        fig.suptitle(title,fontsize=15,y=.996)
        handles=[Line2D([],[],color='black',ls=':',lw=2,label='真实标签'),
                 Line2D([],[],color='#777777',ls='--',lw=2,label='全动作训练模型'),
                 Line2D([],[],color='#5747d5',lw=2,label='留出开合跳训练模型'),
                 Patch(facecolor='#e89d91',alpha=.3,label='全动作判对→留出判错')]
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.973),ncol=4,fontsize=9,frameon=False)
        fig.subplots_adjust(top=.91,bottom=.065,hspace=.19,wspace=.17)
        fig.savefig(path.with_suffix('.png'),dpi=160)
        fig.savefig(path.with_suffix('.pdf'))
        plt.close(fig)
    records=[]
    for _,row in cases.iterrows():
        fig,axes=plt.subplots(5,1,figsize=(14,11),sharex=True,gridspec_kw={'height_ratios':[1.2,.85,1.2,1.5,1.5]})
        column(axes,row)
        name=f'{row.subject}_{row.combo}_{Path(row.condition).name.rsplit("_",1)[-1]}'
        path=out/'all_clips'/name
        finish(fig,path,'开合跳｜位置预测、UWB与两设备加速度')
        records.append(dict(subject=row.subject,combo=row.combo,clip=row.condition,windows=int(row.windows),
                            baseline_joint=row.baseline_joint,holdout_joint=row.holdout_joint,lost=int(row.lost),
                            png=path.with_suffix('.png').relative_to(out).as_posix()))
    # Each comparison holds person and action fixed; placement changes are explicit.
    pairs=[('01_左袋误判右袋','p02','lw_lp','lw_rp'),
           ('02_右腕误判左腕','p05','rw_rh','lw_rh'),
           ('03_异侧手持镜像错','p02','rw_lh','lw_rh'),
           ('04_左手持误判右手持','p02','lw_lh','lw_rh'),
           ('05_右袋条件下手表误判','p03','rw_rp','lw_rp')]
    selected=[]
    for label,person,left,right in pairs:
        chosen=[]
        for combo in (left,right):
            options=cases[(cases.subject==person)&(cases.combo==combo)].sort_values('condition')
            chosen.append(options.iloc[0])
        fig,axes=plt.subplots(5,2,figsize=(21,11),sharex='col',gridspec_kw={'height_ratios':[1.2,.85,1.2,1.5,1.5]})
        for k,row in enumerate(chosen):column(axes[:,k],row)
        # Same y scales permit physical amplitude comparison; no time alignment between repetitions assumed.
        for i in (2,3,4):
            low=min(ax.get_ylim()[0] for ax in axes[i]);high=max(ax.get_ylim()[1] for ax in axes[i])
            for ax in axes[i]:ax.set_ylim(low,high)
        path=out/'paired_comparisons'/label
        finish(fig,path,f'开合跳对照｜{label[3:]}｜同一受试者，不同佩戴配置')
        selected.append(dict(comparison=label,subject=person,left_clip=chosen[0].condition,right_clip=chosen[1].condition,
            png=path.with_suffix('.png').relative_to(out).as_posix()))
    pd.DataFrame(records).to_csv(out/'clip_index.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(selected).to_csv(out/'comparison_index.csv',index=False,encoding='utf-8-sig')
    (out/'completion.json').write_text(json.dumps(dict(status='complete',clip_figures=len(records),comparison_figures=len(selected),
        formats=['png','pdf'],source_windows=len(df),prediction_hashes_verified=True,source_hashes_verified=True,
        note='No re-inference or training. 5 aligned rows per clip; paired panels are separate recordings, not phase aligned.'),indent=2))
    print(json.dumps(selected,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
