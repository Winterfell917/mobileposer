"""Analyze frozen same-action cross-subject confusion matrices; p04 separately."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd

from mobileposer_research.common.paths import resolve_path
from tools.eight_action_group_cv import PARENT
from tools.eight_generalization_cv import SUBJECTS
from tools.eight_subject_cv import digest

OUT='analyses/position-eight-same-action-confusions-20261207-v1'
LABELS=['左腕＋左袋','左腕＋右袋','左腕＋左手持','左腕＋右手持',
        '右腕＋左袋','右腕＋右袋','右腕＋左手持','右腕＋右手持']


def read(p):return json.loads(p.read_text())


def draw(ax,cm,labels,title):
    cm=np.asarray(cm);support=cm.sum(1)
    rate=np.divide(cm,support[:,None],out=np.zeros_like(cm,float),where=support[:,None]>0)*100
    ax.imshow(rate,vmin=0,vmax=100,cmap='Blues')
    for i in range(len(cm)):
        for j in range(len(cm)):
            text=f'{cm[i,j]}\n{rate[i,j]:.1f}%' if support[i] else 'N/A'
            ax.text(j,i,text,ha='center',va='center',fontsize=8,color='white' if rate[i,j]>60 else 'black')
    ax.set(xticks=range(len(cm)),xticklabels=labels,yticks=range(len(cm)),yticklabels=labels,
           xlabel='预测标签',ylabel='真实标签',title=title)
    ax.tick_params(axis='x',rotation=45)


def savefig(fig,path):
    fig.savefig(path.with_suffix('.png'),dpi=180);fig.savefig(path.with_suffix('.pdf'));plt.close(fig)


def main():
    font=FontProperties(fname='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf').get_name()
    plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'axes.unicode_minus':False})
    out=resolve_path(OUT);out.mkdir()
    root=resolve_path(PARENT);models={};boundary={};hashes={}
    for s in SUBJECTS:
        for role,target in [('test_all',models),('p04_all',boundary)]:
            path=root/f'same_actions/test-{s}/evaluations/{role}/metrics_real_live.json'
            target[s]=read(path);hashes[str(path.relative_to(resolve_path('.')))]=digest(path)
    classes=models['p01']['joint_classes']
    cms={key:sum(np.asarray(m[key]) for m in models.values()) for key in ('cm_joint8','cm_watch','cm_phone')}
    total=sum(m['n'] for m in models.values());assert total==24654
    paths=[p for m in models.values() for p in m['by_clip']];assert len(paths)==len(set(paths))==451
    errors={key:sum(m['errors'][key] for m in models.values()) for key in models['p01']['errors']}
    assert sum(errors[k] for k in ('correct','phone_only','watch_only','both_wrong'))==total
    assert int(np.trace(cms['cm_joint8']))==errors['correct']
    fig,ax=plt.subplots(figsize=(11,10),layout='constrained')
    draw(ax,cms['cm_joint8'],LABELS,'跨人同动作｜四折测试合并（451片段，24,654窗口）\n每格：数量／真实类别内比例；p04不计入')
    savefig(fig,out/'01_joint_confusion')
    fig,axes=plt.subplots(1,2,figsize=(12,6),layout='constrained')
    draw(axes[0],cms['cm_watch'],['左腕','右腕'],'手表混淆矩阵')
    draw(axes[1],cms['cm_phone'],['左袋','右袋','左手持','右手持'],'手机混淆矩阵')
    savefig(fig,out/'02_device_confusions')
    for name,data,title in [('03_per_subject',models,'主测试人员'),('04_p04_boundary',boundary,'同一p04边界集；标题人员为模型留出人员')]:
        fig,axes=plt.subplots(2,2,figsize=(18,17),layout='constrained')
        for ax,(s,m) in zip(axes.flat,data.items()):draw(ax,m['cm_joint8'],LABELS,f'{s}｜联合准确率{m["joint_acc"]:.2%}｜{m["n"]}窗口')
        fig.suptitle(title);savefig(fig,out/name)
    directions=[];cells=[];actions=[];per_subject=[]
    for s,m in models.items():
        per_subject.append(dict(subject=s,windows=m['n'],clips=m['n_seq'],watch_acc=m['watch_acc'],phone_acc=m['phone_acc'],joint_acc=m['joint_acc'],**m['errors']))
    for i in range(8):
        for j in range(8):
            n=int(cms['cm_joint8'][i,j]);support=int(cms['cm_joint8'][i].sum())
            affected=[s for s,m in models.items() if m['cm_joint8'][i][j]>0]
            clips=[(s,p,c) for s,m in models.items() for p,c in m['by_clip'].items() if c['cm_joint8'][i][j]>0]
            row=dict(true_combo=classes[i],pred_combo=classes[j],windows=n,true_windows=support,row_percent=100*n/support,
                subjects='+'.join(affected),subject_count=len(affected),clips=len(clips))
            cells.append(row)
            if i!=j and n:
                directions.append(row)
                for action in models['p01']['by_action']:
                    count=sum(m['by_action'][action]['cm_joint8'][i][j] for m in models.values())
                    if count:actions.append(dict(true_combo=classes[i],pred_combo=classes[j],action=action,windows=count,
                        clips=sum(Path(p).parts[-3]==action for s,p,c in clips)))
    directions.sort(key=lambda r:-r['windows'])
    action_summary=[]
    for a in models['p01']['by_action']:
        ms=[m['by_action'][a] for m in models.values()]
        cm=sum(np.asarray(m['cm_joint8']) for m in ms)
        action_summary.append(dict(action=a,windows=int(cm.sum()),wrong=int(cm.sum()-np.trace(cm)),
            person_equal_joint=float(np.mean([m['joint_acc'] for m in ms])),clips=sum(m['n_seq'] for m in ms)))
    for name,rows in [('confusion_cells',cells),('top_error_directions',directions),('direction_by_action',actions),
                      ('per_subject',per_subject),('per_action',action_summary)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False,encoding='utf-8-sig')
    for name,cm in cms.items():pd.DataFrame(cm).to_csv(out/f'{name}.csv',index=False)
    summary=dict(status='complete',windows=total,clips=len(paths),errors=errors,
        pooled_joint=float(np.trace(cms['cm_joint8'])/total),person_equal_joint=float(np.mean([m['joint_acc'] for m in models.values()])),
        phone_wrong=int(cms['cm_phone'].sum()-np.trace(cms['cm_phone'])),
        phone_within_type_side_wrong=int(sum(cms['cm_phone'][i,i^1] for i in range(4))),
        phone_type_wrong=int(sum(cms['cm_phone'][i,j] for i in range(4) for j in range(4) if i//2!=j//2)),
        source_hashes=hashes,note='Four disjoint held-out people pooled; person-equal scores reported separately. p04 four matrices are repeated evaluation, never pooled as independent people.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
    print(json.dumps(summary,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
