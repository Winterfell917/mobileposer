"""Summarize the approved subject/action experiment, including matched-window controls."""
from __future__ import annotations
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch,yaml
from mobileposer_research.common.paths import resolve_path
from tools.eight_generalization_cv import RUN,DATA,SUBJECTS
from tools.eight_subject_cv import digest,save_json

METRICS=['watch_acc','phone_acc','joint_acc','seq_joint_acc','phone_side_acc','phone_type_acc']
def read(p):return json.loads(Path(p).read_text())
def csvwrite(p,rows):
    with p.open('x',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def aggregate(items):
    n=sum(x['n'] for x in items);seq=sum(x['n_seq'] for x in items)
    assert n and seq
    cm=np.sum([x['cm_joint8'] for x in items],axis=0);support=cm.sum(1)
    return {'n':n,'n_seq':seq,**{k:sum(x[k]*(x['n_seq'] if k=='seq_joint_acc' else x['n']) for x in items)/(seq if k=='seq_joint_acc' else n) for k in METRICS},
            'macro_class_recall':float(np.mean(cm.diagonal()[support>0]/support[support>0]))}
def metricsrow(m):return {'n':m['n'],'n_seq':m['n_seq'],**{k:m[k] for k in METRICS},'macro_class_recall':float(np.mean([r for r in m['joint_recall'] if r is not None]))}

def main():
    root=resolve_path(RUN);suite=read(root/'suite_approved_manifest.json');out=root/'comparison'
    if out.exists():raise FileExistsError(out)
    models={};rows=[];conditions=[];boundary=[];comparison=[];summaries={}
    for j in suite['jobs']:
        run=resolve_path(j['run_dir']);v=read(run/'verification.json');assert v['status']=='passed'
        cfg=yaml.safe_load(resolve_path(v['final_config']).read_text());ck=resolve_path(cfg['eval']['checkpoint'])
        assert digest(ck)==v['final_checkpoint_sha256']
        assert cfg['data']['heading_aug']=='uniform_yaw' and cfg['data']['phone_orientation_aug']=='none'
        assert cfg['train']['selection']=='fixed_epochs' and cfg['train']['epochs']==v['epochs']
        split=read(resolve_path(j['splits']['final']));idx=torch.load(resolve_path(cfg['data']['out_dir'])/'real_uwb_index.pt',map_location='cpu',weights_only=False)
        assert not split['val_clips'] and not len(idx['val_index'])
        assert {idx['clip_dirs'][k] for k in idx['train_clip_ids']}==set(split['train_clips'])
        for p in split['train_clips']:
            meta=read(resolve_path(split['source_root'])/p/'meta.json')
            assert meta['subject_id'] in j['train_subjects'] and meta['subject_id']!='p04'
            assert Path(p).parts[-3] not in j['held_actions']
        model={}
        for tag in j['splits']:
            if tag in ('selection','final'):continue
            m=read(run/f'evaluations/{tag}/metrics_real_live.json');assert m['checkpoint_epoch']==v['epochs']
            assert m['n']==j['coverage'][tag]['windows']
            assert m['evaluation_split_sha256']==digest(resolve_path(j['splits'][tag]))
            model[tag]=m
            rows.append({'group':j['group'],'test_subject':j['test_subject'],'train_subjects':'+'.join(j['train_subjects']),
                'inner_val':j['inner_val_subject'],'epochs':v['epochs'],'train_windows':v['train_windows'],'role':tag,**metricsrow(m)})
            for dimension in ['combo','action','clip']:
                for name,item in m['by_'+dimension].items():
                    conditions.append({'group':j['group'],'test_subject':j['test_subject'],'role':tag,'dimension':dimension,'condition':name,**metricsrow(item)})
            if tag.startswith('p04'):
                for typ,ends in [('pocket',('lp','rp')),('hand',('lh','rh'))]:
                    agg=aggregate([v for k,v in m['by_combo'].items() if k.endswith(ends)])
                    boundary.append({'group':j['group'],'model_test_subject':j['test_subject'],'role':tag,'true_phone_type':typ,**agg})
        if j['held_actions']:
            assert set(model['test_unseen']['by_clip']).isdisjoint(model['test_seen']['by_clip'])
            assert set(model['test_all']['by_clip'])==set(model['test_unseen']['by_clip'])|set(model['test_seen']['by_clip'])
        models[j['id']]=model
    for group in ['same_actions',*suite['action_groups']]:
        role='test_all' if group=='same_actions' else 'test_unseen'
        vals=[models[f'{group}/test-{s}'][role] for s in SUBJECTS]
        paths=[p for m in vals for p in m['by_clip']];assert len(paths)==len(set(paths))
        summaries[group]={'primary_role':role,'subject_equal':{k:{'mean':float(np.mean([m[k] for m in vals])),
            'sample_std':float(np.std([m[k] for m in vals],ddof=1)),'min':min(m[k] for m in vals),'max':max(m[k] for m in vals)} for k in METRICS},
            'pooled':aggregate(vals)}
        if group!='same_actions':
            for s in SUBJECTS:
                cross=models[f'{group}/test-{s}']['test_unseen'];base=models[f'same_actions/test-{s}']['test_all']
                paths=set(cross['by_clip']);assert paths<=set(base['by_clip'])
                assert all(base['by_clip'][p]['n']==cross['by_clip'][p]['n'] for p in paths)
                # Equal source, fps, stride and validity masks ensure exact same window identities.
                agg=aggregate([base['by_clip'][p] for p in sorted(paths)])
                comparison.append({'group':group,'test_subject':s,'windows':cross['n'],'clips':cross['n_seq'],
                    'seen_action_training_joint':agg['joint_acc'],'held_action_training_joint':cross['joint_acc'],
                    'delta_joint_pp':100*(cross['joint_acc']-agg['joint_acc']),
                    'seen_action_training_phone':agg['phone_acc'],'held_action_training_phone':cross['phone_acc']})
    out.mkdir();csvwrite(out/'all_evaluations.csv',rows);csvwrite(out/'condition_metrics.csv',conditions)
    csvwrite(out/'p04_boundary_phone_type.csv',boundary);csvwrite(out/'matched_action_comparison.csv',comparison)
    save_json(out/'summary.json',dict(groups=summaries,matched_actions=comparison,protocol=suite['note'],
        approved_manifest_sha256=digest(root/'suite_approved_manifest.json'),jobs=16,
        note='p04 scores are repeated tests of the same person, excluded from primary means. No independent window confidence intervals.'))
    for j in suite['jobs']:
        run=resolve_path(j['run_dir']);dest=run/'summary';dest.mkdir(exist_ok=False)
        fig,axes=plt.subplots(1,3,figsize=(15,4),layout='constrained')
        sel=list(csv.DictReader((run/'selection/logs/train_log.csv').open()))
        final=list(csv.DictReader((run/'final/logs/train_log.csv').open()))
        epochs=[int(r['epoch']) for r in sel];chosen=read(run/'selection_decision.json')['epochs']
        axes[0].plot(epochs,[float(r['train_loss']) for r in sel],label='inner train')
        axes[0].plot(epochs,[float(r['val_loss']) for r in sel],label='inner validation')
        for key in ('watch_acc','phone_acc','joint_acc'):
            axes[1].plot(epochs,[100*float(r[key]) for r in sel],label=key)
        for ax in axes[:2]:ax.axvline(chosen,color='gray',linestyle='--');ax.legend(fontsize=8)
        axes[0].set(title='Inner two-subject training / one-subject validation',xlabel='Epoch',ylabel='Loss')
        axes[1].set(title=f'Selected E={chosen}, no outer test used',xlabel='Epoch',ylabel='Validation accuracy (%)')
        axes[2].plot([int(r['epoch']) for r in final],[float(r['train_loss']) for r in final])
        axes[2].set(title='Fresh all-three-subject refit (no validation)',xlabel='Epoch',ylabel='Training loss')
        fig.savefig(dest/'training_curves.png',dpi=160);plt.close(fig)
        for role in ['test_all','p04_all']+(['test_unseen'] if j['held_actions'] else []):
            m=models[j['id']][role];cm=np.asarray(m['cm_joint8']);den=cm.sum(1,keepdims=True)
            rates=np.divide(cm,den,out=np.zeros_like(cm,dtype=float),where=den!=0)*100
            fig,ax=plt.subplots(figsize=(9,8),layout='constrained');im=ax.imshow(rates,vmin=0,vmax=100,cmap='Blues')
            for i in range(8):
                for k in range(8):ax.text(k,i,f'{cm[i,k]}\n{rates[i,k]:.1f}%',ha='center',va='center',fontsize=7,color='white' if rates[i,k]>55 else 'black')
            ax.set(xticks=range(8),xticklabels=m['joint_classes'],yticks=range(8),yticklabels=m['joint_classes'],
                xlabel='Predicted',ylabel='True',title=f'{j["id"]} | {role} | joint={m["joint_acc"]:.2%}')
            ax.tick_params(axis='x',rotation=45);fig.colorbar(im,ax=ax,label='Row recall (%)')
            fig.savefig(dest/f'{role}_joint_confusion.png',dpi=160);plt.close(fig)
    # Primary results by group and test person.
    fig,axes=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for ax,(group,summ) in zip(axes.flat,summaries.items()):
        role=summ['primary_role'];x=np.arange(4)
        for k,(metric,color) in enumerate([('watch_acc','#6f91a0'),('phone_acc','#6c9054'),('joint_acc','#6651c8')]):
            vals=[models[f'{group}/test-{s}'][role][metric]*100 for s in SUBJECTS]
            bars=ax.bar(x+(k-1)*.25,vals,width=.25,label=metric,color=color);ax.bar_label(bars,fmt='%.1f',fontsize=7)
        ax.set(title=group,xticks=x,xticklabels=SUBJECTS,ylim=(0,108),ylabel='Accuracy (%)');ax.grid(axis='y',alpha=.2)
    axes[0,0].legend(fontsize=8,loc='lower right');fig.savefig(out/'primary_accuracy.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,5),layout='constrained');x=np.arange(len(comparison))
    for off,key,label,color in [(-.18,'seen_action_training_joint','Action seen during training','#7c9ba9'),(.18,'held_action_training_joint','Action held out from training','#6651c8')]:
        bars=ax.bar(x+off,[r[key]*100 for r in comparison],width=.36,label=label,color=color);ax.bar_label(bars,fmt='%.1f',fontsize=7)
    ax.set(xticks=x,xticklabels=[r['group']+'\n'+r['test_subject'] for r in comparison],ylabel='Joint accuracy (%)',ylim=(0,110),title='Exactly matched held-out action test windows');ax.tick_params(axis='x',labelsize=7);ax.legend();fig.savefig(out/'matched_action_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    for ax,typ in zip(axes,['pocket','hand']):
        for group in summaries:
            rr=[r for r in boundary if r['group']==group and r['role']=='p04_all' and r['true_phone_type']==typ]
            rr.sort(key=lambda r:r['model_test_subject']);ax.plot(SUBJECTS,[r['phone_acc']*100 for r in rr],marker='o',label=group)
        ax.set(title=f'p04 true {typ}: phone four-class accuracy',ylim=(0,105),xlabel='Training excludes this main test subject',ylabel='Accuracy (%)');ax.grid(alpha=.2)
    axes[1].legend(fontsize=8);fig.savefig(out/'p04_boundary.png',dpi=180);plt.close(fig)
    text=['# p1235人员/动作泛化实验结果','','[实验设计](../../../docs/eight_p1235_generalization_2026-12-07.md)；16个最终模型均完成，p04从未参与训练、归一化或选模。',
          '', '| 实验 | 主测试范围 | 人员等权手表 | 人员等权手机 | 人员等权联合 | 联合范围 | 窗口/片段 |', '|---|---|---:|---:|---:|---|---|']
    for group,v in summaries.items():
        a=v['subject_equal'];p=v['pooled'];text.append(f"|{group}|{v['primary_role']}|{a['watch_acc']['mean']:.2%}|{a['phone_acc']['mean']:.2%}|{a['joint_acc']['mean']:.2%}|{a['joint_acc']['min']:.2%}–{a['joint_acc']['max']:.2%}|{p['n']}/{p['n_seq']}|")
    text+=['','## 分人员联合准确率','','| 测试人员 | 同动作全部 | 未见挥手 | 未见抬腿 | 未见走路/出拳/深蹲 |','|---|---:|---:|---:|---:|']
    for s in SUBJECTS:
        values=[models[f'{g}/test-{s}']['test_all' if g=='same_actions' else 'test_unseen']['joint_acc'] for g in summaries]
        text.append('|'+s+'|'+'|'.join(f'{v:.2%}' for v in values)+'|')
    text+=['','## 同一批动作窗口的对照（人员等权）','','| 留出动作 | 训练见过这些动作 | 训练未见这些动作 | 差值（百分点） |','|---|---:|---:|---:|']
    for group in suite['action_groups']:
        rr=[r for r in comparison if r['group']==group]
        text.append(f"|{group}|{np.mean([r['seen_action_training_joint'] for r in rr]):.2%}|{np.mean([r['held_action_training_joint'] for r in rr]):.2%}|{np.mean([r['delta_joint_pp'] for r in rr]):+.2f}|")
    text+=['','## p04边界：同动作训练模型','','| 主测试留出人员 | p04联合 | p04真实口袋：手机四分类 | p04真实手持：手机四分类 |','|---|---:|---:|---:|']
    for s in SUBJECTS:
        b=[r for r in boundary if r['group']=='same_actions' and r['model_test_subject']==s and r['role']=='p04_all']
        vals={r['true_phone_type']:r['phone_acc'] for r in b}
        text.append(f"|{s}|{models[f'same_actions/test-{s}']['p04_all']['joint_acc']:.2%}|{vals['pocket']:.2%}|{vals['hand']:.2%}|")
    text+=['','同动作实验和跨动作实验的主测试窗口不同，必须使用[同窗口对照](comparison/matched_action_comparison.csv)评估留出动作后的变化。',
           '![主结果](comparison/primary_accuracy.png)','![同窗口对照](comparison/matched_action_comparison.png)','![p04边界](comparison/p04_boundary.png)',
           '', '## 使用限制','',
           '- p04是同一人员的反复边界测试，不混入主人员均值。口袋与手持单列。',
           '- 三组分别留出2/2/3种动作，训练样本量也变化；性能差不能全部归因动作语义。',
           '- 仅seed42，内层为固定单一验证人员；无独立真实换方向测试，不能据此单独证明yaw增益。',
           '- 位置分类使用a_M、R_MS、UWB，不输入RSB；p04口袋条件差异是已知因素，不意味着唯一因果解释。',
           '- 手机朝向增强为none。原五人五折实验和数据保持独立。',
           '', '## 明细','', '[全评测表](comparison/all_evaluations.csv) · [条件统计](comparison/condition_metrics.csv) · [p04口袋/手持](comparison/p04_boundary_phone_type.csv)']
    (root/'README.md').write_text('\n'.join(text)+'\n')
    save_json(root/'completion.json',dict(status='complete',verified_jobs=16,approved_manifest_sha256=digest(root/'suite_approved_manifest.json'),summary=f'{RUN}/comparison/summary.json'))
    print(json.dumps(summaries,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
