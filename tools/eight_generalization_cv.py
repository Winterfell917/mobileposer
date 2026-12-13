"""Frozen p01/02/03/05 subject/action experiments; p04 boundary only.

Two stages: inner 2/1 subject selection, then all-three-subject fixed-epoch refit.
No test or p04 data enter selection or normalization. Existing datasets immutable.
"""
from __future__ import annotations
import argparse, copy, csv, json, os, subprocess, sys, tarfile
from collections import Counter
from pathlib import Path
import yaml
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.placement import EIGHT_PROTOCOL, placement_metadata
from tools.eight_subject_cv import BASE_CONFIG, DATA, digest, save_json

FAMILY='position-eight-p1235-generalization-yaw-s42-20261207-v1'
RUN=f'runs/position/{FAMILY}'
CACHE='data/processed/position/eight_p1235_generalization_yaw_s42_20261207_v1'
SUBJECTS=['p01','p02','p03','p05']
GROUPS={'waving':['WavingLeft','WavingRight'], 'leg_raises':['LeftLegRaises','RightLegRaises'],
        'remaining_six':['WalkingStraight','BothArmRaises','ArmsCrossingAcrossTorso','BoxingAlternateArms','Squats','JumpingJacks']}

def read(p): return json.loads(Path(p).read_text())
def write_yaml(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f: yaml.safe_dump(v,f,sort_keys=False,allow_unicode=True)

def membership():
    clean=resolve_path(f'data/processed/position/{DATA}');rows=[];hashes={}
    from mobileposer_research.position.data.live import load_live_clip,build_live_index
    for part in ['development','external_test']:
        name=f'registry/splits/{DATA}_{part}.json';m=read(resolve_path(name));hashes[name]=digest(resolve_path(name))
        for rel in m['clip_order']:
            path=resolve_path(m['source_root'])/rel;meta=read(path/'meta.json')
            clip=load_live_clip(path,placement_protocol=EIGHT_PROTOCOL)
            idx,_,_=build_live_index([clip],90,15)
            rows.append(dict(path=path.relative_to(clean).as_posix(),subject=meta['subject_id'],
                action=clip['action'],wear=meta['wear'],session=meta['recording_session_id'],
                windows=len(idx),y_watch=clip['y_watch'],y_phone=clip['y_phone'],
                labels_sha256=digest(path/'labels.pt'),meta_sha256=digest(path/'meta.json')))
    assert len(rows)==528 and len({r['session'] for r in rows})==528
    assert set(r['action'] for r in rows)==set(sum(GROUPS.values(),[]))
    return clean,rows,hashes

def prepare():
    family=resolve_path(RUN)
    if family.exists():raise FileExistsError(family)
    clean,rows,hashes=membership();root=resolve_path('.')
    base=yaml.safe_load(resolve_path(BASE_CONFIG).read_text())
    family.mkdir(parents=True)
    save_json(family/'source_inventory.json',rows)
    jobs=[];actions=sorted(set(r['action'] for r in rows))
    for group in ['same_actions',*GROUPS]:
        held=[] if group=='same_actions' else GROUPS[group]
        allowed=[a for a in actions if a not in held]
        for i,test in enumerate(SUBJECTS):
            train=[s for s in SUBJECTS if s!=test];val=SUBJECTS[(i+1)%4]
            inner=[s for s in train if s!=val]
            ident=f'{group}/test-{test}';run=f'{RUN}/{ident}'
            pick=lambda ss,aa:[r['path'] for r in rows if r['subject'] in ss and r['action'] in aa]
            selection_train=pick(inner,allowed);selection_val=pick([val],allowed);final_train=pick(train,allowed)
            evaluations={'test_all':pick([test],actions),'p04_all':pick(['p04'],actions)}
            if held:
                evaluations.update(test_unseen=pick([test],held),test_seen=pick([test],allowed),
                                   p04_unseen=pick(['p04'],held),p04_seen=pick(['p04'],allowed))
            assert set(selection_train).isdisjoint(selection_val)
            assert set(final_train)==set(selection_train+selection_val)
            assert set(final_train).isdisjoint(evaluations['test_all']+evaluations['p04_all'])
            coverage={}
            for key,paths in {'selection_train':selection_train,'selection_val':selection_val,'final_train':final_train,**evaluations}.items():
                subset=[r for r in rows if r['path'] in set(paths)]
                counts=Counter({})
                for r in subset:counts[r['wear']]+=r['windows']
                if len(counts)!=8 or min(counts.values())<=0:raise ValueError((ident,key,counts))
                coverage[key]={'clips':len(subset),'clips_with_windows':sum(r['windows']>0 for r in subset),
                              'windows':sum(r['windows'] for r in subset),'windows_by_combo':dict(counts)}
            common={**placement_metadata(EIGHT_PROTOCOL),'dataset_id':DATA,'source_root':clean.relative_to(root).as_posix(),
                    'source_manifests_sha256':hashes,'train_subjects':train,'test_subject':test,
                    'boundary_subject':'p04','held_actions':held}
            splits={}
            for tag,tr,va,te in [('selection',selection_train,selection_val,[]),('final',final_train,[],[])]+[(k,[],[],v) for k,v in evaluations.items()]:
                name=f'registry/splits/eight_p1235_yaw_20261207_v1/{ident}/{tag}.json'
                save_json(resolve_path(name),{**common,'clip_order':tr+va+te,'train_clips':tr,'val_clips':va,'test_clips':te})
                splits[tag]=name
            configs={}
            for stage in ['selection','final']:
                cfg=copy.deepcopy(base);stage_run=f'{run}/{stage}'
                cfg['experiment']['name']=f'{FAMILY}-{group}-{test}-{stage}'
                cfg['data'].update(subject_id='_'.join(train),raw_real_uwb_dir=common['source_root'],split_manifest=splits[stage],
                    out_dir=f'{CACHE}/{ident}/{stage}',heading_aug='uniform_yaw',phone_orientation_aug='none')
                cfg['train'].update(run_dir=stage_run,ckpt_dir=f'{stage_run}/checkpoints',log_dir=f'{stage_run}/logs',
                    num_workers=2,selection='best_joint_acc' if stage=='selection' else 'fixed_epochs')
                cfg['eval'].update(checkpoint=f'{stage_run}/checkpoints/'+('best_joint_acc.pt' if stage=='selection' else 'final.pt'),
                    log_dir=f'{stage_run}/evaluations')
                if stage=='final':
                    cfg['train'].update(epochs=0,epoch_selection_source=f'{run}/selection_decision.json')
                    cfg['template_only']=True
                name=f'configs/position/eight_p1235_yaw_20261207_v1/{ident}/{stage}'+('_template' if stage=='final' else '')+'.yaml'
                write_yaml(resolve_path(name),cfg);configs[stage]=name
            jobs.append(dict(id=ident,group=group,test_subject=test,train_subjects=train,inner_train_subjects=inner,
                inner_val_subject=val,held_actions=held,train_actions=allowed,run_dir=run,configs=configs,splits=splits,coverage=coverage))
    save_json(family/'suite_manifest.json',dict(id=FAMILY,protocol='2/1 inner selection, 3-subject train-all refit, held subject test; p04 boundary only',
        seed=42,max_selection_epochs=60,phone_orientation_aug='none',heading_aug='uniform_yaw',
        source_manifests_sha256=hashes,jobs=jobs,action_groups=GROUPS,
        note='Three action groups have sizes 2/2/6. Report separately; p04 repeats across models and must not be counted as new independent subjects.'))
    with resolve_path('registry/experiments/position.yaml').open('a') as f:
        f.write('\n'+yaml.safe_dump({'eight_p1235_generalization_yaw_20261207_v1':dict(id=FAMILY,status='prepared',
            run_dir=RUN,manifest=f'{RUN}/suite_manifest.json',placement_protocol=EIGHT_PROTOCOL,source_dataset=DATA,
            boundary_subject='p04',seed=42,report='docs/eight_p1235_generalization_2026-12-07.md')},sort_keys=False))
    path=resolve_path('registry/datasets/real_uwb.yaml');txt=path.read_text()
    entry=yaml.safe_dump({'eight_p1235_generalization_yaw_s42_20261207_v1':dict(placement_protocol=EIGHT_PROTOCOL,
        source_dataset=DATA,status='frozen_subject_action_views',cache=CACHE,experiment_manifest=f'{RUN}/suite_manifest.json',
        normalization_source='Selection: two training subjects; refit: all three allowed training subjects; never held actions or p04')},sort_keys=False)
    path.write_text(txt.replace('datasets:\n','datasets:\n'+''.join('  '+line+'\n' for line in entry.splitlines()),1))
    print(json.dumps([{'id':j['id'],'coverage':j['coverage']} for j in jobs],indent=2))

def verify_index(cfg,expected,rows):
    import torch
    cache=resolve_path(cfg['data']['out_dir']);idx=torch.load(cache/'real_uwb_index.pt',weights_only=False,map_location='cpu')
    actual=[idx['clip_dirs'][i] for i in idx['train_clip_ids']]
    assert set(actual)==set(expected['train_clips'])
    assert {idx['clip_dirs'][i] for i in idx['val_clip_ids']}==set(expected['val_clips'])
    assert len(idx['train_index'])==sum(r['windows'] for r in rows if r['path'] in set(actual))
    return idx

def run_job(ident,device, *, family_dir=None):
    import torch
    root=resolve_path('.');family=resolve_path(family_dir or RUN);suite=read(family/'suite_manifest.json')
    job=next(j for j in suite['jobs'] if j['id']==ident);run=resolve_path(job['run_dir']);run.mkdir(parents=True,exist_ok=True)
    if (run/'verification.json').exists():raise FileExistsError('Completed job must not be overwritten: '+ident)
    inventory=read(family/'source_inventory.json')
    for name,sha in suite['source_manifests_sha256'].items():assert digest(resolve_path(name))==sha
    used=set().union(*(set(read(resolve_path(s))['clip_order']) for s in job['splits'].values()))
    clean=resolve_path(f'data/processed/position/{DATA}')
    for r in inventory:
        if r['path'] in used:
            assert digest(clean/r['path']/'labels.pt')==r['labels_sha256']
            assert digest(clean/r['path']/'meta.json')==r['meta_sha256']
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sources=list((root/'mobileposer_research/position').rglob('*.py'))+list((root/'mobileposer_research/common').rglob('*.py'))+[Path(__file__).resolve()]
    hashes={p.relative_to(root).as_posix():digest(p) for p in sources}
    provenance=run/'execution_provenance.json'
    if provenance.exists():assert read(provenance)['source_sha256']==hashes
    else:
        with tarfile.open(run/'source_snapshot.tar.gz','x:gz') as tar:
            for p in sources:tar.add(p,arcname=p.relative_to(root))
        save_json(provenance,dict(source_sha256=hashes,device=device,git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=root).strip(),
            split_sha256={k:digest(resolve_path(v)) for k,v in job['splits'].items()}))
    def call(module,args,log):
        print(f'{ident}: {module} {args}',flush=True)
        with (run/log).open('x') as f:subprocess.run([sys.executable,'-u','-m',module,*args],cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    def stage(cfgname,tag):
        cfg=yaml.safe_load(resolve_path(cfgname).read_text());cache=resolve_path(cfg['data']['out_dir'])
        if not (cache/'augmentation_manifest.json').exists():call('mobileposer_research.position.data.build_real_uwb',['--config',cfgname],f'{tag}_build.log')
        idx=verify_index(cfg,read(resolve_path(cfg['data']['split_manifest'])),inventory)
        last=resolve_path(cfg['train']['ckpt_dir'])/'last.pt'
        if last.exists():
            ck=torch.load(last,map_location='cpu',weights_only=False)
            assert ck['epoch']==cfg['train']['epochs'],'Interrupted partial training: do not silently resume model-only'
        else:call('mobileposer_research.position.train',['--config',cfgname,'--device',device],f'{tag}_train.log')
        rows=list(csv.DictReader((resolve_path(cfg['train']['log_dir'])/'train_log.csv').open()))
        assert [int(r['epoch']) for r in rows]==list(range(1,cfg['train']['epochs']+1))
        return cfg,idx
    sel,sel_idx=stage(job['configs']['selection'],'selection')
    best=torch.load(resolve_path(sel['eval']['checkpoint']),map_location='cpu',weights_only=False)
    chosen=int(best['epoch']);assert 1<=chosen<=60
    decision=run/'selection_decision.json'
    if not decision.exists():save_json(decision,dict(epochs=chosen,selection_checkpoint=sel['eval']['checkpoint'],
        selection_checkpoint_sha256=digest(resolve_path(sel['eval']['checkpoint'])),validation_joint=best['metrics']['joint_acc'],
        inner_train=job['inner_train_subjects'],inner_validation=job['inner_val_subject'],
        held_actions=job['held_actions'],test_or_p04_used=False,rule='first maximum validation joint accuracy, up to 60 epochs'))
    else:assert read(decision)['epochs']==chosen
    finalname=job['configs']['final'].replace('_template.yaml','.yaml')
    finalcfg=yaml.safe_load(resolve_path(job['configs']['final']).read_text());finalcfg.pop('template_only');finalcfg['train']['epochs']=chosen
    if not resolve_path(finalname).exists():write_yaml(resolve_path(finalname),finalcfg)
    else:assert yaml.safe_load(resolve_path(finalname).read_text())==finalcfg
    final,idx=stage(finalname,'final')
    assert not len(idx['val_index'])
    results={}
    for tag,split in job['splits'].items():
        if tag in ('selection','final'):continue
        out=f"{job['run_dir']}/evaluations/{tag}";metrics=resolve_path(out)/'metrics_real_live.json'
        if not metrics.exists():call('mobileposer_research.position.evaluate_real',['--config',finalname,'--split','live',
            '--live-dir',final['data']['raw_real_uwb_dir'],'--split-manifest',split,'--output-dir',out,'--device',device],f'eval_{tag}.log')
        m=read(metrics);frozen=read(resolve_path(split));expected={str(resolve_path(frozen['source_root'])/p) for p in frozen['test_clips']}
        assert {c['path'] for c in m['coverage']['clips']}==expected
        assert m['n']==job['coverage'][tag]['windows'] and m['checkpoint_epoch']==chosen
        assert m['evaluation_split_sha256']==digest(resolve_path(split))
        assert read(resolve_path(out)/'protocol_audit_real_live.json')['n_errors']==0
        results[tag]={k:m[k] for k in ('n','n_seq','watch_acc','phone_acc','joint_acc','seq_joint_acc')}
    assert all(digest(resolve_path(p))==sha for p,sha in hashes.items())
    save_json(run/'verification.json',dict(status='passed',epochs=chosen,final_config=finalname,
        final_checkpoint_sha256=digest(resolve_path(final['eval']['checkpoint'])),train_windows=len(idx['train_index']),
        selection_train_windows=len(sel_idx['train_index']),selection_val_windows=len(sel_idx['val_index']),
        cache_sha256={stage:{name:digest(resolve_path(cfg['data']['out_dir'])/name) for name in ('norm_stats.pt','real_uwb_index.pt')} for stage,cfg in [('selection',sel),('final',final)]},
        final_training_all_three_subjects=True,p04_excluded_from_all_training_and_selection=True,
        held_actions_excluded_from_all_training_and_selection=True,results=results))
    print(ident,'complete',json.dumps(results),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run']);p.add_argument('--job');p.add_argument('--device',default='cuda:3');a=p.parse_args()
    if a.command=='prepare':prepare()
    else:run_job(a.job,a.device)
if __name__=='__main__':main()
