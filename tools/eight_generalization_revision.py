"""Apply the user's pre-training action-group revision without changing running jobs."""
import argparse,copy,json
import time
from pathlib import Path
import yaml
from mobileposer_research.common.paths import resolve_path
from tools import eight_generalization_cv as base
from tools.eight_subject_cv import save_json,digest

REVISION=f'{base.RUN}/protocol_revision_01'
NEW='walk_box_squat'
HELD=['WalkingStraight','BoxingAlternateArms','Squats']

def prepare():
    old=base.read(resolve_path(base.RUN)/'suite_manifest.json')
    rows=base.read(resolve_path(base.RUN)/'source_inventory.json')
    jobs=[]
    actions=sorted({r['action'] for r in rows});allowed=[a for a in actions if a not in HELD]
    for prior in old['jobs']:
        if prior['group']!='remaining_six':continue
        assert not resolve_path(prior['run_dir']).exists(),'Superseded job already started'
        j=copy.deepcopy(prior);j['group']=NEW;j['id']=j['id'].replace('remaining_six',NEW)
        j['run_dir']=j['run_dir'].replace('remaining_six',NEW);j['held_actions']=HELD;j['train_actions']=allowed
        pick=lambda ss,aa:[r['path'] for r in rows if r['subject'] in ss and r['action'] in aa]
        tr=pick(j['inner_train_subjects'],allowed);va=pick([j['inner_val_subject']],allowed)
        sets={'selection':(tr,va,[]),'final':(pick(j['train_subjects'],allowed),[],[]),
              'test_all':([],[],pick([j['test_subject']],actions)), 'p04_all':([],[],pick(['p04'],actions)),
              'test_unseen':([],[],pick([j['test_subject']],HELD)),'test_seen':([],[],pick([j['test_subject']],allowed)),
              'p04_unseen':([],[],pick(['p04'],HELD)),'p04_seen':([],[],pick(['p04'],allowed))}
        j['coverage']={}
        for tag,(train,val,test) in sets.items():
            m=base.read(resolve_path(prior['splits'][tag]));m.update(held_actions=HELD,clip_order=train+val+test,
                train_clips=train,val_clips=val,test_clips=test)
            name=prior['splits'][tag].replace('remaining_six',NEW);save_json(resolve_path(name),m);j['splits'][tag]=name
            roles={'selection_train':train,'selection_val':val} if tag=='selection' else {('final_train' if tag=='final' else tag):train+test}
            for role,paths in roles.items():
                subset=[r for r in rows if r['path'] in set(paths)];counts={}
                for r in subset:counts[r['wear']]=counts.get(r['wear'],0)+r['windows']
                assert len(counts)==8 and min(counts.values())>0
                j['coverage'][role]=dict(clips=len(subset),clips_with_windows=sum(r['windows']>0 for r in subset),
                    windows=sum(r['windows'] for r in subset),windows_by_combo=counts)
        for stage,name in prior['configs'].items():
            text=resolve_path(name).read_text().replace('remaining_six',NEW)
            newname=name.replace('remaining_six',NEW);base.write_yaml(resolve_path(newname),yaml.safe_load(text));j['configs'][stage]=newname
        jobs.append(j)
    revised={**old,'jobs':jobs,'action_groups':{NEW:HELD},'revision_reason':'User explicitly requested third held group: walking, boxing, squats; remaining_six never trained'}
    save_json(resolve_path(REVISION)/'suite_manifest.json',revised)
    save_json(resolve_path(REVISION)/'source_inventory.json',rows)
    active={**old,'jobs':[j for j in old['jobs'] if j['group']!='remaining_six']+jobs,
        'action_groups':{'waving':base.GROUPS['waving'],'leg_raises':base.GROUPS['leg_raises'],NEW:HELD},
        'note':'Approved groups 2/2/3 actions. BothArmRaises, ArmsCrossingAcrossTorso, JumpingJacks always remain available for training. p04 boundary only.',
        'supersedes':f'{base.RUN}/suite_manifest.json','superseded_manifest_sha256':digest(resolve_path(base.RUN)/'suite_manifest.json'),
        'revision_manifest':f'{REVISION}/suite_manifest.json'}
    save_json(resolve_path(base.RUN)/'suite_approved_manifest.json',active)
    print('Approved: 4 same-action + 12 cross-action models; third group',HELD)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['prepare','run']);p.add_argument('--job');p.add_argument('--device',default='cuda:0')
    p.add_argument('--after-job',help='Wait for this preceding job to finish before reusing its GPU')
    a=p.parse_args()
    if a.command=='prepare':prepare()
    else:
        if a.after_job:
            pending=resolve_path(base.RUN)/a.after_job/'verification.json'
            deadline=time.monotonic()+3600
            while not pending.exists():
                if time.monotonic()>deadline:raise TimeoutError(f'Preceding job did not complete: {pending}')
                time.sleep(5)
            assert base.read(pending)['status']=='passed'
        approved=base.read(resolve_path(base.RUN)/'suite_approved_manifest.json')
        job=next(j for j in approved['jobs'] if j['id']==a.job)
        assert job['group']==NEW and job['held_actions']==HELD
        run=resolve_path(job['run_dir']);run.mkdir(parents=True,exist_ok=True)
        provenance=run/'action_revision_provenance.json'
        if not provenance.exists():
            save_json(provenance,dict(approved_manifest_sha256=digest(resolve_path(base.RUN)/'suite_approved_manifest.json'),
                revision_script_sha256=digest(Path(__file__).resolve()),held_actions=HELD,
                original_remaining_six_experiment_never_started=True))
            (run/'action_revision_source.py').write_text(Path(__file__).read_text())
        base.RUN=REVISION
        base.run_job(a.job,a.device)
if __name__=='__main__':main()
