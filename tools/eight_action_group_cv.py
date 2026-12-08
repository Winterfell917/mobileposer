"""Eight action-family holdouts, four held-out people; reuse two audited families."""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path

import yaml

from mobileposer_research.common.paths import resolve_path
from tools import eight_generalization_cv as base
from tools.eight_subject_cv import digest, save_json

PARENT = base.RUN
RUN = f'{PARENT}/action_groups_v2'
KEY = 'eight_p1235_action_groups_yaw_20261207_v2'
GROUPS = {
    'g01_walking': ['WalkingStraight'],
    'g02_waving': ['WavingLeft', 'WavingRight'],
    'g03_arm_raises': ['BothArmRaises'],
    'g04_arm_crossing': ['ArmsCrossingAcrossTorso'],
    'g05_boxing': ['BoxingAlternateArms'],
    'g06_leg_raises': ['LeftLegRaises', 'RightLegRaises'],
    'g07_squats': ['Squats'],
    'g08_jumping_jacks': ['JumpingJacks'],
}
REUSE = {'g02_waving': 'waving', 'g06_leg_raises': 'leg_raises'}


def sets_for(job, rows, actions):
    held = job['held_actions']
    allowed = [a for a in actions if a not in held]
    def pick(subjects, selected):
        return [r['path'] for r in rows if r['subject'] in subjects and r['action'] in selected]
    return {
        'selection': (pick(job['inner_train_subjects'], allowed), pick([job['inner_val_subject']], allowed), []),
        'final': (pick(job['train_subjects'], allowed), [], []),
        'test_all': ([], [], pick([job['test_subject']], actions)),
        'p04_all': ([], [], pick(['p04'], actions)),
        'test_unseen': ([], [], pick([job['test_subject']], held)),
        'test_seen': ([], [], pick([job['test_subject']], allowed)),
        'p04_unseen': ([], [], pick(['p04'], held)),
        'p04_seen': ([], [], pick(['p04'], allowed)),
    }


def audit_reuse(job, sets):
    run = resolve_path(job['run_dir'])
    verified = base.read(run / 'verification.json')
    assert verified['status'] == 'passed'
    artifacts = {}
    for tag, role_lists in sets.items():
        split = base.read(resolve_path(job['splits'][tag]))
        assert split['held_actions'] == job['held_actions']
        for field, expected in zip(('train_clips', 'val_clips', 'test_clips'), role_lists):
            assert split[field] == expected, (job['id'], tag, field)
        artifacts[job['splits'][tag]] = digest(resolve_path(job['splits'][tag]))
        if tag not in ('selection', 'final'):
            metric = run / f'evaluations/{tag}/metrics_real_live.json'
            m = base.read(metric)
            assert m['evaluation_split_sha256'] == artifacts[job['splits'][tag]]
            assert m['checkpoint_epoch'] == verified['epochs']
            artifacts[metric.relative_to(resolve_path('.')).as_posix()] = digest(metric)
    for stage in ('selection', 'final'):
        name = job['configs']['selection'] if stage == 'selection' else verified['final_config']
        cfg = yaml.safe_load(resolve_path(name).read_text())
        assert cfg['experiment']['seed'] == 42
        assert cfg['data']['heading_aug'] == 'uniform_yaw' and cfg['data']['phone_orientation_aug'] == 'none'
        assert cfg['data']['fps'] == 30 and cfg['data']['window_len'] == 90
        assert cfg['data']['train_stride'] == cfg['data']['test_stride'] == 15
        artifacts[name] = digest(resolve_path(name))
        for filename, sha in verified['cache_sha256'][stage].items():
            path = resolve_path(cfg['data']['out_dir']) / filename
            assert digest(path) == sha
            artifacts[path.relative_to(resolve_path('.')).as_posix()] = sha
        if stage == 'final':
            assert digest(resolve_path(cfg['eval']['checkpoint'])) == verified['final_checkpoint_sha256']
            artifacts[cfg['eval']['checkpoint']] = verified['final_checkpoint_sha256']
    provenance = base.read(run / 'execution_provenance.json')
    for name, sha in provenance['source_sha256'].items():
        assert digest(resolve_path(name)) == sha, f'Reused training code changed: {name}'
    return dict(status='passed', checked='Exact split order, source code, seed, augmentation, cache and checkpoint hashes',
                artifact_sha256=artifacts)


def prepare():
    root = resolve_path(RUN)
    if root.exists():
        raise FileExistsError(root)
    approved = base.read(resolve_path(PARENT) / 'suite_approved_manifest.json')
    rows = base.read(resolve_path(PARENT) / 'source_inventory.json')
    actions = sorted({r['action'] for r in rows})
    flat = sum(GROUPS.values(), [])
    assert len(flat) == len(set(flat)) == 10 and set(flat) == set(actions)
    jobs, audits, pending = [], {}, []
    for group, held in GROUPS.items():
        original_group = REUSE.get(group, 'waving')
        for prior in [j for j in approved['jobs'] if j['group'] == original_group]:
            j = copy.deepcopy(prior)
            j.update(id=f"{group}/test-{j['test_subject']}", group=group, held_actions=held,
                     train_actions=[a for a in actions if a not in held], reused=group in REUSE)
            sets = sets_for(j, rows, actions)
            assert set(sets['final'][0]) == set(sets['selection'][0] + sets['selection'][1])
            assert not set(sets['selection'][0]) & set(sets['selection'][1])
            assert not set(sets['final'][0]) & set(sets['test_all'][2] + sets['p04_all'][2])
            if j['reused']:
                audits[j['id']] = audit_reuse(j, sets)
                j['reused_from'] = prior['id']
            else:
                replacement = f'/action_groups_v2/{group}/'
                j['run_dir'] = prior['run_dir'].replace('/waving/', replacement)
                j['coverage'] = {}
                for tag, (tr, va, te) in sets.items():
                    m = base.read(resolve_path(prior['splits'][tag]))
                    m.update(held_actions=held, clip_order=tr + va + te, train_clips=tr, val_clips=va, test_clips=te)
                    name = prior['splits'][tag].replace('/waving/', replacement)
                    if resolve_path(name).exists():
                        assert base.read(resolve_path(name)) == m, f'Conflicting partial manifest: {name}'
                    else:
                        save_json(resolve_path(name), m)
                    j['splits'][tag] = name
                    roles = {'selection_train': tr, 'selection_val': va} if tag == 'selection' else {
                        'final_train' if tag == 'final' else tag: tr + te}
                    for role, paths in roles.items():
                        subset = [r for r in rows if r['path'] in set(paths)]
                        counts = Counter()
                        for r in subset:
                            counts[r['wear']] += r['windows']
                        if role in ('selection_train', 'selection_val', 'final_train'):
                            assert len(counts) == 8 and min(counts.values()) > 0, (group, role, counts)
                        assert sum(counts.values()) > 0
                        missing = sorted({r['wear'] for r in rows} - {k for k, v in counts.items() if v > 0})
                        j['coverage'][role] = dict(clips=len(subset), clips_with_windows=sum(r['windows'] > 0 for r in subset),
                            windows=sum(r['windows'] for r in subset), windows_by_combo=dict(counts), missing_combinations=missing)
                for stage, name in prior['configs'].items():
                    content = resolve_path(name).read_text().replace('/waving/', replacement).replace('-waving-', f'-action_groups_v2-{group}-')
                    newname = name.replace('/waving/', replacement)
                    if resolve_path(newname).exists():
                        assert yaml.safe_load(resolve_path(newname).read_text()) == yaml.safe_load(content)
                    else:
                        base.write_yaml(resolve_path(newname), yaml.safe_load(content))
                    j['configs'][stage] = newname
                pending.append(j['id'])
            jobs.append(j)
    assert len(jobs) == 32 and len(pending) == 24 and len(audits) == 8
    # Five unoccupied devices; fewer jobs on the slower A6000s. GPU 2 is left alone.
    capacities = {'cuda:0': 4, 'cuda:1': 4, 'cuda:3': 6, 'cuda:4': 5, 'cuda:5': 5}
    queues = {device: [] for device in capacities}
    remaining = list(pending)
    while remaining:
        for device, count in capacities.items():
            if remaining and len(queues[device]) < count:
                queues[device].append(remaining.pop(0))
    root.mkdir(parents=True)
    suite = {**approved, 'id': KEY, 'jobs': jobs, 'action_groups': GROUPS,
        'note': 'Eight disjoint action families cover all ten actions. 32 outer models (8 reused, 24 new); shared yaw only, p04 boundary only. Old combined holdouts remain historical.',
        'parent_manifest': f'{PARENT}/suite_approved_manifest.json',
        'parent_manifest_sha256': digest(resolve_path(PARENT) / 'suite_approved_manifest.json'),
        'queue_plan': queues, 'reuse_audit': f'{RUN}/reuse_audit.json'}
    save_json(root / 'suite_manifest.json', suite)
    save_json(root / 'source_inventory.json', rows)
    save_json(root / 'reuse_audit.json', audits)
    with resolve_path('registry/experiments/position.yaml').open('a') as f:
        f.write('\n' + yaml.safe_dump({KEY: dict(id=KEY, status='prepared', run_dir=RUN,
            manifest=f'{RUN}/suite_manifest.json', placement_protocol='watch_wrist_phone_hand_pocket_v2',
            source_dataset=base.DATA, seed=42, groups=8, outer_models=32, reused_models=8, new_models=24,
            boundary_subject='p04', report='docs/eight_action_group_generalization_2026-12-07.md')}, sort_keys=False))
    reg = resolve_path('registry/datasets/real_uwb.yaml')
    text = yaml.safe_dump({KEY: dict(placement_protocol='watch_wrist_phone_hand_pocket_v2', source_dataset=base.DATA,
        status='frozen_subject_action_views', cache=f'{base.CACHE}/action_groups_v2',
        experiment_manifest=f'{RUN}/suite_manifest.json', normalization_source='Inner two / final three allowed people and retained actions only; no p04 or held actions.')}, sort_keys=False)
    reg.write_text(reg.read_text().replace('datasets:\n', 'datasets:\n' + ''.join('  ' + line + '\n' for line in text.splitlines()), 1))
    print(json.dumps(dict(models=32, reuse=8, new=24, queues=queues), indent=2))


def run_one(job, device):
    if job['reused']:
        raise ValueError('Reused model must not be retrained or overwritten')
    run = resolve_path(job['run_dir'])
    if (run / 'verification.json').exists():
        raise FileExistsError(run)
    run.mkdir(parents=True, exist_ok=True)
    source = run / 'action_group_driver.py'
    if source.exists():
        assert source.read_text() == Path(__file__).read_text()
    else:
        source.write_text(Path(__file__).read_text())
    base.RUN = RUN
    base.run_job(job['id'], device)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'run', 'queue'])
    p.add_argument('--job')
    p.add_argument('--device', default='cuda:3')
    args = p.parse_args()
    if args.command == 'prepare':
        prepare()
        return
    suite = base.read(resolve_path(RUN) / 'suite_manifest.json')
    assert digest(resolve_path(suite['parent_manifest'])) == suite['parent_manifest_sha256']
    ids = suite['queue_plan'][args.device] if args.command == 'queue' else [args.job]
    for ident in ids:
        job = next(j for j in suite['jobs'] if j['id'] == ident)
        run_one(job, args.device)
    print('QUEUE COMPLETE', args.device, flush=True)


if __name__ == '__main__':
    main()
