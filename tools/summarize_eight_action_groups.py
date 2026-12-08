"""Audit and present all 32 subject/action combinations, without rewriting old runs."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

from mobileposer_research.common.paths import resolve_path
from tools.eight_action_group_cv import RUN, PARENT, GROUPS, KEY
from tools.eight_generalization_cv import SUBJECTS, DATA
from tools.eight_subject_cv import digest, save_json
from tools.summarize_eight_generalization import aggregate, csvwrite, METRICS

NAMES = ['Walking', 'Waving L/R', 'Both arm raises', 'Arms crossing', 'Alternate boxing', 'Leg raises L/R', 'Squats', 'Jumping jacks']
ZH = ['直线行走', '左右挥手', '双臂抬起', '胸前交叉手臂', '左右交替出拳', '左右抬腿', '深蹲', '开合跳']


def read(path):
    return json.loads(Path(path).read_text())


def metric_row(m):
    recalls = [x for x in m['joint_recall'] if x is not None]
    return dict(n=m['n'], n_seq=m['n_seq'], **{k: m[k] for k in METRICS},
                macro_class_recall=float(np.mean(recalls)) if recalls else None,
                supported_combinations=len(recalls))


def savefig(fig, path):
    fig.savefig(path.with_suffix('.png'), dpi=180)
    fig.savefig(path.with_suffix('.pdf'))
    plt.close(fig)


def heatmap(values, path, title, cmap='Blues', vmin=0, vmax=100, suffix='%', labels=NAMES, missing=None):
    fig, ax = plt.subplots(figsize=(8, max(7, len(labels)*.75)), layout='constrained')
    im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect='auto')
    for i in range(len(labels)):
        for k in range(4):
            marker = '*' if missing is not None and missing[i, k] else ''
            ax.text(k, i, f'{values[i,k]:.2f}{suffix}{marker}', ha='center', va='center',
                    color='white' if (cmap == 'Blues' and values[i,k] > 60) else 'black')
    ax.set(xticks=range(4), xticklabels=SUBJECTS, yticks=range(len(labels)), yticklabels=labels,
           xlabel='Held-out person (p04 panel: model identity)', title=title)
    fig.colorbar(im, ax=ax, label='Percentage points' if suffix == '' else 'Accuracy (%)')
    if missing is not None and np.any(missing):
        ax.set_xlabel('Held-out person; * some placement combinations have no test windows')
    savefig(fig, path)


def main():
    root = resolve_path(RUN)
    out = root / 'comparison'
    if out.exists():
        raise FileExistsError(out)
    suite = read(root / 'suite_manifest.json')
    assert suite['action_groups'] == GROUPS and len(suite['jobs']) == 32
    for audit in read(root / 'reuse_audit.json').values():
        assert audit['status'] == 'passed'
        for name, sha in audit['artifact_sha256'].items():
            assert digest(resolve_path(name)) == sha, ('Reused artifact changed', name)
    inventory = read(root / 'source_inventory.json')
    source = resolve_path(f'data/processed/position/{DATA}')
    for row in inventory:
        assert digest(source / row['path'] / 'labels.pt') == row['labels_sha256']
        assert digest(source / row['path'] / 'meta.json') == row['meta_sha256']
    baseline = {}
    baseline_hashes = {}
    for person in SUBJECTS:
        run = resolve_path(PARENT) / f'same_actions/test-{person}'
        verified = read(run / 'verification.json')
        cfg = yaml.safe_load(resolve_path(verified['final_config']).read_text())
        assert digest(resolve_path(cfg['eval']['checkpoint'])) == verified['final_checkpoint_sha256']
        for role in ('test_all', 'p04_all'):
            path = run / f'evaluations/{role}/metrics_real_live.json'
            baseline[person, role] = read(path)
            baseline_hashes[path.relative_to(resolve_path('.')).as_posix()] = digest(path)
    models, evaluations, conditions, coverage, paired, actions, boundary = {}, [], [], [], [], [], []
    identities = set()
    for job in suite['jobs']:
        run = resolve_path(job['run_dir'])
        verified = read(run / 'verification.json')
        assert verified['status'] == 'passed'
        cfg = yaml.safe_load(resolve_path(verified['final_config']).read_text())
        assert cfg['experiment']['seed'] == 42
        assert cfg['data']['heading_aug'] == 'uniform_yaw' and cfg['data']['phone_orientation_aug'] == 'none'
        assert cfg['train']['epochs'] == verified['epochs'] and cfg['train']['selection'] == 'fixed_epochs'
        assert digest(resolve_path(cfg['eval']['checkpoint'])) == verified['final_checkpoint_sha256']
        for stage in ('selection', 'final'):
            config = yaml.safe_load(resolve_path(job['configs']['selection'] if stage == 'selection' else verified['final_config']).read_text())
            for filename, sha in verified['cache_sha256'][stage].items():
                assert digest(resolve_path(config['data']['out_dir']) / filename) == sha
            split = read(resolve_path(job['splits'][stage]))
            assert not set(split['train_clips']) & set(split['val_clips'])
            for p in split['train_clips'] + split['val_clips']:
                row = next(r for r in inventory if r['path'] == p)
                assert row['subject'] in job['train_subjects'] and row['action'] not in job['held_actions']
            if stage == 'final':
                assert not split['val_clips']
        model = {}
        for role, split_name in job['splits'].items():
            if role in ('selection', 'final'):
                continue
            m = read(run / f'evaluations/{role}/metrics_real_live.json')
            assert m['n'] == job['coverage'][role]['windows']
            assert m['checkpoint_epoch'] == verified['epochs']
            assert m['evaluation_split_sha256'] == digest(resolve_path(split_name))
            assert read(run / f'evaluations/{role}/protocol_audit_real_live.json')['n_errors'] == 0
            model[role] = m
            common = dict(group=job['group'], subject=job['test_subject'], role=role, reused=job['reused'])
            evaluations.append(dict(**common, epochs=verified['epochs'], train_windows=verified['train_windows'], **metric_row(m)))
            for dimension in ('action', 'combo', 'clip'):
                for name, item in m[f'by_{dimension}'].items():
                    conditions.append(dict(**common, dimension=dimension, condition=name, **metric_row(item)))
            for name, support, recall in zip(m['joint_classes'], m['joint_support'], m['joint_recall']):
                coverage.append(dict(**common, combination=name, windows=support, recall=recall))
            if role.startswith('p04'):
                for typ, suffixes in [('pocket', ('lp', 'rp')), ('hand', ('lh', 'rh'))]:
                    subset = [v for k, v in m['by_combo'].items() if k.endswith(suffixes) and v['n']]
                    boundary.append(dict(**common, true_phone_type=typ, **aggregate(subset)))
        models[job['id']] = model
        unseen = model['test_unseen']
        paths = set(unseen['by_clip'])
        assert not identities & paths, 'Repeated primary test clip across action groups'
        identities |= paths
        assert paths.isdisjoint(model['test_seen']['by_clip'])
        assert paths | set(model['test_seen']['by_clip']) == set(model['test_all']['by_clip'])
        for role in ('test_unseen', 'p04_unseen'):
            after = model[role]
            before = baseline[job['test_subject'], 'test_all' if role == 'test_unseen' else 'p04_all']
            selected = sorted(after['by_clip'])
            assert set(selected) <= set(before['by_clip'])
            assert all(after['by_clip'][p]['n'] == before['by_clip'][p]['n'] for p in selected)
            agg = aggregate([before['by_clip'][p] for p in selected])
            paired.append(dict(group=job['group'], subject=job['test_subject'], role=role,
                reused=job['reused'], windows=after['n'], clips=after['n_seq'],
                baseline_joint=agg['joint_acc'], holdout_joint=after['joint_acc'],
                delta_joint_pp=100 * (after['joint_acc'] - agg['joint_acc']),
                baseline_phone=agg['phone_acc'], holdout_phone=after['phone_acc'],
                baseline_watch=agg['watch_acc'], holdout_watch=after['watch_acc']))
        for action in job['held_actions']:
            after = unseen['by_action'][action]
            before = baseline[job['test_subject'], 'test_all']['by_action'][action]
            assert (after['n'], after['n_seq']) == (before['n'], before['n_seq'])
            actions.append(dict(group=job['group'], subject=job['test_subject'], action=action,
                windows=after['n'], clips=after['n_seq'], baseline_joint=before['joint_acc'],
                holdout_joint=after['joint_acc'], delta_joint_pp=100 * (after['joint_acc'] - before['joint_acc']),
                holdout_watch=after['watch_acc'], holdout_phone=after['phone_acc']))
    assert identities == set().union(*(set(baseline[s, 'test_all']['by_clip']) for s in SUBJECTS))
    summary_rows = []
    for group, held in GROUPS.items():
        vals = [models[f'{group}/test-{s}']['test_unseen'] for s in SUBJECTS]
        matching = [r for r in paired if r['group'] == group and r['role'] == 'test_unseen']
        summary_rows.append(dict(group=group, held_actions='+'.join(held), train_action_count=10-len(held),
            reused=next(j['reused'] for j in suite['jobs'] if j['group'] == group),
            **{k: float(np.mean([m[k] for m in vals])) for k in METRICS},
            baseline_joint=float(np.mean([r['baseline_joint'] for r in matching])),
            delta_joint_pp=float(np.mean([r['delta_joint_pp'] for r in matching])),
            min_joint=min(m['joint_acc'] for m in vals), max_joint=max(m['joint_acc'] for m in vals),
            windows=sum(m['n'] for m in vals), clips=sum(m['n_seq'] for m in vals)))
    assert sum(r['windows'] for r in summary_rows) == 24654
    assert sum(r['clips'] for r in summary_rows) == 451
    out.mkdir()
    for name, rows in [('group_summary', summary_rows), ('all_evaluations', evaluations),
                       ('matched_window_comparison', paired), ('per_action_comparison', actions),
                       ('condition_metrics', conditions), ('combination_coverage', coverage),
                       ('p04_phone_type', boundary)]:
        csvwrite(out / f'{name}.csv', rows)
    summary = dict(groups=summary_rows, models=32, reused_models=8, new_models=24,
        distinct_primary_windows=24654, distinct_primary_clips=451,
        manifest_sha256=digest(root / 'suite_manifest.json'), baseline_metrics_sha256=baseline_hashes,
        source_files_unchanged=True,
        note='Group metrics are person-equal; paired comparisons use identical windows. Eight models per person cover disjoint actions, not one deployable model. Single seed; training counts differ; p04 is repeated boundary testing.')
    save_json(out / 'summary.json', summary)
    primary = np.array([[100 * models[f'{g}/test-{s}']['test_unseen']['joint_acc'] for s in SUBJECTS] for g in GROUPS])
    deltas = np.array([[next(r['delta_joint_pp'] for r in paired if r['group'] == g and r['subject'] == s and r['role'] == 'test_unseen') for s in SUBJECTS] for g in GROUPS])
    p04 = np.array([[100 * models[f'{g}/test-{s}']['p04_unseen']['joint_acc'] for s in SUBJECTS] for g in GROUPS])
    missing = np.array([[any(n == 0 for n in models[f'{g}/test-{s}']['test_unseen']['joint_support']) for s in SUBJECTS] for g in GROUPS])
    heatmap(primary, out / 'primary_accuracy_heatmap', 'Unseen person + held-out action: joint accuracy', missing=missing)
    delta_limit = max(10., float(np.ceil(np.max(np.abs(deltas)) / 10) * 10))
    heatmap(deltas, out / 'joint_delta_heatmap', 'Same-window change vs all-action training', cmap='RdBu', vmin=-delta_limit, vmax=delta_limit, suffix='', missing=missing)
    heatmap(p04, out / 'p04_boundary_heatmap', 'p04 boundary / held actions (same person repeatedly tested)')
    for metric, name in [('watch_acc', 'Watch'), ('phone_acc', 'Phone')]:
        values = np.array([[100 * models[f'{g}/test-{s}']['test_unseen'][metric] for s in SUBJECTS] for g in GROUPS])
        heatmap(values, out / f'{metric}_heatmap', f'Unseen person + held-out action: {name} accuracy')
    action_order = sum(GROUPS.values(), [])
    action_names = ['Walking', 'Wave left', 'Wave right', 'Both arm raises', 'Arms crossing', 'Alternate boxing', 'Left leg raises', 'Right leg raises', 'Squats', 'Jumping jacks']
    action_values = np.array([[100 * next(r['holdout_joint'] for r in actions if r['action'] == a and r['subject'] == s) for s in SUBJECTS] for a in action_order])
    heatmap(action_values, out / 'per_action_accuracy_heatmap', 'Ten individual actions (paired actions trained as one holdout group)', labels=action_names)
    fig, ax = plt.subplots(figsize=(13, 5), layout='constrained')
    x = np.arange(8)
    for offset, key, label, color in [(-.2, 'baseline_joint', 'All 10 actions in training', '#8b98a9'), (.2, 'joint_acc', 'Corresponding group held out', '#5950d9')]:
        bars = ax.bar(x + offset, [100 * r[key] for r in summary_rows], .4, label=label, color=color)
        ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=3)
    ax.set(xticks=x, xticklabels=NAMES, ylim=(0, 112), ylabel='Person-equal joint accuracy (%)', title='Each pair uses identical test windows; 4 held-out people')
    ax.tick_params(axis='x', rotation=15)
    ax.legend(loc='upper right')
    savefig(fig, out / 'matched_group_summary')
    for job in suite['jobs']:
        run = resolve_path(job['run_dir'])
        dest = out / 'model_plots' / job['id']
        dest.mkdir(parents=True)
        chosen = read(run / 'selection_decision.json')['epochs']
        sel = list(csv.DictReader((run / 'selection/logs/train_log.csv').open()))
        final = list(csv.DictReader((run / 'final/logs/train_log.csv').open()))
        fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout='constrained')
        for key in ('train_loss', 'val_loss'):
            axes[0].plot([int(r['epoch']) for r in sel], [float(r[key]) for r in sel], label=key)
        for key in ('watch_acc', 'phone_acc', 'joint_acc'):
            axes[1].plot([int(r['epoch']) for r in sel], [100 * float(r[key]) for r in sel], label=key)
        for ax in axes[:2]:
            ax.axvline(chosen, color='gray', linestyle='--'); ax.legend(fontsize=8); ax.set_xlabel('Epoch')
        axes[0].set_title('Inner train / validation loss')
        axes[1].set_title(f'Inner validation: chosen epoch {chosen}')
        axes[2].plot([int(r['epoch']) for r in final], [float(r['train_loss']) for r in final])
        axes[2].set(title='Final three-person training loss', xlabel='Epoch')
        fig.savefig(dest / 'training_curves.png', dpi=150); plt.close(fig)
        for role in ('test_unseen', 'p04_unseen'):
            m = models[job['id']][role]
            cm = np.asarray(m['cm_joint8']); support = cm.sum(1)
            normalized = np.divide(100 * cm, support[:, None], out=np.full(cm.shape, np.nan), where=support[:, None] != 0)
            fig, ax = plt.subplots(figsize=(8, 7), layout='constrained')
            im = ax.imshow(np.ma.masked_invalid(normalized), cmap='Blues', vmin=0, vmax=100)
            for i in range(8):
                for k in range(8):
                    label = f'{cm[i,k]}\n{normalized[i,k]:.0f}%' if support[i] else 'N/A'
                    ax.text(k, i, label, ha='center', va='center', fontsize=7, color='white' if normalized[i,k] > 60 else 'black')
            ax.set(xticks=range(8), xticklabels=m['joint_classes'], yticks=range(8), yticklabels=m['joint_classes'],
                   xlabel='Predicted', ylabel='True', title=f"{job['id']} / {role}; joint={m['joint_acc']:.2%}")
            ax.tick_params(axis='x', rotation=45); fig.colorbar(im, ax=ax, label='Row recall (%)')
            fig.savefig(dest / f'{role}_joint_confusion.png', dpi=150); plt.close(fig)
    lines = ['# 八组动作泛化：32个人员/动作组合', '',
        '第2组挥手和第6组抬腿复用8个模型，其余24个新训练；旧的合并留出试验保留为补充，不纳入主表。', '',
        '| 留出动作 | p01 | p02 | p03 | p05 | 人员等权平均 | 全动作模型同窗口 | 变化（百分点） |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for i, row in enumerate(summary_rows):
        values = '|'.join(f'{v:.2f}%' for v in primary[i])
        lines.append(f"|{ZH[i]}|{values}|{row['joint_acc']:.2%}|{row['baseline_joint']:.2%}|{row['delta_joint_pp']:+.2f}|")
    lines += ['', '每组人数等权，组内窗口数量及动作组成不同。原模型和留出模型只在完全相同的测试窗口上比较。', '',
        '| 留出动作 | 手表 | 手机 | 片段投票联合 | 窗口 / 片段 |', '|---|---:|---:|---:|---:|']
    for name, row in zip(ZH, summary_rows):
        lines.append(f"|{name}|{row['watch_acc']:.2%}|{row['phone_acc']:.2%}|{row['seq_joint_acc']:.2%}|{row['windows']} / {row['clips']}|")
    missing_rows = [r for r in coverage if r['role'] == 'test_unseen' and r['windows'] == 0]
    if missing_rows:
        lines += ['', '主测试的缺失组合（这些类无召回率，记N/A）：', '', '| 组 | 人员 | 缺失组合 |', '|---|---|---|']
        for row in missing_rows:
            lines.append(f"|{row['group']}|{row['subject']}|{row['combination']}|")
    lines += ['', '主测试共451条不同片段、24,654个重叠窗口；八组互斥覆盖十种动作，辅助评测的重复窗口不再次计入。', '',
        '![八组同窗口比较](comparison/matched_group_summary.png)', '![八组四人热图](comparison/primary_accuracy_heatmap.png)',
        '![相对基线变化](comparison/joint_delta_heatmap.png)', '',
        '[分头及分母](comparison/group_summary.csv) · [十种动作细分](comparison/per_action_comparison.csv) · [组合支持数与召回](comparison/combination_coverage.csv) · [p04口袋/手持](comparison/p04_phone_type.csv)', '',
        '## 范围与限制', '',
        '- 三名训练人员内部两人训练/一人验证确定轮数，随后三人从头训练；留出动作不进入任何选模或归一化。',
        '- 仅共同人体yaw增强、seed42，手机朝向增强关闭；每个组减少的训练样本量不同。',
        '- 部分人员/单动作缺佩戴组合，混淆矩阵显示N/A，不能认为缺失类识别率为0或全八类均覆盖。',
        '- p04是特殊口袋条件的同一人员，始终只作边界评测；其重复评测不计入主平均。',
        '- 每组均值为四人等权；不能将八组组合结果说成一个模型的整套动作准确率，也不能把下降完全归因于动作语义。',
        '- 原始与清洗数据、旧权重和旧评测未改写；所有32模型验证通过。']
    (root / 'README.md').write_text('\n'.join(lines) + '\n')
    save_json(root / 'completion.json', dict(status='complete', models=32, reused=8, newly_trained=24,
        summary=f'{RUN}/comparison/summary.json', source_files_unchanged=True))
    registry = resolve_path('registry/experiments/position.yaml')
    text = registry.read_text(); marker = '\n' + KEY + ':\n'
    start = text.index(marker) + len(marker)
    rest = text[start:]
    index = rest.find('\n\n')
    entry = rest if index < 0 else rest[:index]
    assert '  status: prepared' in entry
    changed = entry.replace('  status: prepared', '  status: complete', 1)
    registry.write_text(text[:start] + changed + rest[len(entry):])
    print(json.dumps(summary_rows, indent=2))


if __name__ == '__main__':
    main()
