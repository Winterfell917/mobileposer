"""Render selected frozen same-action test cases and matched real-placement controls."""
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
import yaml

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data.live import load_live_clip
from mobileposer_research.position.placement import EIGHT_PROTOCOL
from tools.diagnose_eight_action_groups import OUT, describe_windows, weighted_quantiles
from tools.eight_generalization_cv import DATA
from tools.eight_subject_cv import digest
from tools.render_jumping_jacks_diagnostics import NAMES

DEST = 'report20261207/position_cases_v1'
RUN = 'runs/position/position-eight-p1235-generalization-yaw-s42-20261207-v1'
COMBOS = list(NAMES)
ACTIONS = dict(WalkingStraight='直线行走', BothArmRaises='双臂抬起', LeftLegRaises='左腿抬起',
               JumpingJacks='开合跳', WavingLeft='左臂挥手', ArmsCrossingAcrossTorso='胸前交叉手臂',
               BoxingAlternateArms='左右交替出拳', Squats='深蹲', RightLegRaises='右腿抬起')
# Explicit illustrative selections, not an estimate of population accuracy.
SUCCESS = [('p01', 'WalkingStraight', 'rw_rp', 'g01'),
           ('p02', 'BothArmRaises', 'rw_lp', 'g01'),
           ('p03', 'LeftLegRaises', 'lw_lh', 'g01'),
           ('p05', 'JumpingJacks', 'lw_rh', 'g01')]
# Source and target share subject, action and repeat; target is a separate real recording.
ERRORS = [('p05', 'WavingLeft', 'rw_lp', 'g01', 'rw_rp'),
          ('p02', 'ArmsCrossingAcrossTorso', 'rw_rp', 'g01', 'rw_lp'),
          ('p05', 'BoxingAlternateArms', 'lw_rp', 'g01', 'lw_lp'),
          ('p01', 'Squats', 'rw_rp', 'g03', 'lw_rp'),
          ('p02', 'RightLegRaises', 'lw_rp', 'g01', 'lw_rh'),
          ('p02', 'Squats', 'rw_rp', 'g01', 'lw_lp')]


def main():
    root = resolve_path(OUT)
    source = resolve_path(f'data/processed/position/{DATA}')
    out = resolve_path(DEST)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite {out}')
    df = pd.read_csv(root / 'paired_windows_features.csv')
    assert not df.duplicated(['clip', 'start']).any()
    assert len(df) == 24654 and df['clip'].nunique() == 451
    assert int((df.baseline_state == 0).sum()) == 21186
    provenance = json.loads((root / 'artifact_provenance.json').read_text())
    hashes = json.loads((root / 'source_hashes.json').read_text())
    windows = {p: d.sort_values('start') for p, d in df.groupby('clip')}
    selected = {}
    for path, d in windows.items():
        r = d.iloc[0]
        selected[r.subject, r.action, r.combo, path.rsplit('_', 1)[-1]] = path
    models = {}; predictions = {}; splits = {}
    for subject in ('p01', 'p02', 'p03', 'p05'):
        vpath = resolve_path(f'{RUN}/same_actions/test-{subject}/verification.json')
        verification = json.loads(vpath.read_text())
        cfg = yaml.safe_load(resolve_path(verification['final_config']).read_text())
        splitpath = resolve_path(cfg['data']['split_manifest'])
        splits[subject] = json.loads(splitpath.read_text())
        assert subject not in splits[subject]['train_subjects']
        assert 'p04' not in splits[subject]['train_subjects']
        predpath = root / 'predictions' / f'baseline_{subject}.npz'
        assert digest(predpath) == provenance['prediction_sha256'][predpath.name]
        with np.load(predpath) as z:
            predictions[subject] = {k: z[k] for k in z.files}
        p = predictions[subject]
        for path in np.unique(p['path']):
            ids = np.flatnonzero(p['path'] == path)
            d = windows[path]
            assert np.array_equal(p['start'][ids], d.start)
            assert np.array_equal(p['watch_prob'][ids].argmax(1), d.baseline_watch)
            assert np.array_equal(p['phone_prob'][ids].argmax(1), d.baseline_phone)
        models[subject] = dict(config=verification['final_config'], split=cfg['data']['split_manifest'],
                               split_sha256=digest(splitpath), checkpoint_sha256=verification['final_checkpoint_sha256'],
                               predictions_sha256=digest(predpath))
    # Verify all source files that underpin training references and selected test plots.
    for path in windows:
        for name in ('labels.pt', 'meta.json'):
            p = source / path / name
            assert digest(p) == hashes[p.relative_to(resolve_path('.')).as_posix()]
    font = FontProperties(fname='/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf').get_name()
    plt.rcParams.update({'font.family': [font, 'DejaVu Sans'], 'axes.unicode_minus': False, 'font.size': 9})
    out.mkdir(parents=True)
    for folder in ('01_成功序列', '02_典型错误', '03_真实目标佩戴对照', '04_错误与对照并排'):
        (out / folder).mkdir()
    clips = {}; references = {}; records = []; pair_records = []

    def render(axes, path, role):
        d = windows[path]; r = d.iloc[0]
        if path not in clips:
            clips[path] = load_live_clip(source / path, placement_protocol=EIGHT_PROTOCOL)
        clip = clips[path]
        starts = d.start.to_numpy(); t = (starts + 45) / 30
        assert np.all(clip['valid'].numpy()[starts[:, None] + np.arange(90)])
        feat = describe_windows(clip, starts)
        assert np.allclose(feat[:, 5], d.uwb_mean, rtol=1e-5, atol=1e-6)
        assert np.allclose(feat[:, :2], d[['watch_acc_rms', 'phone_acc_rms']], rtol=1e-5, atol=1e-6)
        raw_t = np.arange(clip['n_frames']) / 30
        good = (d.baseline_watch == r.y_watch) & (d.baseline_phone == r.y_phone)
        error_counts = (d.loc[~good, 'baseline_watch'] * 4 + d.loc[~good, 'baseline_phone']).value_counts()
        dominant = COMBOS[int(error_counts.index[0])] if len(error_counts) else ''
        k = int(error_counts.iloc[0]) if len(error_counts) else 0
        spans = []
        for center in t[~good]:
            if spans and abs(center - .25 - spans[-1][1]) < 1e-6:
                spans[-1][1] = center + .25
            else:
                spans.append([center - .25, center + .25])
        for ax, truth, pred, labels, ylabel in (
                (axes[0], r.y_phone, d.baseline_phone, ['左袋', '右袋', '左手持', '右手持'], '手机位置'),
                (axes[1], r.y_watch, d.baseline_watch, ['左腕', '右腕'], '手表位置')):
            for a, b in spans:
                ax.axvspan(a, b, color='#e89d91', alpha=.25, lw=0)
            ax.step(t, pred, where='mid', color='#5747d5', lw=1.8, zorder=4)
            ax.axhline(truth, color='black', ls=':', lw=2, zorder=5)
            ax.set(yticks=range(len(labels)), yticklabels=labels, ylabel=ylabel, ylim=(-.3, len(labels)-.7))
        detail = f'主要误判：{NAMES[dominant]}（{k}/{len(d)}窗口）' if dominant else '两设备全程预测正确'
        axes[0].set_title(f'{role}｜{r.subject}｜{ACTIONS[r.action]}｜{NAMES[r.combo]}｜{path.rsplit("_", 1)[-1]}\n'
                          f'联合准确率 {good.mean():.1%}（{int(good.sum())}/{len(d)}）；{detail}', fontsize=10)
        key = (r.subject, r.action, r.combo)
        if key not in references:
            train = df[df['clip'].isin(splits[r.subject]['train_clips']) & (df.action == r.action) & (df.combo == r.combo)]
            assert len(train) and r.subject not in set(train.subject)
            weights = 1 / train.groupby('clip')['clip'].transform('size').to_numpy()
            q = weighted_quantiles(train[['uwb_mean']].to_numpy(), weights)[:, 0]
            references[key] = dict(test_subject=r.subject, action=r.action, combo=r.combo,
                                   q05=float(q[0]), median=float(q[1]), q95=float(q[2]),
                                   training_clips=int(train['clip'].nunique()), training_windows=len(train),
                                   training_subjects=','.join(sorted(train.subject.unique())))
        ref = references[key]
        valid = clip['valid'].numpy()
        uwb = clip['uwb'].numpy().copy(); uwb[~valid] = np.nan
        axes[2].axhspan(ref['q05'], ref['q95'], color='#e6c57f', alpha=.20,
                       label=f'同动作/佩戴训练均值5%–95%（{ref["training_clips"]}片段等权）')
        axes[2].plot(raw_t, uwb, color='#17888d', lw=.9, label='30Hz保持的UWB')
        axes[2].plot(t, feat[:, 5], color='#12545a', lw=1.5, label='3秒窗口均值')
        axes[2].set(ylabel='UWB距离（米）')
        axes[2].legend(loc='upper right', fontsize=7)
        for ax, device, index, name in [(axes[3], 'p', 1, '手机'), (axes[4], 'w', 0, '手表')]:
            acc = clip['acc_' + device].numpy().copy(); acc[~valid] = np.nan
            for k_axis, (axis, color) in enumerate(zip('XYZ', ['#477ab5', '#d48a35', '#58a168'])):
                ax.plot(raw_t, acc[:, k_axis], color=color, lw=.7, alpha=.85, label=axis)
            ax.plot(t, feat[:, index], color='black', lw=1.5, label='3秒幅值RMS')
            ax.set(ylabel=f'{name}加速度 a_M\n（m/s²）'); ax.legend(loc='upper right', fontsize=7, ncol=4)
        for ax in axes:
            ax.grid(alpha=.18); ax.set_xlim(0, raw_t[-1])
        axes[-1].set_xlabel('距导出片段起点（秒）；3秒窗口，步长0.5秒，预测标在窗口中心')
        return dict(subject=r.subject, action=r.action, combo=r.combo, clip=path, windows=len(d),
                    correct=int(good.sum()), joint_accuracy=float(good.mean()),
                    dominant_wrong_combo=dominant, dominant_wrong_windows=k)

    def finish(fig, path, paired=False):
        fig.suptitle('跨人同动作｜位置预测、UWB与两设备加速度', fontsize=15, y=.995)
        fig.legend(handles=[Line2D([], [], color='black', ls=':', lw=2, label='真实标签'),
                            Line2D([], [], color='#5747d5', lw=2, label='全动作训练模型（测试人未参与训练）'),
                            Patch(facecolor='#e89d91', alpha=.3, label='两设备未同时判对的窗口')],
                   loc='upper center', bbox_to_anchor=(.5, .973), ncol=3, fontsize=9, frameon=False)
        note = '训练仅人体朝向增强；不含手机朝向增强。红色为窗口中心±0.25秒的显示单元，不表示独立错误事件。'
        if paired:
            note += ' 左右为独立录制，未进行动作相位对齐；传感器纵轴范围一致。'
        fig.text(.5, .012, note, ha='center', fontsize=8)
        fig.subplots_adjust(top=.90, bottom=.075, hspace=.20, wspace=.20)
        fig.savefig(path.with_suffix('.png'), dpi=160)
        fig.savefig(path.with_suffix('.pdf'))
        plt.close(fig)

    def single(path, role, folder, basename):
        fig, axes = plt.subplots(5, 1, figsize=(14, 11), sharex=True,
                                 gridspec_kw={'height_ratios': [1.2, .85, 1.2, 1.5, 1.5]})
        rec = render(axes, path, role)
        output = out / folder / basename
        finish(fig, output)
        rec.update(role=role, png=output.with_suffix('.png').relative_to(out).as_posix())
        records.append(rec)
        return rec

    for i, key in enumerate(SUCCESS, 1):
        rec = single(selected[key], '成功案例', '01_成功序列', f'{i:02d}_{"_".join(key)}')
        assert rec['joint_accuracy'] == 1
    for i, (subject, action, combo, repeat, target) in enumerate(ERRORS, 1):
        left = selected[subject, action, combo, repeat]
        right = selected[subject, action, target, repeat]
        name = f'{i:02d}_{subject}_{action}_{combo}_to_{target}_{repeat}'
        a = single(left, '典型错误', '02_典型错误', name)
        b = single(right, '真实目标佩戴对照', '03_真实目标佩戴对照', name)
        assert a['dominant_wrong_combo'] == b['combo'] == target
        fig, axes = plt.subplots(5, 2, figsize=(22, 11), sharex='col',
                                 gridspec_kw={'height_ratios': [1.2, .85, 1.2, 1.5, 1.5]})
        render(axes[:, 0], left, '典型错误'); render(axes[:, 1], right, '真实目标佩戴对照')
        for row in (2, 3, 4):
            low = min(ax.get_ylim()[0] for ax in axes[row]); high = max(ax.get_ylim()[1] for ax in axes[row])
            for ax in axes[row]: ax.set_ylim(low, high)
        output = out / '04_错误与对照并排' / name
        finish(fig, output, paired=True)
        pair_records.append(dict(pair=i, subject=subject, action=action, source_combo=combo, target_combo=target,
                                 source_clip=left, control_clip=right, source_joint=a['joint_accuracy'],
                                 control_joint=b['joint_accuracy'], wrong_direction_windows=a['dominant_wrong_windows'],
                                 source_windows=a['windows'], png=output.with_suffix('.png').relative_to(out).as_posix()))
    pd.DataFrame(records).to_csv(out / 'clip_index.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pair_records).to_csv(out / 'comparison_index.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(references.values()).to_csv(out / 'training_references.csv', index=False, encoding='utf-8-sig')
    (out / '图表说明.txt').write_text(
        '本目录仅使用跨人同动作四折模型：p01/p02/p03/p05轮流测试，其余三人全动作训练；p04不纳入本图。\n'
        '模型只做人体yaw朝向增强，不含手机朝向增强，也不是动作留出模型；复用冻结预测，无新训练或推理。\n'
        '01：4条联合准确率100%的展示案例，覆盖四名受试者、口袋/手持和多种动作，不代表总体水平。\n'
        '02/03：6条典型错误及其同人、同动作、同重复编号的真实目标佩戴片段，各自单独绘图。\n'
        '04：对应6组并排图。右图真实佩戴=左图主要错误类别；右图不保证预测正确。\n'
        '第2组胸前交叉手臂的对照也错，反映该条件可能有双向混淆，不能把右图当成正确模板。\n'
        'UWB参考区间仅来自当前模型实际训练清单内、同动作、同真实佩戴的其他三人，按片段等权统计窗口均值5%–95%。\n'
        '30Hz UWB是保持/对齐后的模型输入，不代表原始测距更新率；无效帧不绘制。\n'
        '加速度为模型坐标系a_M，单位m/s²，未再次应用R_MI。RMS=sqrt(mean(ax²+ay²+az²))。\n'
        '预测显示于3秒窗中心，步长0.5秒；红色只标窗口显示单元。窗口重叠，不能视作独立事件。\n'
        '两条独立录制未相位对齐；并排图各传感器共用纵轴范围，横轴各从本片段起点计时。\n'
        '案例按清晰程度挑选用于展示，错误方向来自总体高频混淆；不能凭图证明UWB/加速度是错误的唯一原因。\n', encoding='utf-8')
    (out / 'completion.json').write_text(json.dumps(dict(status='complete', source_windows=len(df),
        source_clips=df['clip'].nunique(), single_figures=len(records), paired_figures=len(pair_records),
        source_hashes_verified=True, prediction_hashes_verified=True, models=models,
        feature_table_sha256=digest(root / 'paired_windows_features.csv'), script_sha256=digest(Path(__file__)),
        new_training_runs=0, new_inference_runs=0), ensure_ascii=False, indent=2))
    print(pd.DataFrame(pair_records).drop(columns=['source_clip', 'control_clip', 'png']).to_string(index=False))
    print(f'Wrote {len(records)} single and {len(pair_records)} paired figures to {out}')


if __name__ == '__main__':
    main()
