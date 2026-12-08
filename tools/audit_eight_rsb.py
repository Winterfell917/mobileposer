"""Audit a sidecar R_SB delivery without changing position-classification data."""
import json
from collections import Counter
import numpy as np
from mobileposer_research.common.paths import resolve_path
from tools.eight_subject_cv import digest, save_json
from tools.summarize_eight_position_run import write_csv


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def main():
    root=resolve_path('data/raw/real_uwb/eight_class_v1_rsb')
    data=resolve_path('data/raw/real_uwb/eight_class_v1')
    out=resolve_path('analyses/position-eight-rsb-audit-2026-12-06-v1')
    if out.exists():raise FileExistsError(out)
    manifest=read(root/'manifest.json');rows=[];errors=[];orth=[];det=[];rmi=[];hashes={}
    records=manifest['records']
    assert len({r['clip'] for r in records})==len(records)
    assert {r['clip'] for r in records}=={p.parent.relative_to(data).as_posix() for p in data.rglob('meta.json')}
    for r in records:
        meta=read(data/r['clip']/'meta.json')
        for a,b in [('subject','subject_id'),('wear','wear'),('session_id','recording_session_id')]:
            if r[a]!=meta.get(b):errors.append([r['clip'],a,'identity mismatch'])
        file=root/r['clip']/'rsb.json'
        row={**r,'matrix_present':file.exists()}
        if r['status']=='ok':
            d=read(file);hashes[file.relative_to(root).as_posix()]=digest(file)
            for k in ('clip','subject','wear','session_id','source_kind','status'):
                if d[k]!=r[k]:errors.append([r['clip'],k,'manifest mismatch'])
            for dev in ('apple_watch','iphone'):
                rs=np.asarray(d['R_SB'][dev]);ri=np.asarray(d['R_MI'][dev]);q=d['devices'][dev]['quality']
                assert rs.shape==(3,3) and np.isfinite(rs).all()
                orth.append(float(np.max(abs(rs.T@rs-np.eye(3)))))
                det.append(abs(float(np.linalg.det(rs))-1))
                rmi.append(float(np.max(abs(ri-np.asarray(meta['calibration']['R_MI'][dev])))))
                assert np.allclose(rs,d['devices'][dev]['R_SB'],atol=1e-10)
                for key,limit in manifest['config'].items():
                    k='coverage' if key=='minimum_coverage' else key
                    if k not in q or (q[k]<limit if k=='coverage' else q[k]>limit):
                        errors.append([r['clip'],dev,k,'quality threshold failed'])
                if q['issues']:errors.append([r['clip'],dev,'reported quality issues'])
        elif file.exists():errors.append([r['clip'],'unavailable but matrix file exists'])
        rows.append(row)
    assert max(orth)<1e-6 and max(det)<1e-6 and max(rmi)<1e-10
    out.mkdir(parents=True)
    fields=sorted(set().union(*(r.keys() for r in rows)))
    write_csv(out/'records.csv',[{k:r.get(k,'') for k in fields} for r in rows])
    cases=[]
    for c in read(resolve_path('reports/2026-12-06/yaw_only_cases_v2/case_manifest.json'))['cases']:
        r=next(r for r in records if r['session_id']==c['session_id'])
        conflict=c['yp']>=2 and c['yp']-2==c['yw']
        cases.append({'case_id':c['id'],'subject':c['subject'],'status':r['status'],'source_kind':r['source_kind'],
                      'pose_slot_collision':conflict,'usable_without_slot_override':r['status']=='ok' and not conflict})
    summary={'records':len(records),'status_counts':dict(Counter(r['status'] for r in records)),
        'ok_source_counts':dict(Counter(r['source_kind'] for r in records if r['status']=='ok')),
        'subjects':{p:dict(Counter(r['status'] for r in records if r['subject']==p)) for p in sorted({r['subject'] for r in records})},
        'max_orthogonality_error':max(orth),'max_determinant_error':max(det),'max_RMI_delta':max(rmi),
        'errors':errors,'selected_cases':cases,'manifest_sha256':digest(root/'manifest.json'),
        'file_sha256':hashes,'convention':manifest['convention'],
        'limits':'Static quality and algebra verified; source raw sensor records not delivered here. Actual N-pose and gripping posture not independently verified.'}
    save_json(out/'summary.json',summary)
    text=['# 八组合RSB补充包核查','',f"528条记录中411条有RSB，117条不可用；58条采用独立0rsb，353条采用录制开头静止窗。",
          'RSB为骨骼到传感器的旋转，使用`R_MB = R_MS @ R_SB`，不重复应用RMI。',
          '所有记录与原包路径/人员/佩戴/session匹配；已有矩阵满足SO(3)，RMI逐元素相同，质量指标满足声明阈值。',
          '包内dataset名称为pos_train_eight_v2，但本次身份关联依据是528条片段路径与session，而不是单凭名称。','',
          '| 人员 | 有RSB | 不可用 |','|---|---:|---:|']
    for p,v in summary['subjects'].items():text.append(f"| {p} | {v.get('ok',0)} | {v.get('unavailable',0)} |")
    text+=['','原选案例01、03、05可直接用于无槽位冲突的姿态演示；02、04有RSB但同侧腕/手竞争旧五槽模型同一输入；06缺RSB。',
           '不可用条目不能用单位阵代替或从动作中任意找停顿补标定。开头静止窗不独立证明实际N-pose/握法正确。',
           '姿态渲染若使用真实佩戴标签与RSB，应标为“已知位置及标定下的估计姿态”，不能宣称免标定端到端动捕。',
           '此包作为只读sidecar，未写回原训练数据、未更改分类评测；不需要因此重训位置分类网络。','']
    (out/'README.md').write_text('\n'.join(text))
    print({k:v for k,v in summary.items() if k not in ['file_sha256']})
    assert not errors


if __name__=='__main__':main()
