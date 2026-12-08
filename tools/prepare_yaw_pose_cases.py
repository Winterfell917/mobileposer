"""Prepare valid pocket cases for calibrated pose rendering plus yaw-only predictions."""
import json
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from mobileposer_research.common.paths import resolve_path
from tools.eight_subject_cv import FAMILY_DIR, save_json, digest
from tools.build_yaw_case_gallery import infer, plot_case, read, W, P

OUT='reports/2026-12-06/yaw_pose_cases_v1'


def main():
    out=resolve_path(OUT)
    if out.exists():assert not any(p.is_file() for p in out.rglob('*')), 'Do not overwrite generated artifacts'
    out.mkdir(parents=True,exist_ok=True)
    (out/'assets').mkdir(exist_ok=True);(out/'pose').mkdir(exist_ok=True);(out/'tables').mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.unicode_minus':False})
    old=read(resolve_path('reports/2026-12-06/yaw_only_cases_v2/case_manifest.json'))
    suite=read(resolve_path(FAMILY_DIR)/'suite_manifest.json')
    rsb_records=read(resolve_path('data/raw/real_uwb/eight_class_v1_rsb/manifest.json'))['records']
    entries=[(c['id'],c['fold'],c['path'],c['action_cn'],c['kind']) for c in old['cases'] if c['id'] in ('01','03','05')]
    for ident,foldid,clipid in [('07',4,'BoxingAlternateArms_lw_lp_screen_in_g01'),('08',1,'BoxingAlternateArms_lw_rp_screen_in_g01')]:
        f=next(f for f in suite['folds'] if f['fold']==foldid)
        metrics=read(resolve_path(f['run_dir'])/f"evaluations/{f['test_subject']}/metrics_real_live.json")
        path=next(p for p in metrics['by_clip'] if Path(p).name==clipid)
        entries.append((ident,foldid,path,'交替出拳','成功' if ident=='07' else '持续失败'))
    cases=[]
    for ident,foldid,path,action,kind in entries:
        f=next(f for f in suite['folds'] if f['fold']==foldid)
        clip,pred,prov=infer(f,Path(path));meta=read(Path(path)/'meta.json')
        matching=[r for r in rsb_records if r['session_id']==meta['recording_session_id']]
        assert len(matching)==1 and matching[0]['subject']==f['test_subject'] and matching[0]['wear']==meta['wear']
        rsb_file=resolve_path('data/raw/real_uwb/eight_class_v1_rsb')/matching[0]['clip']/'rsb.json'
        rsb=read(rsb_file);assert rsb['status']=='ok' and rsb['session_id']==meta['recording_session_id']
        assert clip['y_phone'] in (0,1)
        for dev in ('apple_watch','iphone'):
            assert np.allclose(rsb['R_MI'][dev],meta['calibration']['R_MI'][dev])
        n=len(pred['pw']);joint=float(((pred['pw']==clip['y_watch'])&(pred['pp']==clip['y_phone'])).mean())
        primary=read(resolve_path(f['run_dir'])/f"evaluations/{f['test_subject']}/metrics_real_live.json")['by_clip'][path]
        assert n==primary['n'] and abs(joint-primary['joint_acc'])<1e-10
        c={**prov,'id':ident,'subject':f['test_subject'],'fold':foldid,'path':path,'clip_id':Path(path).name,
           'action_cn':action,'kind':kind,'yw':clip['y_watch'],'yp':clip['y_phone'],'duration_s':clip['n_frames']/prov['fps'],
           'n':n,'joint_acc':joint,'rsb_file':str(rsb_file),'rsb_sha256':digest(rsb_file),'rsb_source':rsb['source_kind'],
           'watch_acc':primary['watch_acc'],'phone_acc':primary['phone_acc'],
           'pose_conditions':'Known true placement + supplied RSB, 2 IMUs, no UWB; not a zero-calibration cascade.'}
        name=f"{ident}_{c['subject']}_{c['clip_id']}"
        c.update(image=f'assets/{name}.png',video=f'assets/{name}_pose_positions.mp4',predictions=f'tables/{name}.npz',pose=f'pose/{name}.npz')
        plot_case(c,clip,pred,out/c['image']);np.savez_compressed(out/c['predictions'],**pred)
        cases.append(c)
    save_json(out/'render_manifest.json',{'cases':cases,'pose_checkpoint':'checkpoints/weights.pth',
        'pose_checkpoint_sha256':digest(resolve_path('checkpoints/weights.pth')),'classification_family':FAMILY_DIR,
        'render_fps':10,'pose_input_fps':30,'translation_display':'root locked; estimated translation saved but not displayed',
        'calibration_assumption':'opening stationary windows assumed N-pose; no reference video/ground-truth body pose',
        'original_cases_omitted':{'02':'same-side wrist/hand pose-slot collision','04':'same-side wrist/hand pose-slot collision','06':'RSB unavailable'}})
    print(out/'render_manifest.json')


if __name__=='__main__':main()
