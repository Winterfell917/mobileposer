"""Legacy MobilePoser worker. Launch from mobileposer/; parent supplies absolute manifest.

Uses known placements and R_SB only for pose visualization, never for classification.
The separate process isolates upstream imports (config/models/articulate) from research modules.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageFont
from matplotlib import font_manager


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',required=True)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--case-id',help='Render only this case when recovering an interrupted job')
    args=parser.parse_args()
    file=Path(args.manifest);out=file.parent;manifest=json.loads(file.read_text())
    os.environ.setdefault('PYOPENGL_PLATFORM','egl')
    import config
    config.model_config.device=torch.device(args.device)
    from models import MobilePoserNet
    from mobileposer_research.common.paths import resolve_path
    from tools.eight_subject_cv import digest
    from tools.build_yaw_case_gallery import MixedDraw,W,P
    from experiments.week3_pos_rsb.pyrender_smpl import PyrenderSMPL,look_at
    model=MobilePoserNet().to(args.device).eval()
    ckpt=resolve_path(manifest['pose_checkpoint']);assert digest(ckpt)==manifest['pose_checkpoint_sha256']
    model.load_state_dict(torch.load(ckpt,map_location=args.device,weights_only=False),strict=True)
    torch.set_num_threads(1)
    renderer=PyrenderSMPL(model.bodymodel.face,width=490,height=650)
    fontfile=font_manager.findfont('Droid Sans Fallback');font=lambda size:ImageFont.truetype(fontfile,size)
    for c in manifest['cases']:
        if args.case_id and c['id']!=args.case_id:continue
        dest=out/c['video'];assert not dest.exists()
        labels=torch.load(Path(c['path'])/'labels.pt',map_location='cpu',weights_only=False)
        assert labels['motion_valid'].all(), 'Do not silently interpolate invalid IMU frames'
        assert digest(Path(c['rsb_file']))==c['rsb_sha256']
        rsb=json.loads(Path(c['rsb_file']).read_text())
        ori=labels['orientation'].float();acc=labels['acceleration'].float()
        f=torch.tensor([rsb['R_SB'][dev] for dev in ('apple_watch','iphone')],dtype=ori.dtype)
        ori=ori@f
        n=len(ori);a=torch.zeros(n,5,3);r=torch.zeros(n,5,3,3)
        assert c['yp']<2
        a[:,c['yw']]=acc[:,0]/30;r[:,c['yw']]=ori[:,0]
        a[:,c['yp']+2]=acc[:,1]/30;r[:,c['yp']+2]=ori[:,1]
        x=torch.cat((a.flatten(1),r.flatten(1)),1).unsqueeze(0).to(args.device)
        model.reset()
        with torch.no_grad():
            pose,_,tran,_=model.forward_offline(x,[n]);pose=pose.reshape(n,24,3,3)
            assert torch.isfinite(pose).all() and torch.isfinite(tran).all()
            ids=torch.arange(0,n,3,device=pose.device)
            verts=[]
            for chunk in ids.split(32):
                _,_,v=model.bodymodel.forward_kinematics(pose[chunk],calc_mesh=True)
                verts.append(v.cpu().numpy())
            verts=np.concatenate(verts)
        np.savez_compressed(out/c['pose'],pose=pose.cpu().numpy(),translation=tran.cpu().numpy(),
                            fps=np.asarray(30),R_SB=f.numpy(),true_watch=c['yw'],true_phone=c['yp'])
        pred=np.load(out/c['predictions'])
        # One camera for the full clip. Root translation is deliberately not shown.
        lo=verts.reshape(-1,3).min(0);hi=verts.reshape(-1,3).max(0);center=(lo+hi)/2
        extent=max(float(np.linalg.norm(hi-lo)/2),.9)
        cam=look_at(center+np.array([.35*extent,.12*extent,3.7*extent]),center)
        chart=Image.open(out/c['image']).convert('RGB');chart.thumbnail((885,685))
        env=dict(os.environ,LD_PRELOAD='/lib/x86_64-linux-gnu/libmpg123.so.0');env.pop('LD_LIBRARY_PATH',None)
        cmd=['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-pix_fmt','rgb24','-s','1440x900','-r','10','-i','-',
             '-an','-c:v','libx264','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
        proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,env=env)
        for i,v in enumerate(verts):
            t=i/10;frame=Image.new('RGB',(1440,900),'#f5f7fb');d=MixedDraw(frame)
            rgb=renderer.render(v,rgba=(.36,.57,.78,1),cam_pose=cam,center=center,extent=extent)
            frame.paste(Image.fromarray(rgb),(15,126));frame.paste(chart,(540,126))
            d.text((25,15),f"{c['id']}  {c['subject']}  {c['action_cn']} | {c['kind']}",font=font(30),fill='#203550')
            d.text((25,57),'左：已知位置 + RSB 的估计姿态（非真值、根部固定）  |  右：仅人体朝向增强的位置分类',font=font(22),fill='#875319')
            d.text((25,94),'非免标定端到端结果；姿态网络不使用UWB。分类预测不用于驱动左侧人体。',font=font(19),fill='#52677d')
            k=int(np.searchsorted(pred['end_s'],t,side='right')-1)
            d.text((25,790),f"位置真值：{W[c['yw']]} + {P[c['yp']]}",font=font(25),fill='#24364f')
            if k>=0 and t<pred['end_s'][k]+c['stride_s']:
                pw,pp=int(pred['pw'][k]),int(pred['pp'][k]);color='#138a70' if (pw,pp)==(c['yw'],c['yp']) else '#c54a37'
                d.text((25,830),f"分类预测：{W[pw]} + {P[pp]}",font=font(25),fill=color)
            else:d.text((25,830),'分类预测：等待有效3秒窗口',font=font(23),fill='#76879a')
            d.text((550,828),f"t={t:.1f}s / {c['duration_s']:.1f}s   全片段联合准确率 {c['joint_acc']*100:.2f}%",font=font(25),fill='#24364f')
            d.rectangle((550,875,1410,882),fill='#d6dfea');d.rectangle((550,875,550+860*t/c['duration_s'],882),fill='#6254c4')
            proc.stdin.write(frame.tobytes())
            if i in [len(verts)//3,2*len(verts)//3]:frame.save(out/'assets'/f"{c['id']}_preview_{i}.png")
        proc.stdin.close();assert proc.wait()==0
        print(c['id'],c['subject'],'rendered',len(verts),'frames',flush=True)
    renderer.close()
    (out/('render_complete.json' if not args.case_id else f'render_complete_{args.case_id}.json')).write_text(json.dumps({'cases':len(manifest['cases']) if not args.case_id else 1,'pose_checkpoint_sha256':digest(ckpt),
        'pose_source':'Known placement + supplied RSB + pretrained MobilePoser','not_ground_truth':True,'not_calibration_free':True},indent=2))


if __name__=='__main__':main()
