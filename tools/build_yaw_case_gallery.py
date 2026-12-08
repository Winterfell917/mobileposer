"""Prepare held-out yaw-only classification examples; never synthesize human motion."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import os
import re
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from torch.utils.data import DataLoader

from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.live import load_live_clip, build_live_index, LiveRmsPosDataset
from mobileposer_research.position.models import PosClassifier
from mobileposer_research.position.placement import EIGHT_PROTOCOL, check_checkpoint
from tools.eight_subject_cv import FAMILY_DIR, digest, save_json
from tools.summarize_eight_position_run import write_csv

OUT = "reports/2026-12-06/yaw_only_cases_v2"
CHOICES = [
    (1, "ArmsCrossingAcrossTorso_lw_lp_screen_in_g01", "胸前交叉手臂", "成功", "与案例5匹配动作、佩戴和手机朝向，跨人表现不同"),
    (2, "WalkingStraight_rw_rh_handheld_g01", "直线行走", "成功", "右腕+右手：覆盖手持手机"),
    (3, "LeftLegRaises_lw_lp_screen_in_g03", "左腿抬起", "基本成功", "保留短暂错误，避免只展示完美片段"),
    (4, "BoxingAlternateArms_rw_rh_handheld_g01", "交替出拳", "成功", "与案例6同动作、同手机手持侧，手表侧不同"),
    (5, "ArmsCrossingAcrossTorso_lw_lp_screen_in_g01", "胸前交叉手臂", "持续失败", "与案例1相同动作和佩戴，展示持续手机错误"),
    (4, "BoxingAlternateArms_lw_rh_handheld_g01", "交替出拳", "混合失败", "展示预测随时间变化，不能仅用片段投票掩盖"),
]
W = ["左腕", "右腕"]
P = ["左袋", "右袋", "左手", "右手"]
COLORS = ["#128b73", "#cb5b22", "#596bc1", "#b653a2"]


class MixedDraw(ImageDraw.ImageDraw):
    """Use a Latin font alongside the server's Chinese-only fallback font."""
    def text(self, xy, text, fill=None, font=None, **kwargs):
        x,y=xy
        latin=ImageFont.truetype(font_manager.findfont('DejaVu Sans'),font.size)
        for chunk in re.findall(r'[\x00-\xff]+|[^\x00-\xff]+',str(text)):
            f=latin if ord(chunk[0])<256 else font
            super().text((x,y),chunk,fill=fill,font=f,**kwargs)
            x+=self.textlength(chunk,font=f)


def read(path):
    return json.loads(path.read_text())


def write_once_csv(path, rows):
    if path.exists():
        with path.open(encoding='utf-8-sig') as f:
            old=list(csv.DictReader(f))
        assert old==[{k:str(v) for k,v in row.items()} for row in rows], f'Existing table differs: {path}'
    else:
        write_csv(path,rows)


@torch.no_grad()
def infer(fold, clip_path):
    cfg = load_config(resolve_path(fold["config"]))
    assert cfg["data"]["heading_aug"] == "uniform_yaw"
    assert cfg["data"].get("phone_orientation_aug", "none") == "none"
    split = read(resolve_path(fold["test_split"]))
    assert str(clip_path) in {str(resolve_path(split["source_root"])/p) for p in split["test_clips"]}
    clip = load_live_clip(clip_path, placement_protocol=EIGHT_PROTOCOL)
    index, meta, coverage = build_live_index([clip], cfg["data"]["window_len"], cfg["data"]["test_stride"])
    stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"])/"norm_stats.pt")
    ds = LiveRmsPosDataset([clip], index, window_len=cfg["data"]["window_len"], acc_scale=cfg["data"]["acc_scale"],
                          mean=stats["mean"], std=stats["std"], use_uwb=True)
    model = PosClassifier.from_config(cfg, evaluation=True).eval()
    checkpoint = resolve_path(fold["run_dir"])/"checkpoints/best_joint_acc.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    check_checkpoint(payload, cfg)
    model.load_state_dict(payload["model"])
    watches, phones = [], []
    for x, _, _ in DataLoader(ds, batch_size=128, shuffle=False):
        w,p=model(x)
        watches.append(w.softmax(-1).numpy()); phones.append(p.softmax(-1).numpy())
    wp, pp = np.concatenate(watches), np.concatenate(phones)
    predw,predp=wp.argmax(1),pp.argmax(1)
    fps=cfg["data"]["fps"]
    return clip, {"start_s":index[:,1].numpy()/fps,"end_s":(index[:,1].numpy()+cfg["data"]["window_len"])/fps,
                  "pw":predw,"pp":predp,"watch_prob":wp,"phone_prob":pp}, {
        "checkpoint":str(checkpoint.relative_to(resolve_path('.'))),"checkpoint_sha256":digest(checkpoint),
        "epoch":payload["epoch"],"config":fold["config"],"config_sha256":digest(resolve_path(fold["config"])),
        "norm_sha256":digest(resolve_path(cfg["data"]["out_dir"])/"norm_stats.pt"),
        "clip_sha256":digest(clip_path/"labels.pt"),"coverage":coverage,"fps":fps,
        "stride_s":cfg["data"]["test_stride"]/fps, "test_subject":fold["test_subject"]}


def plot_case(case, clip, pred, dest):
    fps=case["fps"]; t=np.arange(clip["n_frames"])/fps; ends=pred["end_s"]
    fig,axes=plt.subplots(5,1,figsize=(12,9),sharex=True,layout="constrained",
                         gridspec_kw={"height_ratios":[1,1.2,1.6,1.1,1.1]})
    for ax,truth,values,names,label in ((axes[0],case["yw"],pred["pw"],W,"手表位置"),
                                      (axes[1],case["yp"],pred["pp"],P,"手机位置")):
        ax.axhline(truth,color="#222",linestyle=":",linewidth=2,label="真实位置")
        for i,e in enumerate(ends):
            right=min(e+case["stride_s"],case["duration_s"])
            ax.plot([e,right],[values[i]]*2,color="#6154c4",linewidth=2.5)
            if values[i]!=truth:
                ax.axvspan(e,right,color="#d95f4b",alpha=.15)
        ax.plot([],[],color="#6154c4",label="窗口预测（末端展示）")
        ax.set(yticks=range(len(names)),yticklabels=names,ylim=(-.35,len(names)-.65),ylabel=label)
        ax.legend(loc="upper right",fontsize=8,ncol=2)
    for j in range(4):
        axes[2].plot(ends,pred["phone_prob"][:,j],color=COLORS[j],label=f"P({P[j]})",linewidth=1.5)
    axes[2].set(ylabel="手机四类概率",ylim=(-.04,1.09))
    axes[2].legend(ncol=4,loc="upper right",fontsize=8)
    uwb=clip["uwb"].numpy().copy();uwb[~clip["valid"].numpy()]=np.nan
    axes[3].plot(t,uwb,color="#137b86",linewidth=1,label="有效UWB")
    axes[3].set(ylabel="UWB / m")
    for key,color,label in (("acc_w","#5c84a1","手表"),("acc_p","#bd7628","手机")):
        a=torch.linalg.vector_norm(clip[key],dim=1).numpy();a[~clip["valid"].numpy()]=np.nan
        axes[4].plot(t,a,color=color,linewidth=.8,label=label)
    axes[4].set(ylabel="线加速度模长\nm/s²",xlabel="动作开始后时间 / s（3秒窗口结束后展示预测；不是逐帧姿态）")
    axes[4].legend(loc="upper right",ncol=2,fontsize=8)
    for ax in axes:
        ax.set_xlim(0,case["duration_s"]);ax.grid(alpha=.15)
        ax.axvspan(0,min(3,case["duration_s"]),color="#b8bfca",alpha=.15)
    fig.suptitle(f"{case['id']}  {case['subject']} / {case['action_cn']} / {W[case['yw']]}+{P[case['yp']]}\n"
                 f"独立测试 · yaw增强模型 · seed42 · {case['n']}窗口 · 联合准确率{case['joint_acc']*100:.1f}%",fontsize=14)
    fig.savefig(dest,dpi=160);plt.close(fig)


def movie(case,pred,plot_path,path,font_path):
    """Static placement diagram + real predictions; explicitly not motion reconstruction."""
    width,height=1280,800; rate=10
    font=lambda n:ImageFont.truetype(font_path,n)
    chart=Image.open(plot_path).convert('RGB');chart.thumbnail((890,690))
    base=Image.new('RGB',(width,height),'#f6f8fc');d=MixedDraw(base)
    d.text((25,15),f"{case['id']}  {case['subject']}  {case['action_cn']}  |  {case['kind']}",font=font(28),fill='#203550')
    d.text((25,54),'仅人体朝向增强模型 | 位置示意，不是动作重建；动作视频待补齐',font=font(20),fill='#9b4d1a')
    base.paste(chart,(380,100))
    d.text((30,105),'正面人体位置示意',font=font(22),fill='#203550')
    # Subject's left is screen-right in this front view.
    d.ellipse((150,155,210,215),outline='#9caaba',width=4)
    d.line([(180,215),(180,400),(130,600)],fill='#9caaba',width=6)
    d.line([(180,400),(230,600)],fill='#9caaba',width=6)
    d.line([(110,270),(180,240),(250,270)],fill='#9caaba',width=6)
    d.line([(110,270),(80,360),(65,420)],fill='#9caaba',width=6)
    d.line([(250,270),(280,360),(295,420)],fill='#9caaba',width=6)
    d.text((15,620),'右侧',font=font(18),fill='#53677e');d.text((280,620),'左侧',font=font(18),fill='#53677e')
    wp=[(280,360),(80,360)];pp=[(210,440),(150,440),(295,420),(65,420)]
    # Truth rings, separate from predicted dots.
    for x,y in (wp[case['yw']],pp[case['yp']]):d.ellipse((x-15,y-15,x+15,y+15),outline='#27364a',width=3)
    d.text((25,660),f"真值：{W[case['yw']]} + {P[case['yp']]}",font=font(21),fill='#24364f')
    d.text((25,696),'黑圈是真值；彩点为当前预测',font=font(17),fill='#53677e')
    d.text((25,758),'3秒窗口 / 0.5秒步长；窗口结束后更新。离线分类结果回放，不是实时系统测速。',font=font(18),fill='#53677e')
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-n','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24',
         '-s',f'{width}x{height}','-r',str(rate),'-i','-','-an','-c:v','libx264','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    env=dict(os.environ);env.pop('LD_LIBRARY_PATH',None)
    # The server has an older /usr/local mpg123 ahead of the system FFmpeg dependency.
    system_mpg=Path('/lib/x86_64-linux-gnu/libmpg123.so.0')
    if system_mpg.exists():env['LD_PRELOAD']=str(system_mpg)
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,env=env)
    for frame in range(int(np.ceil(case['duration_s']*rate))):
        t=frame/rate;im=base.copy();d=MixedDraw(im)
        i=int(np.searchsorted(pred['end_s'],t,side='right')-1)
        valid=i>=0 and t<pred['end_s'][i]+case['stride_s']+1e-6
        if valid:
            pw,ph=int(pred['pw'][i]),int(pred['pp'][i]);correct=pw==case['yw'] and ph==case['yp']
            color='#158c72' if correct else '#cf4b3e'
            for x,y in (wp[pw],pp[ph]):d.ellipse((x-8,y-8,x+8,y+8),fill=color)
            label=f"预测：{W[pw]} + {P[ph]}"
            d.text((25,723),label,font=font(21),fill=color)
        else:
            d.text((25,723),'收集窗口中 / 无有效窗口',font=font(19),fill='#778599')
        d.rounded_rectangle((930,46,1245,83),radius=8,fill='#e5ebf3')
        d.text((946,49),f"t = {t:05.1f} / {case['duration_s']:.1f} s",font=font(22),fill='#24364f')
        # A playback bar, independent of the plotted chart's margins.
        d.rectangle((400,734,1240,742),fill='#d4dde8');d.rectangle((400,734,400+840*t/case['duration_s'],742),fill='#6154c4')
        proc.stdin.write(im.tobytes())
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=OUT)
    parser.add_argument('--resume-preparation',action='store_true',help='Resume an incomplete gallery without overwriting tables or images')
    args=parser.parse_args()
    out=resolve_path(args.output)
    if args.resume_preparation:
        assert out.is_dir() and not (out/'case_manifest.json').exists()
    else:
        out.mkdir(parents=True,exist_ok=False)
        for name in ('assets','tables'): (out/name).mkdir()
    font_path=font_manager.findfont('Droid Sans Fallback')
    plt.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'axes.unicode_minus':False})
    torch.set_num_threads(1)
    suite=read(resolve_path(FAMILY_DIR)/'suite_manifest.json')
    candidate_rows=[];case_rows=[];details=[]
    for f in suite['folds']:
        metrics=read(resolve_path(f['run_dir'])/f"evaluations/{f['test_subject']}/metrics_real_live.json")
        for p,m in metrics['by_clip'].items():
            candidate_rows.append({'fold':f['fold'],'subject':f['test_subject'],'path':p,'n':m['n'],
                                   'joint_acc':m['joint_acc'],'watch_acc':m['watch_acc'],'phone_acc':m['phone_acc']})
    write_once_csv(out/'tables/all_test_clips.csv',candidate_rows)
    for num,(foldnum,name,action,kind,reason) in enumerate(CHOICES,1):
        fold=next(f for f in suite['folds'] if f['fold']==foldnum)
        record=next(r for r in candidate_rows if r['fold']==foldnum and Path(r['path']).name==name)
        path=Path(record['path']);clip,pred,provenance=infer(fold,path)
        yw,yp=clip['y_watch'],clip['y_phone']
        joint=float(((pred['pw']==yw)&(pred['pp']==yp)).mean())
        assert abs(joint-record['joint_acc'])<1e-10
        assert len(pred['pw'])==record['n']
        rawmeta=read(path/'meta.json')
        case={**record,**provenance,'id':f'{num:02d}','action_cn':action,'kind':kind,'selection_reason':reason,
              'yw':yw,'yp':yp,'duration_s':clip['n_frames']/provenance['fps'],'clip_id':name,
              'session_id':rawmeta.get('recording_session_id',rawmeta.get('session_id')),
              'session_folder':rawmeta.get('session_folder_name'),
              'action_interval_in_session_s':rawmeta.get('formal_action_interval_s_from_session_start'),
              'motion_video_status':'not supplied; static placement diagram only'}
        prefix=f"{num:02d}_{record['subject']}_{name}"
        rows=[]
        for i in range(record['n']):
            rows.append({'window':i,'start_s':float(pred['start_s'][i]),'end_s':float(pred['end_s'][i]),
                'true_watch':W[yw],'true_phone':P[yp],'pred_watch':W[pred['pw'][i]],'pred_phone':P[pred['pp'][i]],
                'joint_correct':int(pred['pw'][i]==yw and pred['pp'][i]==yp),
                **{f'P_watch_{j}':float(pred['watch_prob'][i,j]) for j in range(2)},
                **{f'P_phone_{j}':float(pred['phone_prob'][i,j]) for j in range(4)}})
        write_once_csv(out/f'tables/{prefix}.csv',rows)
        image=out/f'assets/{prefix}.png';video=out/f'assets/{prefix}_positions.mp4'
        if not image.exists():plot_case(case,clip,pred,image)
        if not video.exists():movie(case,pred,image,video,font_path)
        case.update(image=image.relative_to(out).as_posix(),video=video.relative_to(out).as_posix())
        details.append(case)
        case_rows.append({k:case[k] for k in ('id','subject','clip_id','kind','n','joint_acc','watch_acc','phone_acc','duration_s','session_id','selection_reason')})
        print(f"{case['id']} {case['subject']} {name}: {joint:.3f}, video generated",flush=True)
    write_csv(out/'tables/selected_cases.csv',case_rows)
    save_json(out/'case_manifest.json',{'model_family':FAMILY_DIR,'phone_augmentation':False,'cases':details,
        'selection':'Purposive demonstration, not a representative sample. All cases are held-out test clips; metrics use full clips.',
        'motion_source':'No matching real video or full-body pose delivered. Do not present static diagrams as recovered movement.'})
    lines=['# 人体朝向增强模型：组会案例展示','','仅展示共同yaw增强的五折IMU+UWB模型；不包含手机朝向增强结果。',
        '全体测试联合准确率人员等权82.89%，范围68.25%–93.50%。下列片段是有目的挑选的演示，不能代替总体结果。','',
        '**当前动作视频/全身姿态未交付。MP4展示真实位置预测随时间变化，人体轮廓仅作静态位置示意，不是人体动作重建。**',
        '每个片段完整展示，不只截取正确区间；初始3秒无预测，之后每0.5秒显示刚结束的3秒窗口结果。该回放不是实时性能测量。','',
        '| 编号 | 测试人员 | 动作及佩戴 | 类型 | 正确窗口/全部 | 联合准确率 |','|---|---|---|---|---:|---:|']
    for c in details:
        lines.append(f"| {c['id']} | {c['subject']} | {c['action_cn']} / {W[c['yw']]}+{P[c['yp']]} | {c['kind']} | {round(c['joint_acc']*c['n'])}/{c['n']} | {100*c['joint_acc']:.2f}% |")
    lines+=['','## 建议播放顺序','','先讲总体五折指标，再播01（成功）、02（手持）、03（偶发错误）；04可作补充。',
        '随后将01与05配对展示：同动作、同佩戴、同手机朝向，不同受试者的表现仍有差别。不能由这一对片段推断唯一根因。',
        '最后播06展示时变失败；04与06同是出拳、手机在右手，但手表侧不同，因此不是严格单变量对照。','',
        '可以对老师说：“独立测试上多数窗口已经能判断设备位置；这里展示几条完整成功片段及失败片段。持续手机错误说明跨人的问题尚未完全解决，下一步需要定位条件差异。”','',
        '## 文件','', '打开`index.html`可选择案例并播放位置示意MP4，也可在有对应动作视频后本地选择文件同步播放；不会上传视频。',
        '`assets/`包含6张时间图和6个位置预测MP4，可直接用于汇报；`tables/`含所有527条测试片段指标、所选案例与逐窗口概率。',
        '`case_manifest.json`保存权重SHA、完整片段路径、原始session ID、动作在session中的时间区间，便于匹配动作视频。',
        '动作视频若从原录制session起点开始，播放器中偏移填动作起始秒；若视频已经裁到动作开始，填0。应确认同步事件后再展示。','']
    for c in details:
        lines += [f"## {c['id']} {c['subject']} {c['action_cn']}：{c['kind']}",'',c['selection_reason'],'',f"![时间图]({c['image']})",'',f"[播放位置预测示意]({c['video']})",'']
    (out/'README.md').write_text('\n'.join(lines))
    html='''<!doctype html><html lang="zh"><meta charset="utf-8"><title>人体朝向增强 · 测试案例</title>
<style>body{font:17px system-ui;background:#f4f7fb;color:#24364f;margin:30px}h1{font-size:28px}.row{display:flex;gap:18px}.panel{flex:1;min-width:0;background:white;padding:16px;border-radius:12px}video{width:100%;max-height:580px;background:#18212d}select,input,button{font:inherit;padding:7px}#note{color:#9b4d1a}img{width:100%}</style>
<h1>人体朝向增强后的设备位置分类 · 独立测试案例</h1><p>只使用共同yaw增强模型。全体人员等权联合准确率82.89%；案例为有目的挑选，非随机样本。</p>
<select id="cases"></select><p id="summary"></p><div class="row"><div class="panel"><h3>动作视频</h3>
<p id="note">尚无对应视频。右侧人体轮廓是位置示意，不是动作重建。</p><input type="file" id="file" accept="video/*"><p>视频时间 = 动作时间 + <input type="number" id="offset" value="0" step="0.01" style="width:90px"> 秒</p><video id="motion" controls></video><p id="source"></p></div>
<div class="panel"><h3>位置预测回放</h3><video id="pred" controls></video><p>完整3秒窗口结束后展示；初始3秒无预测。播放/拖动右侧视频可同步左侧。</p></div></div>
<p id="identity"></p><img id="chart"><script>const data=CASES;const sel=document.querySelector('#cases'),pred=document.querySelector('#pred'),motion=document.querySelector('#motion'),offset=document.querySelector('#offset');let url=null;
data.forEach((c,i)=>sel.add(new Option(c.id+' '+c.subject+' '+c.action_cn+' / '+c.kind,i)));
function load(){const c=data[sel.value||0];pred.src=c.video;document.querySelector('#chart').src=c.image;document.querySelector('#summary').textContent='全片段联合准确率 '+(100*c.joint_acc).toFixed(2)+'% · '+c.n+'窗口 · '+c.duration_s.toFixed(1)+'秒';document.querySelector('#identity').textContent=c.clip_id;document.querySelector('#source').textContent='匹配session: '+c.session_id+'；原session动作区间: '+JSON.stringify(c.action_interval_in_session_s);motion.pause();motion.removeAttribute('src');motion.load();if(url)URL.revokeObjectURL(url);url=null;document.querySelector('#file').value='';offset.value=0;}
function sync(force=false){if(!url||!Number.isFinite(motion.duration))return;const t=pred.currentTime+Number(offset.value);if(t<0||t>motion.duration){motion.pause();return;}if(force||Math.abs(motion.currentTime-t)>.2)motion.currentTime=t;motion.playbackRate=pred.playbackRate;}
sel.onchange=load;document.querySelector('#file').onchange=e=>{if(!e.target.files[0])return;if(url)URL.revokeObjectURL(url);url=URL.createObjectURL(e.target.files[0]);motion.src=url;document.querySelector('#note').textContent='请核实视频与session匹配并设置时间偏移；视频仅在本地读取。';};motion.onloadedmetadata=()=>sync(true);pred.ontimeupdate=()=>sync();pred.onseeking=()=>sync(true);pred.onplay=()=>{sync(true);if(url)motion.play().catch(()=>{});};pred.onpause=()=>motion.pause();pred.onratechange=()=>sync(true);offset.onchange=()=>sync(true);load();</script></html>'''
    (out/'index.html').write_text(html.replace('CASES',json.dumps(details,ensure_ascii=False)))
    print(out,flush=True)


if __name__=='__main__':main()
