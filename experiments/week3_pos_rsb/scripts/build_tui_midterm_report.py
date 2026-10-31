#!/usr/bin/env python3
"""按学推计划《中期报告》模板栏目生成填写稿（.docx）。

模板：曹琳东-未央书院-2024012517-2026年学推计划中期报告.doc
栏目与字数要求严格对齐；封面起止年限与模板一致。
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor, Emu, Inches

EXP = Path(__file__).resolve().parents[1]
ASSET = EXP / "outputs" / "poster_assets"
OUT = EXP / "outputs" / "曹琳东-未央书院-2024012517-2026年学推计划中期报告.docx"
UWB_FIG = EXP / "pos_cls+uwb" / "dataset" / "eval_labels" / "Walking" / "uwb_walking_four.png"
BAR_FIG = ASSET / "joint_uwb_bar.png"
MOT_FIG = ASSET / "motion_joint_bar.png"
PIPE_FIG = ASSET / "cascade_pipeline.png"
CJK_TTF = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
FONT = "Droid Sans Fallback"
PURPLE = RGBColor(0x58, 0x26, 0x7E)


def han_count(s: str) -> int:
    return len(re.findall(r"[\u4e00-\u9fff]", s))


def set_run(run, size=12, bold=False, color=None, font=FONT):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = font
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), font)
    rFonts.set(qn("w:hAnsi"), font)
    rFonts.set(qn("w:eastAsia"), font)


def add_p(doc, text, size=12, bold=False, align="left", space_after=8, first_line=True, color=None):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.space_before = Pt(0)
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    if first_line and align == "left":
        pf.first_line_indent = Cm(0.74)
    if align == "center":
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.first_line_indent = Cm(0)
    elif align == "right":
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        pf.first_line_indent = Cm(0)
    elif align == "justify":
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    set_run(run, size=size, bold=bold, color=color)
    return p


def add_heading_cn(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(12)
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run(text)
    set_run(run, size=16, bold=True, color=PURPLE)
    return p


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.paragraph_format.space_after = Pt(10)
    p.paragraph_format.space_before = Pt(4)
    run = p.add_run(text)
    set_run(run, size=10.5, bold=False)
    return p


def shade_cell(cell, hex_color: str):
    tc = cell._tePr if False else cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), hex_color)
    shd.set(qn("w:val"), "clear")
    tcPr.append(shd)


def set_cell_border(cell):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = OxmlElement("w:tcBorders")
    for edge in ("top", "left", "bottom", "right"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "8")
        el.set(qn("w:color"), "58267E")
        tcBorders.append(el)
    tcPr.append(tcBorders)


def fill_table(table, rows, header=True):
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = table.cell(i, j)
            cell.text = ""
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            run = p.add_run(str(val))
            is_h = header and i == 0
            set_run(run, size=10.5, bold=is_h, color=RGBColor(0xFF, 0xFF, 0xFF) if is_h else RGBColor(0x2C, 0x1E, 0x3A))
            set_cell_border(cell)
            if is_h:
                shade_cell(cell, "58267E")
            elif i % 2 == 0:
                shade_cell(cell, "EEEAF6")


def add_picture_safe(doc, path: Path, width_cm=15.2):
    if not path.exists():
        add_p(doc, f"（缺图：{path}）", first_line=False, align="center", size=10.5)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    run = p.add_run()
    run.add_picture(str(path), width=Cm(width_cm))


def make_pipeline(path: Path) -> None:
    fp = font_manager.FontProperties(fname=CJK_TTF)
    fig, ax = plt.subplots(figsize=(11.2, 2.15), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 2.15)
    ax.axis("off")
    boxes = [
        (0.15, "观测", "加速度与朝向\n加测距（米）"),
        (2.95, "第一步", "位置分类\n左右腕与左右袋"),
        (5.75, "第二步", "估计安装转角\n拧回骨骼坐标系"),
        (8.55, "第三步", "姿态网络\n全身关节位置"),
    ]
    for x, a, b in boxes:
        ax.add_patch(
            plt.Rectangle((x, 0.35), 2.35, 1.55, fill=True, facecolor="#F4F1FA", edgecolor="#7030A0", linewidth=1.4, joinstyle="round")
        )
        ax.text(x + 1.175, 1.48, a, ha="center", va="center", fontsize=12, color="#660066", fontproperties=fp, fontweight="bold")
        ax.text(x + 1.175, 0.85, b, ha="center", va="center", fontsize=9.5, color="#2C1E3A", fontproperties=fp)
    for x in (2.50, 5.30, 8.10):
        ax.annotate("", xy=(x + 0.42, 1.12), xytext=(x, 1.12), arrowprops=dict(arrowstyle="->", color="#7030A0", lw=1.6))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


# ---------- 正文（摘要、成果禁止英文字母） ----------
ABSTRACT = (
    "本项目研究在未知佩戴条件下，仅用一块手表和一部手机估计全身姿态。"
    "日常生活中手表可能戴在左腕或右腕，手机可能放在左袋或右袋，并且设备相对骨骼还存在未知、在短时间内近乎恒定的安装转角。"
    "若假定佩戴位置和安装转角已知，一旦日常佩戴偏离该假定，姿态误差会明显变大。"
    "中期工作把问题拆成三级联：先判断左右腕与左右袋，再估计安装转角并拧回骨骼坐标系，最后送入已有姿态网络。"
    "针对安装转角，比较了旋转空间均匀采样与贴合日常佩戴的分部位结构化先验，确认后者更接近真实使用。"
    "针对左右口袋容易混淆的瓶颈，把手表与手机之间的超宽带距离作为几何约束接入位置分类器。"
    "在公开动作捕捉数据上，合成验证集窗级联合正确率达到百分之九十四点二；右袋组合相对无距离基线提高约二十到二十三个百分点。"
    "同步完成真机录制与评测协议。走路时同侧与对侧距离曲线可以分开，但惯性信号存在域差，零样本联合正确率仅约百分之十三。"
    "后期将用自采数据微调分类器，并贯通后两级，而不是在合成域继续堆大规模窗口。"
)

SEC2 = [
    (
        "（一）项目目标与总体安排"
        "本项目起止时间为二零二六年六月至十二月。总体目标是：在手表加手机这一稀疏可穿戴配置下，"
        "当佩戴槽位未知、设备相对骨骼的安装转角也未知时，仍能估计全身姿态。"
        "对照系统是佩戴位置已知、安装转角已知的稀疏惯性姿态方法。本项目不改姿态网络的主体结构，"
        "而是在其前面增加可学习的位置分类与安装外参估计，形成可插拔的级联。"
        "中期节点对应十月。已完成的核心是第一级位置分类在未知安装下的可训练协议、结构化先验、"
        "超宽带距离接入，以及苹果手表与手机的真机采集和评测。第二级外参网络沿用既有双设备模型并冻结，"
        "第三级姿态网络沿用公开权重、本阶段不重训。后期将在真机微调后的位置头之上贯通第二、三级，并做全身误差评测。"
    ),
    (
        "（二）观测模型与级联定义"
        "记骨骼坐标系到世界系的旋转为身体朝向，设备坐标系到骨骼系的安装转角为未知量。"
        "网络能看到的朝向是身体朝向右乘安装转角后的复合旋转；线加速度按本项目约定不随安装转角拧转。"
        "安装转角在一个九十帧窗口（约三秒、三十赫兹）内保持恒定，对网络不可见；不同窗口可以不同。"
        "佩戴槽位取四组合：左腕左袋、左腕右袋、右腕左袋、右腕右袋。第一级输出手表左右与手机左右两个二分类头；"
        "窗级联合正确率要求同一窗口两头同时正确，而不是把两个单头正确率相乘。"
        "序列级联合正确率则按「一条动作序列加一种佩戴组合」把窗口收成一桶再做多数投票，回答整段能不能给出正确佩戴。"
        "第二级在给定槽位条件下估计安装转角；第三级把校准后的惯性量送入姿态网络，输出蒙皮人体模型的关节。"
        "级联填槽按窗口进行：每个滑窗用自己的第一级槽位去调第二级，重叠帧由后窗覆盖，不再做整段投票。"
    ),
    (
        "（三）安装先验：从均匀旋转到分部位结构化采样"
        "若把安装转角当成整个三维旋转群上的均匀随机量，集合上可以覆盖任意朝向，但对日常佩戴过宽："
        "手表主要绕前臂长轴旋转表带，另两轴只有小幅倾斜；手机在口袋里主要是正放、倒放、屏幕朝外或朝里四类翻转，再叠加小幅晃动。"
        "本阶段并列训练了两套第一级网络。其一在旋转群上按均匀单位四元数采样；其二按上述分部位规则采样，称为结构化先验。"
        "二者的观测方程、窗口长度、训练数据划分完全相同，权重分目录存放，数字不混用。"
        "结构化先验下，公开动作捕捉验证集的窗级联合正确率约为百分之九十一点五，手表头约百分之九十八，手机头约百分之九十三；"
        "公开稀疏惯性基准的四组合联合正确率约为百分之八十三、百分之六十八、百分之八十二、百分之六十九，右袋明显更差。"
        "均匀旋转采样更难：同一验证集联合正确率降至约百分之七十四点二，真机四组合约百分之二十九到百分之三十七。"
        "结论是：未知安装下位置分类可以做，但必须把先验收紧到日常佩戴，否则第一级会成为整条级联的短板。"
        "后续超宽带实验全部建立在结构化先验上，不再把均匀旋转那一套权重载入二十五维网络。"
    ),
    (
        "（四）位置分类网络、数据与训练协议"
        "第一级采用双头双向长短期记忆网络。每个设备取三轴线加速度加九维旋转矩阵拉直，两设备共二十四维；"
        "接入距离后变为二十五维。训练数据来自公开动作捕捉库中的三子集，正向运动学后在与公开预处理一致的四个蒙皮顶点上取惯性量，"
        "在线按当前先验注射安装转角，不把展开窗口写到磁盘。过滤后共五千三百八十七条序列，训练窗口三十三万六千四百一十二，"
        "验证窗口七万九千六百三十六。测试使用公开稀疏惯性姿态基准的一百六十七条录制流，同样先视为骨骼系观测再注射安装转角。"
        "窗长九十、训练步长十五。优化四十轮，按验证集联合正确率存最优权重。"
        "结构化先验、不接距离的对照最优约第三十五轮，验证联合正确率百分之九十一点五。"
        "第二级不重训，加载已有双设备外参网络；第三级加载公开姿态权重。这样可以把「位置错了对外参和姿态罚多少」从「外参网络本身的域差」里分开看。"
    ),
    (
        "（五）把每帧超宽带距离接到第一级"
        "真机走路时，手表固定左腕、手机换左右袋，同侧距离大约零点二到零点七米并随步态振荡，对侧大约零点四到一点四米，曲线分得很开。"
        "左右袋混淆正是二十四维网络的主要瓶颈，因此把手表与手机的世界系欧氏距离（单位米）接到分类器最后一维。"
        "该距离只依赖两点位置，不乘安装转角，也不做偏航对齐。公开数据没有模块测距，于是用与仿惯性相同的四个蒙皮顶点"
        "（左腕、右腕、左大腿、右大腿）按当前佩戴组合取出对应一列，训练时再加标准差三厘米的高斯噪声并截断为非负。"
        "归一化统计在二十五维上重算，距离通道均值约零点四七米、标准差约零点二一米，不再套用加速度的缩放系数。"
        "第二级仍然只吃二十四维惯性，级联脚本给位置头拼接距离、给外参头保持原输入。本阶段不重训第二、三级。"
        "造数前对一条动作捕捉片段做了蒙皮核对：四顶点距离相对全网格再取值的最大绝对误差约为千万分之二点四米，说明几何实现没有取错点。"
    ),
    (
        "（六）合成域结果（仿距离，不是模块测距）"
        "二十五维网络训练四十轮，最优为第三十八轮，验证集手表、手机、联合正确率分别为百分之九十八点七、百分之九十五点一、百分之九十四点二。"
        "第一轮联合已达百分之八十七点九，说明距离从一开始就在拉手机头。验证损失后半段回升，存在过拟合，但联合正确率在第十六轮之后稳定在百分之九十三点六到百分之九十四点二，选第三十八轮合理。"
        "下表与柱状图给出与二十四维对照。公开稀疏惯性基准每组合六千零三个窗口、一百六十七条序列。仿距离主要抬手机头："
        "右袋两个组合的联合正确率分别从百分之六十八点四、百分之六十九点五升到百分之八十八点九、百分之九十二点六。"
        "最差组合仍是左腕右袋，手机头约百分之八十九点五，错几乎都是右袋判成左袋。"
        "按动作看，上肢大幅运动和贴地动作更差，走路仍然最高。必须强调：该基准上的距离由真值姿态正向运动学得到，"
        "只有训练时的三厘米噪声，没有非视距、漏测和天线偏置，因此只能证明「干净几何差对左右袋有用」，不能当成真机模块已经可用。"
    ),
    (
        "（七）真机采集、评测协议与结果"
        "真机使用苹果手表与苹果手机，计划十类动作、左右口袋、两次重复，共四十段；手表始终左腕。实际评测三十四段，"
        "缺少站立的两次重复和单脚跳四段。每段约二十秒、三十赫兹。评测时不再注射假的安装转角，因为真实安装已经含在观测里："
        "加速度与朝向由设备系经标定旋转变到世界系。第二十五维优先用手机上报的距离，缺测时用手表通道；"
        "窗长九十、步长十五，手表惯性或距离凑不满连续九十帧的窗口丢弃。可能窗口一千一百九十，有效九百七十七，覆盖三十四段。"
        "混合联合正确率仅百分之十三点三，手表头百分之四十三点六，手机头百分之二十四点一；左腕左袋百分之十八点四，左腕右袋百分之八。"
        "序列级三十四段里只对五段。对照同一权重在仿距离基准上左腕左袋百分之九十三点四、左腕右袋百分之八十八点九，涨幅没有搬到真机。"
        "单阈值规则（窗口平均距离大于零点四八米判右袋）就能把手机头做到约百分之七十八，而网络只有百分之二十四，说明几何本身可分，模型没有把它当尺子用。"
        "把距离打乱后联合正确率反而升到百分之二十一；把惯性换成训练集均值后升到百分之二十七。惯性经训练集标准化后，手表加速度标准差约二点二到二点六，远大于应有的一，共享编码器被带偏。"
        "混淆上看，真值全是左腕，却有五百五十一窗被判成右腕；真左腕左袋最常被判成右腕右袋。这与「先手表判错、再把同侧短距离映射到另一侧同侧」一致。"
    ),
    (
        "（八）与预期目标的对照，以及允许写明的未完成项"
        "立项时预期中期应打通未知佩戴下的位置分类，并验证几何约束能否缓解口袋混淆，同时建立真机数据闭环。"
        "合成域上这两点已经达到：结构化先验使未知安装可分，仿距离把右袋联合正确率拉高约二十个百分点，验证集联合正确率百分之九十四点二。"
        "真机闭环已经建立，但零样本迁移失败。按学推计划填写说明，基础研究允许探索和失败，关键看工作状况和发展态势。"
        "失败原因已经定位为惯性域差主导，而不是窗口太少、标签写反或距离曲线不可分。第二、三级在均匀旋转设定下有过完整评测，"
        "用于确认「第一级对了以后外参和姿态能吃到多少上界」；在结构化先验加距离的设定下，本阶段有意冻结后两级，避免和旧权重混用。"
        "因此，中期完成度应表述为：第一级合成域目标达成，真机目标转为「定位失败并给出可执行的微调方案」，后两级贯通放到后期。"
    ),
    (
        "（九）后期研究计划（二零二六年十月至十二月）"
        "第一，用自采真机数据微调二十五维位置分类器，而不是从零堆三十三万合成窗口。采集按四组合、难动作、每种安装若干条、左右口袋，"
        "训练与测试隔日、按整段留出，避免把同一条录音切成窗后泄漏。第二，把惯性与距离拆开做消融：只输入距离时能否分左右袋；"
        "确认距离能独立工作后再与惯性联合，避免再学出「惯性—距离模板」。第三，补齐右腕组合、单脚跳和站立缺失段，并处理手表通道空洞，不用硬插值去评完整窗。"
        "第四，微调稳定后，把预测槽位送入冻结的第二级，再进第三级，在真机上报告安装转角误差和骨盆对齐后的全身关节误差，并与「槽位真值」上界对照。"
        "第五，若距离在真机上仍不稳定，再考虑把非视距和双边各报一次的偏置写进训练噪声，而不是继续加大三厘米高斯。"
        "时间上，十月完成补采与微调协议，十一月给出真机位置分类可达指标，十二月贯通级联并撰写结题材料。"
    ),
    (
        "（十）方法学上已澄清、避免后续混用的口径"
        "加速度合成来自蒙皮顶点的二阶差分，与苹果系统给出的用户加速度一样不含重力，因此真机变差不能归因于「训练没加重力、测试加了重力」。"
        "均匀旋转与结构化先验的权重分目录存放；二十四维与二十五维网络不能互相加载。真机评测文件单独写出，不覆盖合成域日志。"
        "窗级联合正确率与序列级多数投票是两套指标，报告里同时给出，避免用投票掩盖窗口级失败。真机目前只有左腕，不能外推右腕。"
        "以上口径已经写进实验说明，保证中期到结题的数字可以追溯。"
    ),
]

SEC3 = [
    (
        "本阶段达成的指标性结果如下，合成数字与真机数字分开写，不混用。"
        "其一，未知安装下的位置分类管线已经可训练、可复现。公开动作捕捉验证集上，分部位结构化先验、不接距离时窗级联合正确率百分之九十一点五；"
        "接入仿距离后第三十八轮达到百分之九十四点二，手表头百分之九十八点七，手机头百分之九十五点一。训练窗口三十三万余、验证窗口近八万。"
        "前三十帧即可给出槽位的比例在验证集约为百分之九十三，中位耗时约一秒。"
        "其二，仿距离对左右口袋有效。公开稀疏惯性基准上，左腕左袋、左腕右袋、右腕左袋、右腕右袋的联合正确率由百分之八十三点五、百分之六十八点四、百分之八十二点一、百分之六十九点五"
        "提高到百分之九十三点四、百分之八十八点九、百分之八十九点四、百分之九十二点六，右袋提高约二十到二十三个百分点。"
        "同一套序列级多数投票后，右袋仍是最难组合，说明错误往往整段系统性出现，投票救不回来。几何实现误差小于百万分之一米量级。"
        "其三，真机协议已经跑通。三十四段、九百七十七窗，模块测距混合联合正确率百分之十三点三，序列级三十四段只对五段。"
        "单阈值用窗口平均距离分袋可达约百分之七十八，网络手机头只有百分之二十四，说明失败不在几何不可分，而在惯性域差。"
        "其四，难动作已经定位：合成测试中俯卧撑、拳击、全力拍手的四组合平均联合正确率分别约为百分之五十八、百分之六十六、百分之六十九，走路约为百分之九十八，后期补采优先这些难动作。"
        "其五，后两级本阶段冻结，避免与旧实验权重混用；后期在微调后的位置头上贯通，再报告安装转角误差和骨盆对齐后的全身关节误差。"
        "上述指标均来自本项目独立目录中的验证日志，不把均匀旋转实验的数字填进本表。"
    )
]


def build() -> None:
    make_pipeline(PIPE_FIG)
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(2.4)
    sec.bottom_margin = Cm(2.4)
    sec.left_margin = Cm(2.5)
    sec.right_margin = Cm(2.5)

    # 封面
    add_p(doc, "清华大学大学生学术研究推进计划", size=18, bold=True, align="center", first_line=False, space_after=6)
    add_p(doc, "中  期  报  告", size=22, bold=True, align="center", first_line=False, space_after=24, color=PURPLE)
    meta = [
        ("课题名称：", "未知佩戴条件下基于手表与手机的稀疏惯性人体姿态估计"),
        ("申 请 人：", "曹琳东"),
        ("学    号：", "2024012517"),
        ("依托单位：", "清华大学未央书院"),
        ("指导老师：", "____________________"),
        ("起止年限：", "2026年6月  至  2026年12月"),
    ]
    for k, v in meta:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(3.2)
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.space_after = Pt(10)
        r1 = p.add_run(k)
        set_run(r1, size=14, bold=True)
        r2 = p.add_run(v)
        set_run(r2, size=14, bold=False)
    add_p(doc, "", first_line=False, space_after=24)
    add_p(doc, "清华大学科研院", size=14, bold=False, align="center", first_line=False, space_after=2)
    add_p(doc, "共青团清华大学委员会", size=14, bold=False, align="center", first_line=False, space_after=2)
    add_p(doc, "二〇二六年十月", size=14, bold=False, align="center", first_line=False, space_after=18)

    add_heading_cn(doc, "填 写 说 明")
    notes = [
        "一、大学生学术研究推进计划（简称学推计划）资助项目实施过程中，项目负责人须按要求认真填报《中期报告》，以此作为资助项目研究工作的重要档案，并作为项目后期评估的主要依据；",
        "二、项目负责人及其合作者应认真阅读学推计划资助项目和财务管理的有关规定、办法，在项目研究工作的基础上，实事求是地撰写《中期报告》并提供必要的附件材料，保证填报内容真实、数据准确；",
        "三、《中期报告》由报告正文、经费决算表等部分组成。",
        "四、学推计划强调科学道德和良好的学风，反对弄虚作假和浮躁作风，要求认真工作、填报材料实事求是。基础研究允许探索和失败，关键看工作状况和发展态势。如有这种情况，也请在报告中实事求是地反映出来。",
    ]
    for t in notes:
        add_p(doc, t, size=10.5, first_line=True, space_after=6)

    # 一、摘要
    add_heading_cn(doc, "一、项目摘要")
    info = [("项目名称", "未知佩戴条件下基于手表与手机的稀疏惯性人体姿态估计"), ("项目负责人", "曹琳东"), ("所属院系", "未央书院")]
    table = doc.add_table(rows=3, cols=2)
    fill_table(table, [[a, b] for a, b in info], header=False)
    for row in table.rows:
        shade_cell(row.cells[0], "EEEAF6")
        for p in row.cells[0].paragraphs:
            for r in p.runs:
                set_run(r, size=10.5, bold=True)
    add_p(doc, "中文摘要（不少于三百字，建议不超过五百字；本部分未使用英文字母）：", size=10.5, first_line=False, space_after=6, color=PURPLE)
    add_p(doc, ABSTRACT, size=12, align="justify")
    add_p(doc, f"（汉字字数：{han_count(ABSTRACT)}）", size=9, first_line=False, align="right", space_after=12, color=RGBColor(0x88, 0x88, 0x88))

    # 二
    add_heading_cn(doc, "二、研究完成情况及后期计划")
    add_p(
        doc,
        "介绍项目开展情况、预期目标完成情况及项目后期研究计划（不少于二千字，建议不超过五千字；理工科须附图，本部分可使用英文）。",
        size=10.5,
        first_line=False,
        space_after=8,
        color=PURPLE,
    )
    for para in SEC2:
        add_p(doc, para, size=12, align="justify", space_after=8)

    add_p(doc, "图一给出中期所遵循的三级联。中期重训的是第一步；第二步与第三步冻结。", size=12, first_line=True, align="justify")
    add_picture_safe(doc, PIPE_FIG, 15.4)
    add_caption(doc, "图1  未知佩戴稀疏惯性姿态估计的三级联（中期聚焦第一步）")

    add_p(doc, "表一对照结构化先验下「无距离 / 有仿距离」的窗级联合正确率。", size=12, first_line=True, align="justify")
    rows = [
        ["划分", "无距离", "有仿距离", "联合差"],
        ["合成验证集", "0.915", "0.942", "+0.027"],
        ["左腕左袋", "0.835", "0.934", "+0.099"],
        ["左腕右袋", "0.684", "0.889", "+0.205"],
        ["右腕左袋", "0.821", "0.894", "+0.073"],
        ["右腕右袋", "0.695", "0.926", "+0.231"],
    ]
    t = doc.add_table(rows=len(rows), cols=4)
    fill_table(t, rows)
    add_caption(doc, "表1  第一步位置分类窗级联合正确率（仿距离，公开稀疏惯性基准四组合各167条）")

    add_picture_safe(doc, BAR_FIG, 15.0)
    add_caption(doc, "图2  未知安装下接入仿距离之后的窗级联合正确率")

    add_picture_safe(doc, MOT_FIG, 14.2)
    add_caption(doc, "图3  合成测试中部分动作的四组合平均联合正确率（俯卧撑、拳击、全力拍手较差）")

    add_p(doc, "图四为自采走路的模块测距。上排右袋（对侧）幅度更大，下排左袋（同侧）更短并随步态振荡。", size=12, first_line=True, align="justify")
    add_picture_safe(doc, UWB_FIG, 15.4)
    add_caption(doc, "图4  真机走路：手表固定左腕，手机左右袋的模块测距曲线")

    live_rows = [
        ["真机（模块测距）", "手表头", "手机头", "联合"],
        ["混合（仅左腕，977窗）", "0.436", "0.241", "0.133"],
        ["左腕左袋 / 左腕右袋", "0.36 / 0.51", "0.34 / 0.14", "0.18 / 0.08"],
    ]
    t2 = doc.add_table(rows=len(live_rows), cols=4)
    fill_table(t2, live_rows)
    add_caption(doc, "表2  真机第一步结果（零样本，权重为合成域第三十八轮）")

    body2 = "".join(SEC2)
    extra2 = "图一给出中期所遵循的三级联。中期重训的是第一步；第二步与第三步冻结。"
    extra2 += "表一对照结构化先验下「无距离 / 有仿距离」的窗级联合正确率。"
    extra2 += "图四为自采走路的模块测距。上排右袋（对侧）幅度更大，下排左袋（同侧）更短并随步态振荡。"
    add_p(doc, f"（第二部分汉字字数：{han_count(body2 + extra2)}）", size=9, first_line=False, align="right", space_after=12, color=RGBColor(0x88, 0x88, 0x88))

    # 三
    add_heading_cn(doc, "三、主要研究成果")
    add_p(
        doc,
        "介绍本阶段项目达成的指标性目标（不少于五百字，建议不超过一千字；理工科须附图，本部分未使用英文字母）。",
        size=10.5,
        first_line=False,
        space_after=8,
        color=PURPLE,
    )
    for para in SEC3:
        add_p(doc, para, size=12, align="justify")
    add_picture_safe(doc, BAR_FIG, 14.8)
    add_caption(doc, "图5  本阶段第一步在合成域的指标对照（无距离与有仿距离）")
    add_picture_safe(doc, MOT_FIG, 13.8)
    add_caption(doc, "图6  合成测试动作难度排序，用于指导后期真机补采")
    add_p(doc, f"（第三部分汉字字数：{han_count(''.join(SEC3))}）", size=9, first_line=False, align="right", space_after=12, color=RGBColor(0x88, 0x88, 0x88))

    # 四 经费
    add_heading_cn(doc, "四、课题经费中期决算")
    add_p(doc, "单位：万元。预算额度请对照立项申请书补录后打印；下表已支出列按中期前实际发生额填写。", size=10.5, first_line=False, space_after=8)
    budget = [
        ["序号", "决算科目名称", "预算额度（万元）", "已支出额度（万元）"],
        ["（1）", "购置设备费", "", "0.00"],
        ["（2）", "试制设备费", "", "0.00"],
        ["（3）", "设备改造与租赁费", "", "0.00"],
        ["（4）", "测试化验加工费", "", "0.00"],
        ["（5）", "燃料动力费", "", "0.00"],
        ["（6）", "会议费", "", "0.00"],
        ["（7）", "国际合作与交流费", "", "0.00"],
        ["（8）", "信息传播费", "", "0.00"],
        ["（9）", "知识产权事务费", "", "0.00"],
        ["", "合计", "", "0.00"],
    ]
    tb = doc.add_table(rows=len(budget), cols=4)
    fill_table(tb, budget)
    add_p(doc, "说明：预算列留空，避免在未核对立项书的情况下填报不实金额。已支出确认为零。", size=10.5, first_line=False, space_after=12)

    # 五
    add_heading_cn(doc, "五、课题经费中期决算说明书")
    add_p(doc, "填报说明：", size=12, bold=True, first_line=False)
    add_p(doc, "a）项目（课题）负责人需要对经费使用情况作一般说明；", size=12, first_line=False)
    add_p(
        doc,
        "截至本次中期报告提交之日，本课题尚未发生实际经费支出。中期以前的计算资源使用所在实验室已有图形处理器与存储，真机录制使用申请人已有的手表与手机，未另行购置设备，未发生测试化验、会议、国际交流、知识产权代理等费用。因此决算表各科目已支出额度均为零。第二批经费是否转拨，以院系和校团委中期审查安排为准。后续若开展补采、存储扩容或论文版面，将严格按《大学生学术研究推进计划经费管理细则》对应科目报销，并在结题决算中列明。",
        size=12,
        align="justify",
    )
    add_p(doc, "b）当经费支出与经费预算内容相差较大时，需要着重说明。", size=12, first_line=False)
    add_p(
        doc,
        "因已支出为零，不存在超预算科目，也无需作预算调剂说明。请在打印前将立项申请书中的预算额度抄入第四部分预算列，使纸质件与立项材料一致。若第一批经费已经入账但尚未报销，仍按「已支出为零、预算待抄录」处理，不把未报销额度填进已支出列。",
        size=12,
        align="justify",
    )

    # 六
    add_heading_cn(doc, "六、签字盖章")
    add_p(doc, "申请人承诺：", size=12, bold=True, first_line=False)
    add_p(doc, "我保证中期报告内容的真实性。若填报内容失实或违反规定，本人将承担全部责任。", size=12, first_line=True)
    add_p(doc, "签字：____________________          日期：________年____月____日", size=12, first_line=False, space_after=18)
    add_p(doc, "导师审核意见：", size=12, bold=True, first_line=False)
    add_p(
        doc,
        "材料经审核真实有效，不存在填报内容失实或违反规定等情况，同意提交本中期检查报告。",
        size=12,
        first_line=True,
    )
    add_p(doc, "签字：____________________          日期：________年____月____日", size=12, first_line=False, space_after=12)

    add_p(
        doc,
        "（指导教师、预算额度请打印前手填。摘要与第三部分按模板要求未使用英文字母。）",
        size=9,
        first_line=False,
        align="center",
        color=RGBColor(0x88, 0x88, 0x88),
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    a2 = han_count("".join(SEC2) + extra2)
    print(f"saved {OUT}")
    print(f"abstract_han={han_count(ABSTRACT)} sec2_han={a2} sec3_han={han_count(''.join(SEC3))}")
    # 英文字母检查
    for name, s in [("abstract", ABSTRACT), ("sec3", "".join(SEC3))]:
        lat = re.findall(r"[A-Za-z]", s)
        print(name, "latin", lat[:20], "n", len(lat))


if __name__ == "__main__":
    build()
