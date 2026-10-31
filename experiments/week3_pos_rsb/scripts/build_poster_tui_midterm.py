#!/usr/bin/env python3
"""大学推计划中期汇报海报（A2 竖版，约 40×60 cm）。

画幅与模板「写作课长文开题海报模板-九十年代」相同：
  14400213 × 21599525 EMU ≈ 40.0 × 60.0 cm。
配色取模板紫系（#660066 / #7030A0 / #58267E / #D1D1F0），
版式按信息类课题海报重排，不套用文学课「棱镜」栏目。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
EXP = Path(__file__).resolve().parents[1]
ASSET = EXP / "outputs" / "poster_assets"
OUT = EXP / "outputs" / "大学推计划_中期汇报海报.pptx"
UWB_FIG = EXP / "pos_cls+uwb" / "dataset" / "eval_labels" / "Walking" / "uwb_walking_four.png"

FONT = "Droid Sans Fallback"
# 模板紫系
PURPLE = RGBColor(0x58, 0x26, 0x7E)
PURPLE_DEEP = RGBColor(0x66, 0x00, 0x66)
PURPLE_MID = RGBColor(0x70, 0x30, 0xA0)
LAVENDER = RGBColor(0xD1, 0xD1, 0xF0)
MIST = RGBColor(0xF4, 0xF1, 0xFA)
BG = RGBColor(0xF7, 0xF5, 0xFB)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
INK = RGBColor(0x2C, 0x1E, 0x3A)
MUTED = RGBColor(0x5A, 0x4A, 0x6A)
OK = RGBColor(0x1F, 0x6B, 0x3A)
WARN = RGBColor(0xB0, 0x3A, 0x2E)
GOLD = RGBColor(0xC4, 0x5C, 0x26)

# 与模板 presentation.xml 完全一致
CX, CY = 14400213, 21599525


def _ea(run, name=FONT):
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    node = (
        f'<a:ea xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        f'typeface="{name}"/>'
    )
    if ea is None:
        rPr.append(parse_xml(node))
    else:
        ea.set("typeface", name)


def run(p, text, size=12, bold=False, color=INK, align=None):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    _ea(r)
    if align is not None:
        p.alignment = align
    return r


def box(slide, l, t, w, h, fill=None, line=None, radius=False):
    shape = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    sh = slide.shapes.add_shape(shape, l, t, w, h)
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(0.75)
    return sh


def tf(slide, l, t, w, h):
    f = slide.shapes.add_textbox(l, t, w, h).text_frame
    f.word_wrap = True
    f.auto_size = None
    return f


def section_head(slide, l, t, w, title):
    box(slide, l, t, Inches(0.10), Inches(0.28), PURPLE_MID)
    f = tf(slide, l + Inches(0.18), t - Inches(0.02), w - Inches(0.18), Inches(0.34))
    run(f.paragraphs[0], title, 15, True, PURPLE_DEEP)
    return t + Inches(0.34)


def bullets(frame, items, size=11, color=INK, gap=6):
    first = True
    for it in items:
        p = frame.paragraphs[0] if first else frame.add_paragraph()
        first = False
        p.space_after = Pt(gap)
        p.line_spacing = 1.12
        run(p, it, size, False, color)


def add_table(slide, l, t, w, h, rows, col_w, header=True):
    n_r, n_c = len(rows), len(rows[0])
    tbl_shape = slide.shapes.add_table(n_r, n_c, l, t, w, h)
    tbl = tbl_shape.table
    for i, cw in enumerate(col_w):
        tbl.columns[i].width = cw
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            bold = header and i == 0
            color = WHITE if bold else INK
            if i == 0 and header:
                cell.fill.solid()
                cell.fill.fore_color.rgb = PURPLE
            elif i % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = RGBColor(0xEE, 0xEA, 0xF6)
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE
            run(p, str(val), 9 if i else 9, bold, color)
    return tbl_shape


CJK_TTF = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
CJK_FP = font_manager.FontProperties(fname=CJK_TTF) if Path(CJK_TTF).exists() else None


def register_cjk():
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.family"] = "DejaVu Sans"
    if CJK_FP is not None:
        font_manager.fontManager.addfont(CJK_TTF)


def make_joint_bar(path: Path) -> None:
    register_cjk()
    labels = ["验证集", "左腕左袋", "左腕右袋", "右腕左袋", "右腕右袋"]
    no = [0.915, 0.835, 0.684, 0.821, 0.695]
    yes = [0.942, 0.934, 0.889, 0.894, 0.926]
    x = range(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.4, 2.85), dpi=180)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    b1 = ax.bar([i - w / 2 for i in x], no, w, label="无距离", color="#B8A9C9", edgecolor="none")
    b2 = ax.bar([i + w / 2 for i in x], yes, w, label="有仿距离", color="#7030A0", edgecolor="none")
    ax.set_ylim(0.55, 1.02)
    ax.set_ylabel("窗级联合正确率", fontsize=10, color="#2C1E3A", fontproperties=CJK_FP)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=9, fontproperties=CJK_FP)
    ax.tick_params(colors="#5A4A6A")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D1F0")
    ax.spines["bottom"].set_color("#D1D1F0")
    ax.yaxis.grid(True, color="#E8E4F2", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        prop=CJK_FP,
        borderaxespad=0,
    )
    for bars in (b1, b2):
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.008,
                f"{b.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#58267E",
            )
    ax.set_title("未知安装下位置分类：接入仿距离之后", fontsize=11, color="#660066", pad=8, fontproperties=CJK_FP)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def make_motion_bar(path: Path) -> None:
    register_cjk()
    names = ["俯卧撑", "拳击", "全力拍手", "坐姿", "慢跑", "开合跳", "走路"]
    j = [0.584, 0.662, 0.688, 0.777, 0.819, 0.885, 0.983]
    colors = ["#A05070" if v < 0.75 else "#7030A0" if v < 0.90 else "#58267E" for v in j]
    fig, ax = plt.subplots(figsize=(7.2, 2.55), dpi=180)
    fig.patch.set_facecolor("white")
    y = range(len(names))
    ax.barh(list(y), j, color=colors, height=0.68)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names, fontsize=9, fontproperties=CJK_FP)
    ax.set_xlim(0.45, 1.05)
    ax.invert_yaxis()
    ax.set_xlabel("四组合平均联合正确率", fontsize=10, color="#2C1E3A", fontproperties=CJK_FP)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#D1D1F0")
    ax.spines["bottom"].set_color("#D1D1F0")
    ax.xaxis.grid(True, color="#E8E4F2", linewidth=0.8)
    ax.set_axisbelow(True)
    for yi, v in zip(y, j):
        ax.text(v + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color="#58267E")
    ax.set_title("合成测试：上肢大动与贴地动作更差", fontsize=11, color="#660066", pad=8, fontproperties=CJK_FP)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close()


def build() -> None:
    ASSET.mkdir(parents=True, exist_ok=True)
    bar_path = ASSET / "joint_uwb_bar.png"
    mot_path = ASSET / "motion_joint_bar.png"
    make_joint_bar(bar_path)
    make_motion_bar(mot_path)

    prs = Presentation()
    prs.slide_width = Emu(CX)
    prs.slide_height = Emu(CY)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    W, H = prs.slide_width, prs.slide_height

    # 背景
    box(slide, 0, 0, W, H, BG)
    # 顶栏
    box(slide, 0, 0, W, Inches(1.92), PURPLE)
    box(slide, 0, Inches(1.92), W, Inches(0.08), PURPLE_MID)
    box(slide, 0, 0, Inches(0.16), H, PURPLE_DEEP)

    f = tf(slide, Inches(0.42), Inches(0.10), Inches(14.9), Inches(0.28))
    run(
        f.paragraphs[0],
        "大学生推免科研训练计划  ·  中期进展汇报  ·  稀疏可穿戴感知与人体运动捕捉",
        11,
        False,
        LAVENDER,
    )

    f = tf(slide, Inches(0.42), Inches(0.38), Inches(14.9), Inches(0.95))
    f.word_wrap = True
    run(
        f.paragraphs[0],
        "未知佩戴下的稀疏 IMU 人体姿态估计",
        28,
        True,
        WHITE,
    )
    p = f.add_paragraph()
    p.space_before = Pt(4)
    run(p, "位置分类  ·  安装外参  ·  手表–手机 UWB 几何约束", 16, False, LAVENDER)

    f = tf(slide, Inches(0.42), Inches(1.42), Inches(14.9), Inches(0.40))
    run(f.paragraphs[0], "学生：曹琳东", 12, True, WHITE)
    run(f.paragraphs[0], "    指导教师：________________    专业 / 学号：________________", 12, False, LAVENDER)

    # 三句结论条
    y = Inches(2.16)
    cards = [
        ("合成域已可用", "AMASS Val 窗级 Joint\n0.94", OK, "未知朝向下左右腕/袋可分"),
        ("仿 UWB 拉起口袋", "右袋 Joint\n+0.20 ~ +0.23", PURPLE_MID, "同侧/对侧距离提供几何差"),
        ("真机尚未迁移", "自采 UWB Joint\n0.13", WARN, "IMU 出域，距离未被当尺子"),
    ]
    cw = Inches(4.85)
    gap = Inches(0.18)
    x0 = Inches(0.38)
    for i, (kicker, num, accent, note) in enumerate(cards):
        left = x0 + i * (cw + gap)
        box(slide, left, y, cw, Inches(1.18), WHITE, LAVENDER, radius=True)
        box(slide, left, y, Inches(0.10), Inches(1.18), accent)
        f = tf(slide, left + Inches(0.22), y + Inches(0.08), Inches(2.1), Inches(0.28))
        run(f.paragraphs[0], kicker, 10, True, accent)
        f = tf(slide, left + Inches(0.22), y + Inches(0.32), Inches(2.55), Inches(0.72))
        lines = num.split("\n")
        run(f.paragraphs[0], lines[0], 11, False, MUTED)
        p = f.add_paragraph()
        run(p, lines[1], 22, True, PURPLE_DEEP)
        f = tf(slide, left + Inches(2.70), y + Inches(0.38), Inches(2.00), Inches(0.62))
        run(f.paragraphs[0], note, 11, False, MUTED)

    # 左右主栏
    col_y = Inches(3.50)
    left = Inches(0.38)
    lw = Inches(7.45)
    right = Inches(8.00)
    rw = Inches(7.38)
    col_h = Inches(8.55)

    box(slide, left, col_y, lw, col_h, WHITE, LAVENDER, radius=True)
    box(slide, right, col_y, rw, col_h, WHITE, LAVENDER, radius=True)

    # ----- 左：问题 + 方法 -----
    ty = section_head(slide, left + Inches(0.18), col_y + Inches(0.16), lw - Inches(0.3), "01  问题与目标")
    f = tf(slide, left + Inches(0.22), ty, lw - Inches(0.40), Inches(2.55))
    bullets(
        f,
        [
            "场景：仅用手表 + 手机 IMU 估计全身 SMPL 姿态。日常佩戴时，设备在左/右腕、左/右口袋，且相对骨骼有未知、近恒定的安装旋转 R_BS。",
            "协议：观测为 a_M 与 R_MS = R_MB R_BS。加速度不随安装角拧转；R_BS 对网络不可见、窗内恒定。",
            "级联：位置分类 → 外参 R_SB → 拧回骨骼系 → 姿态网。中期聚焦第 1 步：左右腕 × 左右袋。",
            "瓶颈：未知朝向下手表头已较稳，手机左右袋易混，Joint 被拖垮。真机走路时同侧/对侧 UWB 曲线分得很开，因此把每帧距离（米）接到分类器。",
        ],
        11,
        INK,
        7,
    )

    ty = section_head(slide, left + Inches(0.18), col_y + Inches(3.00), lw - Inches(0.3), "02  方法（中期已完成）")
    f = tf(slide, left + Inches(0.22), ty, lw - Inches(0.40), Inches(5.20))
    bullets(
        f,
        [
            "安装先验 split，而非全 SO(3)：表 wrist_spin（前臂局部 X 满转 + 另两轴 ±15°）；机 pocket_flip（Klein 四元 {I, Rxπ, Ryπ, Rzπ} + XYZ ±15°）。",
            "网络：双头 BiLSTM，输入由 24 维扩到 25 维：[表 a_M(3)+R_MS(9) | 机 a_M(3)+R_MS(9) | uwb_m]。UWB 是世界系欧氏距离，不乘 R_BS。",
            "合成距离：AMASS / IMUPoser 无真机测距，用与仿 IMU 相同的蒙皮顶点（腕 1961/5424，袋 876/4362）算四点组合距离。训练加 3 cm 高斯噪声。",
            "训练：CMU+ACCAD+BioMotionLab，336,412 / 79,636 窗，40 epoch，最优 epoch 38。权重与 Haar/split 的 24 维实验隔离。",
            "真机协议：R_MS = R_MI R_IS，不再注射假 R_BS（真实安装已在观测里）。第 25 维接模块测距；缺测窗丢弃。",
        ],
        11,
        INK,
        6,
    )

    # ----- 右：路线 + 合成结果 -----
    ty = section_head(slide, right + Inches(0.18), col_y + Inches(0.16), rw - Inches(0.3), "03  技术路线")
    # mini pipeline boxes
    py = ty + Inches(0.06)
    steps = [
        ("观测", "a_M, R_MS\n+ 距离 (m)"),
        ("第 1 步", "位置分类\n左右腕 / 袋"),
        ("第 2 步", "冻结 dual\n估 R_SB"),
        ("第 3 步", "MobilePoser\nSMPL 姿态"),
    ]
    sw = Inches(1.48)
    for i, (a, b) in enumerate(steps):
        sx = right + Inches(0.22) + i * Inches(1.78)
        box(slide, sx, py, sw, Inches(0.92), MIST, PURPLE_MID, radius=True)
        f = tf(slide, sx, py + Inches(0.06), sw, Inches(0.28))
        f.paragraphs[0].alignment = PP_ALIGN.CENTER
        run(f.paragraphs[0], a, 10, True, PURPLE_DEEP, PP_ALIGN.CENTER)
        f = tf(slide, sx, py + Inches(0.32), sw, Inches(0.56))
        f.paragraphs[0].alignment = PP_ALIGN.CENTER
        run(f.paragraphs[0], b.split("\n")[0], 9, False, MUTED, PP_ALIGN.CENTER)
        p = f.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        run(p, b.split("\n")[1], 9, False, MUTED, PP_ALIGN.CENTER)
        if i < 3:
            f = tf(slide, sx + sw - Inches(0.04), py + Inches(0.32), Inches(0.36), Inches(0.28))
            run(f.paragraphs[0], "→", 14, True, PURPLE_MID)
    f = tf(slide, right + Inches(0.22), py + Inches(1.00), rw - Inches(0.44), Inches(0.40))
    run(
        f.paragraphs[0],
        "中期只重训第 1 步；第 2 / 3 步冻结。对照基线：同一 split 先验、不接 UWB 的 24 维网。",
        10,
        False,
        MUTED,
    )

    ty = section_head(slide, right + Inches(0.18), col_y + Inches(2.55), rw - Inches(0.3), "04  合成集结果（仿 UWB）")
    slide.shapes.add_picture(
        str(bar_path),
        right + Inches(0.18),
        ty,
        rw - Inches(0.36),
        Inches(2.55),
    )
    rows = [
        ["划分", "无距离", "有仿距离", "联合差"],
        ["合成验证集", "0.915", "0.942", "+0.027"],
        ["左腕左袋", "0.835", "0.934", "+0.099"],
        ["左腕右袋", "0.684", "0.889", "+0.205"],
        ["右腕左袋", "0.821", "0.894", "+0.073"],
        ["右腕右袋", "0.695", "0.926", "+0.231"],
    ]
    add_table(
        slide,
        right + Inches(0.22),
        ty + Inches(2.58),
        rw - Inches(0.44),
        Inches(2.55),
        rows,
        [Inches(2.40), Inches(1.35), Inches(1.35), Inches(1.40)],
    )
    f = tf(slide, right + Inches(0.22), ty + Inches(5.18), rw - Inches(0.44), Inches(0.55))
    run(
        f.paragraphs[0],
        "窗级联合 = 同一 90 帧窗两头都对。仿距离主要抬手机头；最差组合仍是左腕右袋。官方测试用的是真值姿态仿距离，不能当成真机模块精度。",
        10,
        False,
        MUTED,
    )

    # ----- 底栏：真机 + 动作 + 下一步 -----
    by = Inches(12.20)
    bh = Inches(10.85)
    box(slide, left, by, W - Inches(0.76), bh, WHITE, LAVENDER, radius=True)

    ty = section_head(slide, left + Inches(0.18), by + Inches(0.14), Inches(14.5), "05  真机验证与动作难点")

    if UWB_FIG.exists():
        slide.shapes.add_picture(
            str(UWB_FIG),
            left + Inches(0.20),
            ty,
            Inches(7.55),
            Inches(4.55),
        )
    f = tf(slide, left + Inches(0.22), ty + Inches(4.58), Inches(7.55), Inches(0.55))
    run(
        f.paragraphs[0],
        "图：自采 Walking，表固定左腕。上排右袋（对侧）约 0.4–1.4 m；下排左袋（同侧）约 0.2–0.7 m 且随步态振荡。几何可分，但分类器未把它当尺子。",
        10,
        False,
        MUTED,
    )

    slide.shapes.add_picture(
        str(mot_path),
        left + Inches(7.90),
        ty,
        Inches(6.85),
        Inches(2.85),
    )

    # 真机数字小表
    live_rows = [
        ["真机（模块测距）", "手表", "手机", "联合"],
        ["混合（仅左腕，977 窗）", "0.44", "0.24", "0.13"],
        ["左腕左袋 / 左腕右袋", "0.36 / 0.51", "0.34 / 0.14", "0.18 / 0.08"],
    ]
    add_table(
        slide,
        left + Inches(7.90),
        ty + Inches(2.95),
        Inches(6.85),
        Inches(1.55),
        live_rows,
        [Inches(2.55), Inches(1.35), Inches(1.50), Inches(1.45)],
    )
    f = tf(slide, left + Inches(7.90), ty + Inches(4.55), Inches(6.85), Inches(0.85))
    bullets(
        f,
        [
            "单阈值（窗均距离大于 0.48 米判右袋）手机头已达 0.78；网络只有 0.24。",
            "真机惯性经训练标准化后手表加速度标准差 2.2–2.6（应约为 1），共享网络被带偏。",
            "打乱距离配对后联合正确率反而升到 0.21：当前模型学的是惯性–距离联合模板，不是独立几何规则。",
        ],
        10,
        MUTED,
        4,
    )

    ty2 = section_head(slide, left + Inches(0.18), by + Inches(5.55), Inches(14.5), "06  阶段性结论与下一步")
    # three conclusion cards
    conc = [
        (
            "已完成",
            [
                "未知安装位置分类管线与 split 先验；",
                "25 维 UWB 实验与 24 维权重隔离；",
                "AMASS 训练 + IMUPoser 仿距离测评；",
                "Apple Watch / iPhone 真机录制与评测协议。",
            ],
        ),
        (
            "中期判断",
            [
                "仿距离对左右袋有效，合成 Joint 0.68→0.89（右袋）；",
                "难动作：俯卧撑 / 拳击 / 全力拍手；",
                "真机距离曲线可分，但零样本无法迁移；",
                "主因是 IMU 域差，不是窗太少或评测写反。",
            ],
        ),
        (
            "下一步",
            [
                "用自采数据微调，而非从零堆 33 万窗；",
                "覆盖 4 组合 × 难动作 × 安装变体；",
                "训练 / 测试隔日、整段留出；",
                "拆开 IMU 与 UWB，验证距离能否独立分袋。",
            ],
        ),
    ]
    ccw = Inches(4.72)
    for i, (title, items) in enumerate(conc):
        cx = left + Inches(0.22) + i * (ccw + Inches(0.16))
        box(slide, cx, ty2, ccw, Inches(4.55), MIST, LAVENDER, radius=True)
        f = tf(slide, cx + Inches(0.16), ty2 + Inches(0.10), ccw - Inches(0.28), Inches(0.36))
        run(f.paragraphs[0], title, 13, True, PURPLE_DEEP)
        f = tf(slide, cx + Inches(0.16), ty2 + Inches(0.48), ccw - Inches(0.28), Inches(3.95))
        bullets(f, ["·  " + s for s in items], 12, INK, 8)

    # footer
    box(slide, 0, H - Inches(0.42), W, Inches(0.42), PURPLE)
    f = tf(slide, Inches(0.42), H - Inches(0.36), Inches(14.9), Inches(0.30))
    run(
        f.paragraphs[0],
        "口径：窗长 90、三十赫兹；联合正确率为窗内手表头与手机头同时正确。合成距离为蒙皮顶点距离；真机距离为模块测距。与全旋转先验的二十四维实验数字未混写。  2026.10",
        9,
        False,
        LAVENDER,
    )

    prs.save(OUT)
    print(f"saved {OUT}")


if __name__ == "__main__":
    build()
