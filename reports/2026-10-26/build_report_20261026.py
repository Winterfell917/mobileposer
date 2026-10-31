#!/usr/bin/env python3
"""Build the 2026-10-26 weekly progress presentation."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt


HERE = Path(__file__).resolve().parent
REFERENCE = HERE / "report10_261019.pptx"
OUT = HERE / "report10_261026.pptx"
ASSET_DIR = HERE / "assets_20261026"

W, H = 13.333, 7.5
BG = "FFFFFF"
INK = "222222"
MUTED = "666666"
LIGHT = "F4F6F8"
LINE = "D9DEE5"
PURPLE = "5B5BD6"
PURPLE_LIGHT = "ECECFF"
GREEN = "2CA25F"
GREEN_LIGHT = "E9F7EF"
ORANGE = "F28E2B"
ORANGE_LIGHT = "FFF2E5"
RED = "D64545"
RED_LIGHT = "FDECEC"
BLUE = "2F75B5"


def rgb(value: str) -> RGBColor:
    return RGBColor.from_string(value)


def remove_all_slides(prs: Presentation) -> None:
    for slide_id in list(prs.slides._sldIdLst):
        prs.part.drop_rel(slide_id.rId)
        prs.slides._sldIdLst.remove(slide_id)


def set_cell_text(cell, text: str, size: float = 15, bold: bool = False,
                  color: str = INK, align=PP_ALIGN.CENTER) -> None:
    cell.text = ""
    p = cell.text_frame.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = str(text)
    r.font.name = "等线"
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = rgb(color)
    cell.margin_left = Inches(0.06)
    cell.margin_right = Inches(0.06)
    cell.margin_top = Inches(0.04)
    cell.margin_bottom = Inches(0.04)
    cell.vertical_anchor = MSO_ANCHOR.MIDDLE


def add_text(slide, x, y, w, h, text, size=20, bold=False, color=INK,
             font="等线", align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP,
             margin=0.06, line_spacing=1.05):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    r = p.add_run()
    r.text = text
    r.font.name = font
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = rgb(color)
    return box


def add_rich_text(slide, x, y, w, h, runs, size=18, align=PP_ALIGN.LEFT,
                  valign=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.clear()
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = valign
    p = tf.paragraphs[0]
    p.alignment = align
    for text, bold, color in runs:
        r = p.add_run()
        r.text = text
        r.font.name = "等线"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
    return box


def add_rect(slide, x, y, w, h, fill=LIGHT, line=LINE, radius=True):
    kind = MSO_AUTO_SHAPE_TYPE.ROUNDED_RECTANGLE if radius else MSO_AUTO_SHAPE_TYPE.RECTANGLE
    shape = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = rgb(fill)
    shape.line.color.rgb = rgb(line)
    shape.line.width = Pt(1)
    return shape


def add_card(slide, x, y, w, h, number, label, detail, color=PURPLE,
             fill=PURPLE_LIGHT):
    add_rect(slide, x, y, w, h, fill=fill, line=fill)
    if h < 1.9:
        add_text(slide, x + 0.20, y + 0.12, 0.92, 0.48, number,
                 size=24, bold=True, color=color, valign=MSO_ANCHOR.MIDDLE)
        add_text(slide, x + 1.05, y + 0.15, w - 1.25, 0.36, label,
                 size=15.5, bold=True, color=INK, valign=MSO_ANCHOR.MIDDLE)
        add_text(slide, x + 0.20, y + 0.70, w - 0.40, max(0.28, h - 0.82), detail,
                 size=11.5, color=MUTED, line_spacing=1.02)
        return
    add_text(slide, x + 0.22, y + 0.22, w - 0.44, 0.65, number,
             size=28, bold=True, color=color)
    add_text(slide, x + 0.22, y + 0.90, w - 0.44, 0.42, label,
             size=18, bold=True, color=INK)
    add_text(slide, x + 0.22, y + 1.40, w - 0.44, h - 1.58, detail,
             size=13.5, color=MUTED, line_spacing=1.08)


def add_title(slide, title: str, section: str | None = None):
    shown = f"{section}  {title}" if section else title
    add_text(slide, 0.55, 0.28, 12.1, 0.55, shown, size=27, bold=False,
             color=INK, font="黑体", valign=MSO_ANCHOR.MIDDLE)
    line = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE,
                                  Inches(0.55), Inches(0.93), Inches(0.78), Inches(0.055))
    line.fill.solid()
    line.fill.fore_color.rgb = rgb(PURPLE)
    line.line.fill.background()


def add_footer(slide, page: int):
    add_text(slide, 0.58, 7.16, 8.5, 0.18,
             "零初始化日常设备动捕｜位置分类与 UWB", size=9.5, color="8A8A8A",
             valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 12.15, 7.13, 0.55, 0.22, str(page), size=10,
             color="8A8A8A", align=PP_ALIGN.RIGHT)


def add_bullets(slide, x, y, w, h, items, size=17, color=INK,
                bullet_color=PURPLE, gap=0.52):
    for i, item in enumerate(items):
        yy = y + i * gap
        dot = slide.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL,
                                     Inches(x), Inches(yy + 0.15), Inches(0.10), Inches(0.10))
        dot.fill.solid()
        dot.fill.fore_color.rgb = rgb(bullet_color)
        dot.line.fill.background()
        add_text(slide, x + 0.20, yy, w - 0.20, gap, item, size=size, color=color,
                 valign=MSO_ANCHOR.MIDDLE)


def add_table(slide, x, y, w, h, data, col_widths=None, font_size=14,
              header_fill=INK, accent_col=None):
    rows, cols = len(data), len(data[0])
    table = slide.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    if col_widths:
        for i, width in enumerate(col_widths):
            table.columns[i].width = Inches(width)
    for r in range(rows):
        for c in range(cols):
            cell = table.cell(r, c)
            cell.fill.solid()
            if r == 0:
                cell.fill.fore_color.rgb = rgb(header_fill)
                set_cell_text(cell, data[r][c], font_size, True, "FFFFFF")
            else:
                fill = "FFFFFF" if r % 2 else "F7F8FA"
                cell.fill.fore_color.rgb = rgb(fill)
                bold = bool(accent_col is not None and c == accent_col)
                color = PURPLE if bold else INK
                set_cell_text(cell, data[r][c], font_size, bold, color)
            cell.border_left = None if hasattr(cell, "border_left") else None
    return table


def make_charts() -> dict[str, Path]:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    cjk = font_manager.FontProperties(family=["DejaVu Sans", "Droid Sans Fallback"])
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "font.size": 12,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Droid Sans Fallback"],
    })

    # Stability across random seeds and capture-group folds.
    path = ASSET_DIR / "stability.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.1), dpi=180)
    panels = [
        (axes[0], ["42", "43", "44"], [78.70, 77.95, 79.17],
         [88.05, 88.17, 84.81], "不同随机种子", [9.35, 10.22, 5.64]),
        (axes[1], ["组1", "组2", "组3"], [84.37, 90.80, 78.70],
         [91.03, 95.10, 88.05], "不同验证录制组", [6.66, 4.30, 9.35]),
    ]
    for ax, labels, imu, uwb, title, gains in panels:
        x = np.arange(3)
        bw = 0.34
        a = ax.bar(x - bw/2, imu, bw, color="#9AA4B2", label="仅 IMU")
        b = ax.bar(x + bw/2, uwb, bw, color="#5B5BD6", label="IMU+UWB")
        ax.set_ylim(70, 100)
        ax.set_xticks(x, labels, fontproperties=cjk)
        ax.set_ylabel("Joint 准确率（%）", fontproperties=cjk)
        ax.set_title(title, fontproperties=cjk, fontsize=15, pad=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.bar_label(a, fmt="%.1f", fontsize=9, padding=2)
        ax.bar_label(b, fmt="%.1f", fontsize=9, padding=2)
        for i, gain in enumerate(gains):
            ax.text(i, max(imu[i], uwb[i]) + 2.4, f"+{gain:.2f}", ha="center",
                    color="#2CA25F", fontsize=10, weight="bold")
    axes[0].legend(loc="lower left", prop=cjk, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(path, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Error mechanism on the original subject.
    path2 = ASSET_DIR / "same_subject_errors.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.0), dpi=180)
    x = np.arange(3)
    phone_net = [140, 258, 169]
    watch_net = [109, 16, 10]
    bw = .34
    axes[0].bar(x-bw/2, phone_net, bw, color="#2F75B5", label="手机头")
    axes[0].bar(x+bw/2, watch_net, bw, color="#F28E2B", label="手表头")
    axes[0].set_xticks(x, ["seed 42", "seed 43", "seed 44"])
    axes[0].set_ylabel("净增加正确窗口", fontproperties=cjk)
    axes[0].set_title("分设备头的净收益", fontproperties=cjk, fontsize=15)
    axes[0].legend(prop=cjk, frameon=False)
    axes[0].grid(axis="y", alpha=.22)
    axes[0].spines[["top", "right"]].set_visible(False)
    categories = ["仅手机错", "仅手表错", "双设备错"]
    rates = np.asarray([[62.1,72.5,15.3],[61.7,61.2,11.1],[57.3,31.4,3.4]])
    for i in range(3):
        axes[1].plot(categories, rates[i], marker="o", linewidth=2.2,
                     label=f"seed {42+i}")
    axes[1].set_ylim(0, 82)
    axes[1].set_ylabel("完全修复率（%）", fontproperties=cjk)
    axes[1].set_title("原错误被完全修正的比例", fontproperties=cjk, fontsize=15)
    axes[1].set_xticks(range(3), categories, fontproperties=cjk)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=.22)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path2, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Cross-person headline results.
    path3 = ASSET_DIR / "p02_overall.png"
    fig, ax = plt.subplots(figsize=(9.2, 4.3), dpi=180)
    labels = ["seed 42", "seed 43", "seed 44"]
    imu = [35.52, 25.82, 32.34]
    uwb = [48.23, 46.57, 42.38]
    x = np.arange(3)
    bw = .34
    a = ax.bar(x-bw/2, imu, bw, color="#9AA4B2", label="仅 IMU")
    b = ax.bar(x+bw/2, uwb, bw, color="#5B5BD6", label="IMU+UWB")
    ax.set_ylim(0, 60)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Joint 准确率（%）", fontproperties=cjk)
    ax.set_title("p02 独立受试者：同一 2,959 个窗口", fontproperties=cjk, fontsize=15)
    ax.bar_label(a, fmt="%.2f", fontsize=10, padding=2)
    ax.bar_label(b, fmt="%.2f", fontsize=10, padding=2)
    for i, gain in enumerate([12.71,20.75,10.04]):
        ax.text(i, uwb[i] + 5.2, f"+{gain:.2f}", ha="center", color="#2CA25F",
                fontsize=11, weight="bold")
    ax.legend(prop=cjk, frameon=False, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=.22)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path3, facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # p02 error state and combination diagnosis.
    path4 = ASSET_DIR / "p02_diagnosis.png"
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.2), dpi=180)
    cats = ["仅手机错", "仅手表错", "两个都错"]
    before = [1043,521,344]
    after = [1026,315,191]
    x = np.arange(3)
    bw = .34
    axes[0].bar(x-bw/2, before, bw, color="#9AA4B2", label="仅 IMU")
    axes[0].bar(x+bw/2, after, bw, color="#5B5BD6", label="IMU+UWB")
    axes[0].set_xticks(x, cats, fontproperties=cjk)
    axes[0].set_ylabel("错误窗口数", fontproperties=cjk)
    axes[0].set_title("p02 seed 42：错误类型", fontproperties=cjk, fontsize=15)
    axes[0].legend(prop=cjk, frameon=False)
    axes[0].grid(axis="y", alpha=.22)
    axes[0].spines[["top", "right"]].set_visible(False)
    combos = ["LW+LP","LW+RP","RW+LP","RW+RP"]
    values = np.asarray([[35.47,50.08,31.95,75.58],
                         [56.53,40.84,16.98,69.05],
                         [55.05,37.76,17.11,57.03]])
    x = np.arange(4)
    for i, seed in enumerate((42,43,44)):
        axes[1].plot(x, values[i], marker="o", linewidth=2.2, label=f"seed {seed}")
    axes[1].set_xticks(x, combos)
    axes[1].set_ylim(0, 85)
    axes[1].set_ylabel("UWB Joint（%）", fontproperties=cjk)
    axes[1].set_title("跨人结果的类别差异", fontproperties=cjk, fontsize=15)
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=.22)
    axes[1].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path4, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return {"stability": path, "errors": path2, "p02": path3, "diagnosis": path4}


def build() -> None:
    charts = make_charts()
    prs = Presentation(REFERENCE)
    remove_all_slides(prs)
    blank = prs.slide_layouts[6]

    # 1. Cover
    s = prs.slides.add_slide(blank)
    add_text(s, 1.35, 1.65, 10.6, 0.85, "零初始化日常设备动捕",
             size=40, font="黑体", align=PP_ALIGN.CENTER,
             valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 1.35, 2.70, 10.6, 0.55, "位置分类：UWB 稳定性与跨人员泛化",
             size=24, color=PURPLE, align=PP_ALIGN.CENTER,
             valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 1.35, 4.38, 10.6, 0.8, "汇报人：曹琳东\n2026.10.26",
             size=20, color=MUTED, align=PP_ALIGN.CENTER,
             valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.55, 6.92, 12.2, 0.25,
             "Apple Watch + iPhone｜左右腕 × 左右大腿口袋｜IMU + UWB",
             size=11, color="888888", align=PP_ALIGN.CENTER)

    # 2. Conclusions first
    s = prs.slides.add_slide(blank)
    add_title(s, "本周结论：UWB 的收益可重复，但跨人泛化仍是主要瓶颈", "一")
    add_card(s, 0.62, 1.30, 3.82, 2.25, "+8.40 pt", "同一数据，多 seed 稳定提升",
             "三个 seed 的 Joint 均提升；范围 +5.64～+10.22 点。", PURPLE, PURPLE_LIGHT)
    add_card(s, 4.75, 1.30, 3.82, 2.25, "+6.77 pt", "不同录制组，方向仍为正",
             "三折留一验证均提升；范围 +4.30～+9.35 点。", GREEN, GREEN_LIGHT)
    add_card(s, 8.88, 1.30, 3.82, 2.25, "42～48%", "跨人绝对准确率明显下降",
             "p02 上 UWB 仍提升 +10.04～+20.75 点，但 Joint 只有 42.38%～48.23%。",
             ORANGE, ORANGE_LIGHT)
    add_rect(s, 0.62, 4.00, 12.08, 2.25, fill=LIGHT, line=LINE)
    add_text(s, 0.92, 4.25, 2.2, 0.35, "当前判断", size=17, bold=True, color=PURPLE)
    add_text(s, 0.92, 4.72, 11.45, 0.65,
             "UWB 的几何信息确实有效；模型已经从“是否有收益”进入“为什么换人后仍失效”的阶段。",
             size=23, bold=True, color=INK, valign=MSO_ANCHOR.MIDDLE)
    add_text(s, 0.92, 5.47, 11.35, 0.42,
             "跨人测试的主要残余错误是手机左右袋，尤其左袋偏向被预测为右袋。",
             size=17, color=MUTED)
    add_footer(s, 2)

    # 3. Work completed
    s = prs.slides.add_slide(blank)
    add_title(s, "从上次汇报到现在：完成四层验证", "二")
    steps = [
        ("01", "错误机制", "混淆矩阵与逐窗迁移\n区分修复、维持和回退", PURPLE, PURPLE_LIGHT),
        ("02", "训练随机性", "新增 seed 43 / 44\nIMU 与 UWB 严格配对", BLUE, "EAF2FA"),
        ("03", "划分随机性", "三组录制留一交叉验证\n每折重算训练归一化", GREEN, GREEN_LIGHT),
        ("04", "跨人泛化", "新增 p02 独立测试\n四组合、两种朝向完整覆盖", ORANGE, ORANGE_LIGHT),
    ]
    for i, (num, title, detail, color, fill) in enumerate(steps):
        x = 0.62 + i * 3.05
        add_rect(s, x, 1.55, 2.72, 3.65, fill=fill, line=fill)
        add_text(s, x+0.22, 1.78, 0.58, 0.52, num, size=18, bold=True, color=color)
        add_text(s, x+0.22, 2.48, 2.25, 0.50, title, size=21, bold=True, color=INK)
        add_text(s, x+0.22, 3.22, 2.24, 1.05, detail, size=15, color=MUTED,
                 line_spacing=1.12)
        if i < 3:
            add_text(s, x+2.77, 3.03, 0.24, 0.35, "→", size=20, color="AAAAAA",
                     align=PP_ALIGN.CENTER)
    add_rect(s, 0.62, 5.65, 12.08, 0.82, fill="FAFAFA", line=LINE)
    add_text(s, 0.90, 5.86, 11.52, 0.38,
             "实验口径：同一窗口、相同网络与训练超参数；UWB 只增加第 25 维真实距离。",
             size=16, color=MUTED, valign=MSO_ANCHOR.MIDDLE)
    add_footer(s, 3)

    # 4. Stability
    s = prs.slides.add_slide(blank)
    add_title(s, "UWB 的总体收益不是单次训练或固定划分造成的", "三")
    s.shapes.add_picture(str(charts["stability"]), Inches(0.62), Inches(1.22),
                         width=Inches(12.08), height=Inches(3.93))
    add_rect(s, 0.62, 5.40, 12.08, 1.20, fill=GREEN_LIGHT, line=GREEN_LIGHT)
    add_rich_text(s, 0.90, 5.62, 11.52, 0.34,
                  [("结论：", True, GREEN),
                   ("三个 seed、三个验证录制组中，UWB 的 Joint 变化全部为正。", True, INK)],
                  size=17)
    add_text(s, 0.90, 6.05, 11.45, 0.32,
             "但增益范围较大，原来的 +9.35 点应视为一次观测，不应写成固定收益。",
             size=14.5, color=MUTED)
    add_footer(s, 4)

    # 5. Mechanism and regressions
    s = prs.slides.add_slide(blank)
    add_title(s, "逐窗分析：手机头收益稳定，完整镜像最难修复", "四")
    s.shapes.add_picture(str(charts["errors"]), Inches(0.62), Inches(1.18),
                         width=Inches(12.08), height=Inches(3.73))
    add_card(s, 0.62, 5.13, 3.72, 1.27, "210", "只在一个 seed 回退", "回退大多不稳定复现", PURPLE, PURPLE_LIGHT)
    add_card(s, 4.80, 5.13, 3.72, 1.27, "9", "在两个 seed 回退", "只占很小一部分", ORANGE, ORANGE_LIGHT)
    add_card(s, 8.98, 5.13, 3.72, 1.27, "1", "三个 seed 都回退", "位于同一 Jogging 片段", RED, RED_LIGHT)
    add_footer(s, 5)

    # 6. p02 dataset
    s = prs.slides.add_slide(blank)
    add_title(s, "建立新的 p02 独立受试者测试集", "五")
    add_card(s, 0.62, 1.28, 2.75, 1.55, "88", "有效录制片段", "12 类动作；p02 不参与训练或选权重", PURPLE, PURPLE_LIGHT)
    add_card(s, 3.60, 1.28, 2.75, 1.55, "2,959", "完整有效窗口", "90 帧窗口，步长 15；仅丢弃 3.93%", GREEN, GREEN_LIGHT)
    add_card(s, 6.58, 1.28, 2.75, 1.55, "4 类", "腕袋组合完整", "24 / 19 / 22 / 23 条，分布接近", BLUE, "EAF2FA")
    add_card(s, 9.56, 1.28, 3.14, 1.55, "44 / 44", "手机朝向均衡", "屏幕朝内 / 朝外各 44 条", ORANGE, ORANGE_LIGHT)
    data = [
        ["佩戴组合", "LW+LP", "LW+RP", "RW+LP", "RW+RP"],
        ["片段数", "24", "19", "22", "23"],
        ["有效窗口", "812", "617", "748", "782"],
    ]
    add_table(s, 0.88, 3.32, 7.35, 1.55, data,
              col_widths=[1.45,1.45,1.45,1.45,1.45], font_size=14)
    add_rect(s, 8.57, 3.32, 3.88, 2.36, fill=LIGHT, line=LINE)
    add_text(s, 8.85, 3.55, 3.28, 0.38, "测试集使用原则", size=17, bold=True, color=PURPLE)
    add_bullets(s, 8.86, 4.05, 3.20, 1.4, [
        "不重新训练或调整阈值",
        "沿用原训练归一化统计",
        "三个 seed 均测试同一批窗口",
    ], size=14.2, gap=0.46)
    add_text(s, 0.88, 5.42, 7.30, 0.62,
             "协议审计：88/88 条 schema v3、0 个结构错误；UWB 和双 IMU 覆盖完整。",
             size=15.5, color=MUTED)
    add_footer(s, 6)

    # 7. p02 headline
    s = prs.slides.add_slide(blank)
    add_title(s, "跨人测试：UWB 仍有帮助，但绝对准确率明显不足", "六")
    s.shapes.add_picture(str(charts["p02"]), Inches(0.58), Inches(1.38),
                         width=Inches(8.35), height=Inches(3.80))
    add_rect(s, 9.22, 1.42, 3.48, 3.85, fill=LIGHT, line=LINE)
    add_text(s, 9.52, 1.72, 2.86, 0.40, "三 seed 共同现象", size=18, bold=True, color=PURPLE)
    add_bullets(s, 9.50, 2.30, 2.88, 2.40, [
        "UWB 增益均为正",
        "平均提升 +14.50 点",
        "UWB Joint 仅 42.38%～48.23%",
        "同人验证为 84.81%～88.17%",
    ], size=15.2, gap=0.55)
    add_rect(s, 0.72, 5.70, 11.98, 0.80, fill=ORANGE_LIGHT, line=ORANGE_LIGHT)
    add_text(s, 1.00, 5.91, 11.42, 0.36,
             "判断：UWB 的信息能跨人发挥作用，但当前网络尚未学到可靠的跨人位置判别。",
             size=17.5, bold=True, color=INK, valign=MSO_ANCHOR.MIDDLE)
    add_footer(s, 7)

    # 8. p02 diagnosis
    s = prs.slides.add_slide(blank)
    add_title(s, "跨人瓶颈集中在手机左右袋，且存在明显类别差异", "七")
    s.shapes.add_picture(str(charts["diagnosis"]), Inches(0.58), Inches(1.18),
                         width=Inches(12.12), height=Inches(4.10))
    add_rect(s, 0.62, 5.50, 12.08, 1.02, fill=RED_LIGHT, line=RED_LIGHT)
    add_rich_text(s, 0.90, 5.72, 11.55, 0.34,
                  [("主要错误：", True, RED),
                   ("seed 42 的 UWB 错误中，67.0% 是“仅手机袋侧错误”；左袋经常被判为右袋。", True, INK)],
                  size=16.5)
    add_text(s, 0.90, 6.11, 11.45, 0.28,
             "RW+RP 在三个 seed 中最好；RW+LP 持续较弱。动作和手机朝向不能单独解释这一现象。",
             size=14.2, color=MUTED)
    add_footer(s, 8)

    # 9. Next steps
    s = prs.slides.add_slide(blank)
    add_title(s, "下一步：围绕跨人域差和手机袋侧偏置推进", "八")
    rows = [
        ("1", "先扩充独立受试者", "按相同协议采集 p03 / p04，四组合与两种朝向均衡；保留至少一人只作最终测试。", PURPLE),
        ("2", "定位手机袋侧域差", "比较不同人的 IMU 朝向、加速度与 UWB 距离分布，检查左袋为何系统性偏向右袋。", GREEN),
        ("3", "再做模型改进", "优先尝试 UWB 后融合、分头编码及跨人数据增强；避免直接增大网络掩盖数据问题。", ORANGE),
        ("4", "采用跨人评估协议", "报告每组合与宏平均；使用留一受试者验证，不在 p02 上反复选择权重。", BLUE),
    ]
    for i, (num, title, detail, color) in enumerate(rows):
        y = 1.30 + i * 1.32
        circle = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.OVAL, Inches(0.72), Inches(y), Inches(0.64), Inches(0.64))
        circle.fill.solid(); circle.fill.fore_color.rgb = rgb(color); circle.line.fill.background()
        add_text(s, 0.72, y+0.02, 0.64, 0.58, num, size=17, bold=True, color="FFFFFF",
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        add_text(s, 1.66, y-0.02, 2.55, 0.38, title, size=18.5, bold=True, color=INK)
        add_text(s, 4.10, y-0.06, 8.28, 0.78, detail, size=15, color=MUTED,
                 valign=MSO_ANCHOR.MIDDLE)
        if i < 3:
            line = s.shapes.add_shape(MSO_AUTO_SHAPE_TYPE.RECTANGLE, Inches(1.015), Inches(y+0.69), Inches(0.05), Inches(0.54))
            line.fill.solid(); line.fill.fore_color.rgb = rgb(LINE); line.line.fill.background()
    add_rect(s, 0.72, 6.55, 11.98, 0.46, fill=PURPLE_LIGHT, line=PURPLE_LIGHT)
    add_text(s, 0.95, 6.62, 11.50, 0.24,
             "阶段目标：把“同人有效”推进到“跨人稳定”，再接回后续安装外参与全身姿态估计。",
             size=14.5, bold=True, color=PURPLE, align=PP_ALIGN.CENTER,
             valign=MSO_ANCHOR.MIDDLE)
    add_footer(s, 9)

    prs.core_properties.title = "零初始化日常设备动捕：UWB 稳定性与跨人员泛化"
    prs.core_properties.subject = "2026-10-26 周进展汇报"
    prs.core_properties.author = "曹琳东"
    prs.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
