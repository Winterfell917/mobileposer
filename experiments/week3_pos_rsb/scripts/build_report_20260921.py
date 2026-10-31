#!/usr/bin/env python3
"""Build 2026-09-21 afternoon slides: live slot-cls + split R_BS prior."""
from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml import parse_xml
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

OUT = Path(__file__).resolve().parents[1] / "outputs" / "汇报_20260921_真机位置分类.pptx"
FONT = "Droid Sans Fallback"
NAVY = RGBColor(0x1B, 0x3A, 0x5F)
TEAL = RGBColor(0x0F, 0x6B, 0x6B)
RED = RGBColor(0xB0, 0x3A, 0x2E)
OK = RGBColor(0x1F, 0x6B, 0x3A)
GRAY = RGBColor(0x44, 0x44, 0x44)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
BG = RGBColor(0xF7, 0xF5, 0xF0)
BAND = RGBColor(0x1B, 0x3A, 0x5F)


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


def run(p, text, size=18, bold=False, color=GRAY, align=None):
    r = p.add_run()
    r.text = text
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    _ea(r)
    if align is not None:
        p.alignment = align
    return r


def box(slide, l, t, w, h, fill=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, l, t, w, h)
    sh.line.fill.background()
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    return sh


def tf(slide, l, t, w, h):
    return slide.shapes.add_textbox(l, t, w, h).text_frame


def header(prs, title, subtitle=None):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box(slide, 0, 0, prs.slide_width, Emu(int(0.08 * 914400)), BAND)
    box(slide, 0, Inches(0.08), prs.slide_width, Inches(0.92), RGBColor(0xE8, 0xEE, 0xF4))
    f = tf(slide, Inches(0.45), Inches(0.18), Inches(12.4), Inches(0.5))
    f.word_wrap = True
    run(f.paragraphs[0], title, 26, True, NAVY)
    if subtitle:
        f2 = tf(slide, Inches(0.45), Inches(0.62), Inches(12.4), Inches(0.32))
        f2.word_wrap = True
        run(f2.paragraphs[0], subtitle, 13, False, TEAL)
    return slide


def bullets(slide, items, l, t, w, h, size=16):
    f = tf(slide, l, t, w, h)
    f.word_wrap = True
    for i, item in enumerate(items):
        p = f.paragraphs[0] if i == 0 else f.add_paragraph()
        p.space_after = Pt(8)
        txt, *rest = item if isinstance(item, tuple) else (item,)
        bold = rest[0] if rest else False
        col = rest[1] if len(rest) > 1 else GRAY
        run(p, "•  " + txt, size, bold, col)
    return f


def table(slide, rows, l, t, w, h, col_w=None, head=True, fsize=11):
    n_r, n_c = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_r, n_c, l, t, w, h)
    tbl = shp.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = cw
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j else PP_ALIGN.LEFT
            is_head = head and i == 0
            col = WHITE if is_head else GRAY
            if (not is_head) and str(val) in ("错", "两路都错", "手机错", "手表错"):
                col = RED
            if (not is_head) and str(val) in ("对",) or str(val).endswith("对") and "错" not in str(val):
                if str(val) in ("对",) or (isinstance(val, str) and "对 " in val):
                    col = OK
            run(p, str(val), fsize, is_head, col)
            cell.text_frame.word_wrap = True
            fill = BAND if is_head else (RGBColor(0xF3, 0xF6, 0xFA) if i % 2 else WHITE)
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
    return shp


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # 1 cover
    s = prs.slides.add_slide(prs.slide_layouts[6])
    box(s, 0, 0, prs.slide_width, prs.slide_height, RGBColor(0x12, 0x2A, 0x48))
    box(s, 0, Inches(5.9), prs.slide_width, Inches(1.6), RGBColor(0x0F, 0x6B, 0x6B))
    f = tf(s, Inches(0.7), Inches(2.0), Inches(12), Inches(1.2))
    run(f.paragraphs[0], "未知安装位置分类：真机验证与安装先验", 32, True, WHITE)
    f2 = tf(s, Inches(0.7), Inches(3.3), Inches(12), Inches(1.4))
    f2.word_wrap = True
    run(
        f2.paragraphs[0],
        "Haar 全 SO(3) 在 10 段真机上接近随机 → 表/机分开的 R_BS 先验（split）\n"
        "手表真机 10/10；手机仍约一半，且错例全部锁在左口袋",
        18,
        False,
        RGBColor(0xD0, 0xE4, 0xE4),
    )
    f3 = tf(s, Inches(0.7), Inches(6.15), Inches(12), Inches(1.0))
    run(f3.paragraphs[0], "2026-09-21  本周进展  只谈第一步槽位，不把姿态 2×3 混进本页", 14, False, WHITE)
    notes(s, "开场 30 秒：本周不是改网络结构，是验证未知安装第一步在真机上能不能当硬分类，以及收紧 R_BS 先验之后发生了什么。")

    # 2 question
    s = header(prs, "本周只回答一件事", "位置网结构没改；改的是训练时怎么抽 R_BS，以及真机怎么评")
    bullets(
        s,
        [
            ("设定不变：输入未校准 a_M + R_MS；R_MS = R_MB R_BS，加速度不拧；窗长 90 / 30 Hz。",),
            ("问题：未知安装时，能否先猜表左右腕、机左右袋，再进 R_SB / 姿态。", True),
            ("对照网 Haar：表、机各自独立、Haar 均匀全 SO(3)。这是上周对外口径。",),
            ("真机 10 段，真值全部 lw_rp（左腕 + 右口袋）。先评 Haar，再评 split。",),
            ("不要把 IMUPoser 注入 R_BS 的数字当成真机；二者分开讲。", True, RED),
        ],
        Inches(0.55),
        Inches(1.25),
        Inches(12.2),
        Inches(5.6),
        18,
    )
    notes(s, "强调：学长若问是不是换了 LSTM——没有。n_hidden=128、双头、24 维输入都没动。")

    # 3 record
    s = header(prs, "真机怎么录", "每段约 20 s；同步记下真槽、原始 IMU、R_MI、R_SB")
    table(
        s,
        [
            ["动作", "意图（对着 Haar 仿真的好/坏）"],
            ["Walking / Jogging / Kicking", "全身/下肢动态；仿真里 Joint 较高"],
            ["Standing", "真机常从静止开始；口袋几乎没激励"],
            ["ArmCrossing / Clapping / JumpingJacks", "上肢对称；仿真里 Phone 接近随机"],
            ["Waving / Boxing / Hopping", "中游上肢 / 出拳 / 蹲起"],
        ],
        Inches(0.45),
        Inches(1.2),
        Inches(12.4),
        Inches(3.6),
        col_w=[Inches(4.2), Inches(8.2)],
        fsize=14,
    )
    f = tf(s, Inches(0.55), Inches(5.05), Inches(12.2), Inches(2.0))
    f.word_wrap = True
    run(f.paragraphs[0], "采集时不做朝向校准。同一条里不掏手机改朝向。", 16, True, NAVY)
    p = f.add_paragraph()
    run(p, "窗级表按滑窗统计；稳定后对错用累计多数票（比单窗更乐观）。两条规则都报，避免只报投票。", 15, False, GRAY)
    notes(s, "pushups 出现在窗级表里，动作清单可提一句另录了俯卧撑。稳定规则：平票保持上一时刻；稳定时刻=累计票最后一次改变。")

    # 4 haar window
    s = header(prs, "Haar 真机：多数窗口已经不对", "窗级正确率。整段投票是事后聚合，不是级联里用的逐窗槽。")
    table(
        s,
        [
            ["序列", "手表窗", "手机窗", "两路同时对", "整段投票"],
            ["walk", "73.7%", "70.1%", "58.6%", "对"],
            ["armcrossing", "60.9%", "84.8%", "48.3%", "对"],
            ["boxing", "76.1%", "42.0%", "37.9%", "手机错"],
            ["pushups", "73.3%", "45.8%", "25.5%", "手机错"],
            ["kicking", "44.9%", "60.7%", "23.9%", "手表错"],
            ["waving", "42.2%", "62.3%", "25.2%", "手表错"],
            ["standing", "46.4%", "57.1%", "46.4%", "手表错"],
            ["clapping", "21.4%", "53.1%", "4.2%", "手表错"],
            ["jogging", "33.1%", "34.1%", "2.2%", "两路都错"],
            ["jumpingjacks", "20.3%", "33.3%", "20.3%", "两路都错"],
        ],
        Inches(0.4),
        Inches(1.15),
        Inches(8.5),
        Inches(5.9),
        col_w=[Inches(2.0), Inches(1.5), Inches(1.5), Inches(1.8), Inches(1.7)],
        fsize=12,
    )
    bullets(
        s,
        [
            ("平均：表 49.2% / 机 54.3% / 联合 29.3%，接近二分类 0.5、四类 0.25。", True),
            ("仿真里较好的 jogging、kicking，真机窗级也差。",),
            ("walk 相对最好，但仍有四成窗联合错。",),
        ],
        Inches(9.05),
        Inches(1.3),
        Inches(3.9),
        Inches(5.5),
        14,
    )
    notes(s, "Haar 在真机上不是「差几个难动作」，而是整体没有稳定的左右信息。")

    # 5 haar vote
    s = header(
        prs,
        "Haar 累计多数票：乐观规则下仍 2/10 联合对",
        "到 t：用第一窗到当前的全部窗投票；平票保持；稳定=最后一次改票；对错=最终槽是否等于真值",
    )
    table(
        s,
        [
            ["序列", "手表稳定", "手表", "手机稳定", "手机"],
            ["armcrossing", "3.01s", "对", "6.63s", "对"],
            ["boxing", "3.01s", "对", "3.01s", "错"],
            ["clapping", "3.02s", "错", "7.52s", "对"],
            ["hopping", "9.34s", "对", "9.28s", "错"],
            ["jogging", "13.10s", "错", "3.02s", "错"],
            ["jumpingjacks", "3.00s", "错", "3.00s", "错"],
            ["kicking", "14.79s", "错", "10.89s", "对"],
            ["standing", "3.02s", "错", "17.60s", "对"],
            ["walk", "5.31s", "对", "10.63s", "对"],
            ["waving", "7.16s", "错", "6.15s", "对"],
        ],
        Inches(0.4),
        Inches(1.2),
        Inches(8.6),
        Inches(5.7),
        fsize=12,
    )
    bullets(
        s,
        [
            ("手表 4/10，均 6.48 s", True),
            ("手机 6/10，均 7.77 s", True),
            ("两路都对 2/10：armcrossing、walk", True, RED),
            ("jumpingjacks 两边 ~3 s 定错：第一窗就错，后面没翻回来。",),
            ("结论：当前 Haar 权 + 真机管线，不能当级联第一步。", True),
        ],
        Inches(9.15),
        Inches(1.35),
        Inches(3.8),
        Inches(5.5),
        14,
    )
    notes(s, "多数票比单窗乐观。仍 2/10，说明不是差一点。n=10 一人一种佩戴：够否定「能用」，不够写死「结构永远不行」。")

    # 6 diagnosis
    s = header(prs, "诊断：表和机不该抽同一种全 SO(3)", "Haar 把大量物理上不可能的安装当成等可能")
    table(
        s,
        [
            ["", "手表", "口袋手机"],
            ["绕肢体周向", "几乎自由（表带转一圈）", "几乎没有（口袋缝在固定位置）"],
            ["另外两轴", "只能小翘", "必须几乎平贴大腿"],
            ["大的不确定性", "连续一圈", "正倒 × 屏幕里外，共 4 态"],
            ["Haar 的问题", "大量「表立在手腕上」", "大量「手机立在口袋里 / 绕腿转」"],
        ],
        Inches(0.45),
        Inches(1.25),
        Inches(12.4),
        Inches(3.7),
        col_w=[Inches(2.3), Inches(5.05), Inches(5.05)],
        fsize=14,
    )
    f = tf(s, Inches(0.55), Inches(5.2), Inches(12.2), Inches(1.8))
    f.word_wrap = True
    run(f.paragraphs[0], "split 先验：表、机分开抽 R_BS。网络仍是同一套 BiLSTM 双头。", 18, True, NAVY)
    p = f.add_paragraph()
    run(p, "必须从零重训，不能拿 Haar 权续训。权重与 stats 放 outputs/.../split/，不覆盖 Haar。", 16, False, GRAY)
    notes(s, "约定：代码注入的是 R_BS，R_SB = R_BS^T。讲的时候可以说安装角，不必展开互逆。")

    # 7 split prior
    s = header(prs, "split：表绕腕转，机四翻面 + 小噪声", "骨坐标：SMPL T-pose 下 R_MB≈I；窗内恒定；a_M 仍不拧")
    table(
        s,
        [
            ["设备", "抽法", "默认超参"],
            [
                "手表 wrist_spin",
                "一根欧拉轴满转（前臂/表带），另两轴小倾角",
                "轴=X（手臂沿 +X）；U[-180,180]°；倾角 ±15°",
            ],
            [
                "手机 pocket_flip",
                "4 个 180°：{I, Rxπ, Ryπ, Rzπ} = 正倒 × 里外，再乘小欧拉",
                "三轴 U[-15,15]°；不是 Haar，也不是绕大腿满转",
            ],
        ],
        Inches(0.4),
        Inches(1.2),
        Inches(12.5),
        Inches(3.2),
        col_w=[Inches(2.6), Inches(5.5), Inches(4.4)],
        fsize=13,
    )
    bullets(
        s,
        [
            ("I：头朝上；Rzπ：头朝下；Ryπ：翻面；Rxπ：头朝下且翻面。",),
            ("评测脚本：AMASS Val + IMUPoser 四组合，仍在数据上注入同一套 split R_BS（不是你的 10 段真机）。",),
            ("真机推理：只换 split 的 best_joint_acc.pt 和 norm_stats.pt；拼 24 维的方式不变。", True),
        ],
        Inches(0.55),
        Inches(4.6),
        Inches(12.2),
        Inches(2.4),
        16,
    )
    notes(s, "若老师问轴怎么选：T-pose 手臂沿 +X 所以表用 X。口袋平面 XY、法向 Z，四个 180° 正好是 Klein 四元群。")

    # 8 official test
    s = header(
        prs,
        "split 第一步：合成 / IMUPoser（注入 R_BS）",
        "与真机 10 段分开。Haar Joint 是同一套 eval.py 对照，不要和真机表混平均。",
    )
    table(
        s,
        [
            ["划分", "Watch", "Phone", "Joint", "Haar Joint"],
            ["AMASS Val", "0.980", "0.930", "0.915", "0.742"],
            ["IMUPoser LW+LP", "0.953", "0.874", "0.835", "0.292"],
            ["IMUPoser LW+RP", "0.953", "0.710", "0.684", "0.290"],
            ["IMUPoser RW+LP", "0.949", "0.863", "0.821", "0.369"],
            ["IMUPoser RW+RP", "0.953", "0.724", "0.695", "0.363"],
        ],
        Inches(0.7),
        Inches(1.25),
        Inches(11.9),
        Inches(3.6),
        fsize=16,
    )
    f = tf(s, Inches(0.7), Inches(5.1), Inches(12), Inches(1.9))
    f.word_wrap = True
    run(f.paragraphs[0], "手表四组合都约 0.95；手机仍是瓶颈，右袋（RP）把 Joint 压到 0.68–0.70。", 17, True, NAVY)
    p = f.add_paragraph()
    run(p, "先验变窄后任务变容易，合成 Joint 从 0.74→0.92 符合预期，不能单独证明真机可用。", 16, False, GRAY)
    notes(s, "IMUPoser 列仍是「把记录流当 R_MB 再注入 split R_BS」。真机那 10 段没有再注入假外参。")

    # 9 live compare
    s = header(prs, "真机 Haar vs split（同一 10 段，lw_rp）", "窗级=滑窗平均；稳定后=累计多数票最终槽")
    table(
        s,
        [
            ["", "Haar 窗口", "split 窗口", "Haar 稳定后", "split 稳定后"],
            ["手表", "49.2%", "83.2%", "4/10", "10/10"],
            ["手机", "54.3%", "53.1%", "6/10", "5/10"],
            ["两路", "29.3%", "42.6%", "2/10", "5/10"],
        ],
        Inches(0.7),
        Inches(1.3),
        Inches(11.9),
        Inches(3.2),
        fsize=18,
    )
    bullets(
        s,
        [
            ("手表：窗级 49%→83%，稳定后 4/10→10/10，平均 5.37 s 锁定且全对。绕腕先验有效。", True, OK),
            ("手机：窗级几乎不动（54%→53%），稳定后 6/10→5/10，没有变好。", True, RED),
            ("联合 2/10→5/10，现在完全被手机拖住。",),
        ],
        Inches(0.7),
        Inches(4.7),
        Inches(12),
        Inches(2.3),
        17,
    )
    notes(s, "一句话：表的问题主要是先验太宽；机的问题不是「再 Haar 一点」，四翻面之后仍有系统性左右袋偏置。")

    # 10 per seq split
    s = header(
        prs,
        "split 真机逐段：表全对；手机五次错全是左口袋",
        "稳定时刻 + 最终槽。真值均为左腕 + 右口袋。",
    )
    table(
        s,
        [
            ["序列", "手表", "手机"],
            ["armcrossing", "3.01s 对 左腕", "12.07s 对 右口袋"],
            ["boxing", "11.19s 对 左腕", "10.31s 错 左口袋"],
            ["clapping", "3.02s 对 左腕", "8.06s 对 右口袋"],
            ["hopping", "3.02s 对 左腕", "3.02s 错 左口袋"],
            ["jogging", "13.24s 对 左腕", "3.02s 错 左口袋"],
            ["jumpingjacks", "3.00s 对 左腕", "5.15s 错 左口袋"],
            ["kicking", "3.02s 对 左腕", "3.02s 错 左口袋（窗仅 2.2%）"],
            ["standing", "8.12s 对 左腕", "3.02s 对 右口袋"],
            ["walk", "3.02s 对 左腕", "4.17s 对 右口袋"],
            ["waving", "3.01s 对 左腕", "3.01s 对 右口袋"],
        ],
        Inches(0.35),
        Inches(1.15),
        Inches(8.5),
        Inches(5.9),
        col_w=[Inches(2.1), Inches(2.9), Inches(3.5)],
        fsize=12,
    )
    bullets(
        s,
        [
            ("错的五段：boxing / hopping / jogging / jumpingjacks / kicking，全锁左口袋。", True, RED),
            ("下肢动态更差，walk 才对。不是「一动就能分左右袋」。",),
            ("更像口袋翻转模型在真机上仍有左右偏置，而不是随机噪声。",),
        ],
        Inches(9.0),
        Inches(1.4),
        Inches(4.0),
        Inches(5.5),
        14,
    )
    notes(s, "kicking 手机窗正确率只有 2.2%，第一窗就定错。老师若问翻面先验：四种 180° 没有把「左袋 vs 右袋」的运动差学出来，或真机 R_MS 与骨 X/Z 轴和假设不一致。")

    # 11 next
    s = header(prs, "结论和下周", "不要用 Haar 真机 2/10 否定分类结构；也不要宣称 split 已经能上真机级联")
    bullets(
        s,
        [
            ("Haar 全 SO(3) 在真机上接近随机；多数票救不了。", True),
            ("收紧表的安装：真机手表 10/10。结构能用，但必须符合「戴在手腕上」。", True, OK),
            ("口袋四翻面没有救手机：稳定后仍 ~5/10，错例系统性报左口袋。联合被手机卡住。", True, RED),
            ("当前仍不能把预测槽当级联硬开关。",),
            ("下周建议（三选一，请老师拍板）：① 再收紧/修正口袋 R_BS（轴、正倒先验、左右袋不对称）；② 已知槽，专心估 R_SB；③ 表用预测槽、机当已知或弱分类。",),
            ("第二步 dual 若跟级联，需要同一套 split 注入从零训，不能继续用 Haar dual 权。",),
        ],
        Inches(0.55),
        Inches(1.25),
        Inches(12.2),
        Inches(5.7),
        17,
    )
    notes(
        s,
        "收尾：本周贡献是真机协议 + Haar 不可用的证据 + split 把表救回来、把问题收缩到口袋偏置。求老师：下一步是改口袋模型还是退回已知槽。",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
