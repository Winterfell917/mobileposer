# Week3 — Unknown-mount cascade (position → \(R_{SB}\) → pose)

> 相对 Week1 / Week2 的关系  
> **Week1**：忽略朝向干扰，只做位置分类（acc+gyro）  
> **Week2**：位置 **已知**，估 \(R_{SB}\)  
> **Week3**：输入只有 \(a_M, R_{MS}\)，\(R_{SB}\) **未知**；先位置，再外参，再姿态
>
> **对外口径（代码，2026-09-12 起）：** \(R_{BS}\) **窗内恒定、序列内可变**；默认 **Haar 均匀 SO(3)**（单位四元数），不是欧拉各轴 \([0,180]\)，也不是轴角 \(\theta\sim U[0,180^\circ]\)。None 列测地线均值应约 **127°**。复现旧表把 yaml `offset_mode` 设回 `euler`。  
> **级联填槽（2026-09-12）：** 第 2/3 步 **取消序列/段投票**。每个滑窗用自己的第 1 步槽 → 该窗 dual \(\hat{R}_{SB}\)；重叠帧后窗覆盖。第 3 步姿态为 **2×3**：真槽/预测槽 × 真 \(R_{SB}\) / dual hat / 不校准。旧「Pred-seq = 整段多数投票」表（Haar 外参 AMASS 29.31°、真机姿态 9.07 cm 等）**作废**。  
> **数字表分层：** 未标明采样的第 1–3 步主表 = **欧拉 ±45°（当时仍有序列投票）**；「零样本评测」= ±45° 权 + 欧拉 \([0,180]\)；「重训评测」= **欧拉 \([0,180]\) 重训**；「Haar 重训评测」= **Haar 均匀 SO(3) 从零重训**，其中第 2/3 步以 **2026-09-12 无投票 / 2×3** 为准。  
> **Q4 槽位消融**见「Q4：错槽外参」；JSON 在 `outputs/logs/ablation_q4/`（只评、不重训）。  
> JSON **不要混用**：`outputs/logs/metrics_*.json` = ±45°；`euler180/` = 零样本；`euler180_retrain/` = 欧拉重训；`haar/` = Haar 重训（其中 `metrics_step3.json` = 默认 12 条，`n60/` = 60 条子集）；`ablation_q4/` = 槽位消融。  
> 权重备份：**±45°** `outputs/checkpoints/euler45/`；**欧拉 [0,180]** `outputs/checkpoints/euler180/`（live `best_joint_acc.pt` 仍是这套，epoch 23）；**Haar** `outputs/checkpoints/haar/`。Week2 dual 同样三套：`week2_rot_ext/outputs/checkpoints/{euler45,euler180,haar}/`。旧整段协议：`outputs/checkpoints/seq_constant/`。  
> 不要与 08-14/08-15「整段序列一个 \(R_{BS}\)」旧表混用。

## 第 1 步：未知朝向推测设备位置

从 \(a_M, R_{MS}\) 推断设备位置。遵循附图协议：

\[
R_{MS} = R_{MB}\, R_{BS},\quad a_M \text{ 不变}
\]

- 表 / 机各自独立随机 \(R_{BS}\)（默认 **Haar 均匀四元数**；`offset_mode: euler` 时才是各轴 \([0,180]\)）
- **一个窗（90 帧）内 \(R_{BS}\) 恒定**；同一条序列的不同窗可以不同
- 网络 **看不到** \(R_{BS}\)，只输出手表左右腕、手机左右袋

### \(R_{BS}\) 怎么抽（Haar vs 欧拉）

要「覆盖全 SO(3)」有两层，别混：**集合上每个旋转都能抽到**，以及 **按体积均匀抽（Haar）**。

| 做法 | 能否抽到任意朝向 | 是否均匀 | 相对 \(I\) 测地线均值 |
|------|------------------|----------|----------------------:|
| 欧拉各轴 \([0,180]\)（本 README 结果表） | 否（正欧拉盒） | 否，还偏向大角 | ~137° |
| 欧拉各轴 \(\pm 180^\circ\) | 基本能（有重复参数） | 否（边角/万向节锁偏密） | ~126° |
| 轴均匀 + \(\theta\sim U[0,180^\circ]\) | 能 | 否（小角过多） | — |
| **均匀单位四元数（现行 yaml `offset_mode: haar`）** | **能** | **能** | **~127°** |

实现：\(q\sim\mathcal{N}(0,I_4)\) 再 \(L_2\) 归一化，转旋转矩阵。\(q\) 与 \(-q\) 是同一旋转。这等价于轴在球面均匀、转角密度 \(p(\theta)=(1-\cos\theta)/\pi\)（\(\theta\in[0,\pi]\)）。**不要**再筛「幅度 ≤ 180°」，轴角本身就在 \([0,\pi]\)。

其余协议不变：\(R_{MS}=R_{MB}R_{BS}\)，**\(a_M\) 不拧**；窗内恒定。欧拉路径留在 `offset_mode: euler` 以便复现本文件数字。Haar 对现成 \([0,180]\) 权是 OOD，必须从零重训第 1/2 步后再评。

## 实验决策

| 项 | 取值 |
|----|------|
| 设备 | 1 watch + 1 phone |
| 手表位置 | 0=左腕(LW), 1=右腕(RW) |
| 手机位置 | 0=左袋(LP), 1=右袋(RP) |
| 输入 | 每设备 `acc(3)+ori_flat(9)` ×2 → **24 维** |
| 窗长 / 训练步长 | 90 帧 / 15 帧（约 3s @30FPS） |
| 朝向 | **未知**：\(R_{MS}=R_{MB}R_{BS}\)，\(a_M\) 不拧；\(R_{BS}\) **窗内恒定**；默认 Haar 四元数（结果表仍是欧拉各轴 \([0,180]\)） |
| 训练 | AMASS 合成（每条序列枚举 4 种佩戴组合，在线注入 \(R_{BS}\)） |
| 测试 | IMUPoser 录制流当作 \(R_{MB}\) 再 inject（与 Week2 D5 一致） |
| 主指标 | **Joint Accuracy**（手表+手机都对） |
| 最优权重 | epoch **28** / 共 40；`best_joint_acc.pt`（窗内恒定协议） |

IMU 槽位与 MobilePoser 一致：`0=LW, 1=RW, 2=LP, 3=RP`。  
模型：与 Week1 相同的双头 BiLSTM，仅输入维从 12 改为 24。  
数据：在线注入，不把展开窗写到磁盘。

## 目录

```
experiments/week3_pos_rsb/
  README.md
  configs/default.yaml
  dataset/
    build_amass.py
    pos_dataset.py
  models/pos_classifier.py
  models/rot_extrinsic_dual.py   # Week2 dual 结构拷贝（不重训）
  train.py
  eval.py / visualize.py         # 第 1 步
  eval_step2.py / visualize_step2.py
  eval_step2_slot_ablation.py      # Q4：冻结 dual，只改槽位 one-hot
  eval_step3.py / visualize_step3.py / cascade_pose.py
  outputs/{checkpoints,logs,figures,data}
```

## 使用步骤（在仓库根目录执行）

### 0. 环境
```bash
conda activate mobileposer
cd /home/caolindong/projects/mobileposer
```

### 1. 造 AMASS 索引 + 归一化统计（不写展开窗）
```bash
python experiments/week3_pos_rsb/dataset/build_amass.py \
  --config experiments/week3_pos_rsb/configs/default.yaml
```
输出：`outputs/data/amass_index.pt`、`norm_stats.pt`

### 2. 训练
```bash
python experiments/week3_pos_rsb/train.py \
  --config experiments/week3_pos_rsb/configs/default.yaml
```
最优权重：`outputs/checkpoints/best_joint_acc.pt`  
日志：`outputs/logs/train_log.csv`  
已有 `last.pt` 时会从下一 epoch 续训。

### 3. 评估
```bash
python experiments/week3_pos_rsb/eval.py \
  --config experiments/week3_pos_rsb/configs/default.yaml
```
产物写在 `outputs/logs/`（**不入 git**，数字记到下方结果表）：
- `metrics_val.json`
- `metrics_test_{lw_lp,lw_rp,rw_lp,rw_rp}.json`
- `metrics_summary.json` / `metrics_step1.json`

现行 yaml 默认 `offset_mode: haar`。复现本文件欧拉表时设 `offset_mode: euler`。Haar 评测换新目录（例如 `outputs/logs/haar/`），不要覆盖 `euler180_retrain/`：

```bash
# 零样本（±45° 权重）：outputs/logs/euler180/
# 重训后（现行 live 权重）：
python experiments/week3_pos_rsb/eval.py --no-ablation \
  --device cuda:3 --log-dir experiments/week3_pos_rsb/outputs/logs/euler180_retrain
python experiments/week3_pos_rsb/eval_step2.py \
  --device cuda:3 --log-dir experiments/week3_pos_rsb/outputs/logs/euler180_retrain
python experiments/week3_pos_rsb/eval_step3.py \
  --device cuda:3 --log-dir experiments/week3_pos_rsb/outputs/logs/euler180_retrain
```

### 3b. Haar 从零重训（与欧拉权隔离）

磁盘不够再写一份 3.5G 的 `amass_dual_*.pt`，Haar 第 2 步改为**在线注入**（窗内恒定、与第 1 步同一套 AMASS 窗索引）。加速度不被 \(R_{BS}\) 拧，dual 的 acc 归一化直接拷贝欧拉 dual dump。

```bash
# 欧拉 [0,180] 权已备份到 checkpoints/euler180/，勿覆盖 live best_*.pt
python experiments/week3_pos_rsb/dataset/build_amass.py \
  --config experiments/week3_pos_rsb/configs/haar.yaml --skip-index

python experiments/week3_pos_rsb/train.py \
  --config experiments/week3_pos_rsb/configs/haar.yaml --device cuda:3
python experiments/week2_rot_ext/train_dual.py \
  --config experiments/week2_rot_ext/configs/haar.yaml --device cuda:4

python experiments/week3_pos_rsb/eval.py --no-ablation \
  --config experiments/week3_pos_rsb/configs/haar.yaml --device cuda:3
python experiments/week3_pos_rsb/eval_step2.py \
  --config experiments/week3_pos_rsb/configs/haar.yaml --device cuda:3
python experiments/week3_pos_rsb/eval_step3.py \
  --config experiments/week3_pos_rsb/configs/haar.yaml --device cuda:3
```

一键：`bash experiments/week3_pos_rsb/scripts/run_haar_retrain.sh`  
产物只进 `outputs/{checkpoints,logs,data}/haar/` 与 `week2_rot_ext/outputs/{checkpoints,logs,data}/haar/`。第 3 步姿态仍用官方 `checkpoints/weights.pth`。验收：第 2 步 None 列测地线均值约 **127°**（不是欧拉盒的 137°）。第 3 步会跑 **六次** MobilePoser（2×3）。

### 4. 可视化（序列时间线 + SMPL mesh 标注）
```bash
# 默认：自动挑好/坏序列，输出 timeline + mesh 拼图 + 混淆矩阵
python experiments/week3_pos_rsb/visualize.py --split test --combo lw_rp

# 指定序列（可与 Week1 的 110/12 对照）
python experiments/week3_pos_rsb/visualize.py --split test --combo lw_rp --seq-ids 13,8

# 按 seq-id 顺序导出全部序列的 GT/Pred timeline
python experiments/week3_pos_rsb/visualize.py --split test --combo lw_rp --all-sequences

# 指定序列并导出 GIF
python experiments/week3_pos_rsb/visualize.py --split test --combo lw_rp \
  --seq-ids 13 --gif --max-mesh-frames 30
```
图在 `outputs/figures/`（`--all-sequences` 时在子目录 `timelines_all_test_{combo}/`）：
- `timeline_seq{ID:03d}_{good|mid|bad}_test_{combo}.png`：横轴 Frame，纵轴位置 0/1/2/3，GT 实线 / Pred 虚线
- `mesh_seq{ID}_test_{combo}.png` / `.gif`：GT 姿态 mesh + 位置标注
- `cm_*.png`：混淆矩阵

说明：mesh 姿态来自 IMUPoser GT pose；颜色表示本步位置分类结果（不是姿态预测）。

### 5. 第 2 步：Pred 槽位 → \(R_{SB}\)（冻结 Week2 dual）
```bash
python experiments/week3_pos_rsb/eval_step2.py \
  --config experiments/week3_pos_rsb/configs/default.yaml

python experiments/week3_pos_rsb/visualize_step2.py
```
产物：`outputs/logs/metrics_step2.json`；图 `outputs/figures/step2_*.png`。  
**不重训**外参网络：加载 `week2_rot_ext/.../best_rot_err_dual.pt`（live 为 epoch 40）与 `norm_stats_dual.pt`。位置网仍用本目录 `norm_stats.pt`。  
现行脚本里 **Pred-win = Pred-seq**（都是每窗第 1 步槽，无序列投票）。Haar 请加 `--config experiments/week3_pos_rsb/configs/haar.yaml`。

Q4 槽位消融（冻结 dual，只改 one-hot；**换目录**，勿覆盖 `metrics_step2.json`）：

```bash
python experiments/week3_pos_rsb/eval_step2_slot_ablation.py \
  --device cuda:3 \
  --log-dir experiments/week3_pos_rsb/outputs/logs/ablation_q4
```

### 6. 第 3 步：校准 \(R_{MB}\) 接 MobilePoser
```bash
python experiments/week3_pos_rsb/eval_step3.py \
  --config experiments/week3_pos_rsb/configs/default.yaml

python experiments/week3_pos_rsb/visualize_step3.py --combo lw_rp --seq-ids 13,8
```
产物：`outputs/logs/metrics_step3.json`；图 `outputs/figures/step3_*.png`。  
需官方 `checkpoints/weights.pth`。默认 12 序列 × 四组合。校准在解剖表/机通道；**六种条件**各跑一遍姿态网（真槽/预测槽 × 真 \(R_{SB}\) / 真槽 dual \(\hat{R}_{SB}^{1}\) / 不校准，以及预测槽下的 pred-slot dual \(\hat{R}_{SB}^{2}\)）。Head 不注入。Haar 用 `configs/haar.yaml`，结果写入 `outputs/logs/haar/`（覆盖旧四列表）。

## 结果记录（第 1 步，欧拉 ±45°）

配置：`default.yaml`；训练窗长 W=90；checkpoint=`best_joint_acc.pt`（epoch 28）。  
评测日期：2026-08-16（窗内恒定 / **XYZ 欧拉每轴 \(\pm 45^\circ\)**）。  
每个 IMUPoser 组合均为 n=6003 窗 / 167 序列（与 Week1 相同切窗）。  
这是现成权重的**训练分布**；\([0^\circ,180^\circ]\) 零样本见文末。

### 主表（W=90）

| Split | Combo | Watch Acc | Phone Acc | Joint Acc | Seq Joint Acc |
|-------|-------|-----------|-----------|-----------|---------------|
| AMASS Val | 4 组合混合 | 0.984 | 0.915 | **0.903** | **0.974** |
| IMUPoser | LW+LP | 0.974 | 0.747 | **0.727** | **0.778** |
| IMUPoser | LW+RP | 0.975 | 0.650 | **0.642** | **0.725** |
| IMUPoser | RW+LP | 0.967 | 0.789 | **0.769** | **0.874** |
| IMUPoser | RW+RP | 0.953 | 0.588 | **0.563** | **0.527** |

- **Joint Acc**：单窗上手表+手机都对。
- **Seq Joint Acc**：同一序列内对窗预测做多数投票后再算 Joint（佩戴槽位整段仍恒定；变的是每窗的 \(R_{BS}\)）。

### 窗长消融（Joint Acc）

| W | AMASS Val | LW+LP | LW+RP | RW+LP | RW+RP |
|---|-----------|-------|-------|-------|-------|
| 30 | 0.802 | 0.663 | 0.584 | 0.689 | 0.514 |
| 60 | 0.871 | 0.706 | 0.626 | 0.749 | 0.552 |
| 90 | 0.903 | 0.727 | 0.642 | 0.769 | 0.563 |
| 150 | 0.929 | 0.756 | 0.655 | 0.805 | 0.583 |

### init_done（K=30 帧 ≈1s 预测稳定）

| Split / Combo | 触发率 | 稳定预测正确率 | 中位耗时 |
|---------------|--------|----------------|----------|
| AMASS Val | 0.919 | 0.945 | 1.0 s |
| IMUPoser LW+LP | 0.994 | 0.783 | 1.0 s |
| IMUPoser LW+RP | 1.000 | 0.754 | 1.0 s |
| IMUPoser RW+LP | 0.994 | 0.759 | 1.0 s |
| IMUPoser RW+RP | 0.988 | 0.564 | 1.0 s |

### 廉价验证：训练组合是否均衡？

检查产物：`outputs/logs/metrics_val.json` 的 `cheap_checks`。

| 检查 | 结果 |
|------|------|
| `amass_train` 四组合计数 | 各 **25.00%**（完全均衡，每组合 84103 窗） |
| `amass_val` 四组合计数 | 各 **25.00%**（每组合 19909 窗） |

真机 LP/RP 差异 **不是** 训练集组合偏斜造成的。

### 按运动类型（by_motion，四组合窗级加权平均，W=90）

数据来自 `outputs/logs/metrics_test_{lw_lp,lw_rp,rw_lp,rw_rp}.json` 的 `by_motion`。  
IMUPoser 原始命名有拼写/大小写变体，下表已合并同义名（如 `Joogging→Jogging`、`Lower Body→LowerBody`、`Armcrossing/ArmsCrossing→ArmCrossing`、`startClap*→StartClapping` 等）。`n` 为四组合窗数之和。

**准确率较高（全身/下肢动态为主）**

| 运动 | n | Joint | Watch | Phone |
|------|--:|------:|------:|------:|
| Walking | 6128 | **0.823** | 0.990 | 0.831 |
| Kicking | 436 | **0.821** | 0.986 | 0.835 |
| TennisSwings | 896 | **0.776** | 0.984 | 0.785 |
| Boxing | 556 | **0.712** | 0.935 | 0.754 |
| LowerBody | 2696 | **0.662** | 0.970 | 0.675 |
| Jogging | 1704 | **0.660** | 0.923 | 0.711 |

**准确率较低（上肢精细/对称动作，Phone 侧常崩）**

| 运动 | n | Joint | Watch | Phone |
|------|--:|------:|------:|------:|
| ArmCrossing | 784 | **0.529** | 0.997 | 0.529 |
| JumpingJacks | 776 | **0.513** | 0.905 | 0.564 |
| Pushups | 392 | **0.485** | 0.916 | 0.528 |
| ClappingFull | 368 | **0.432** | 0.823 | 0.505 |

中游常见：`Basketball` / `ArmSwing` / `Waving` / `Sitting` / `ArmRaises` / `Hopping` / `HeadMovements`（Joint 约 0.57–0.66）。

观察：
- **高分运动**仍是 Walking、Kicking、TennisSwings、Boxing：身体整体加速度大，左右袋相对可分。
- **低分运动**仍是上肢/对称动作：Watch 往往仍高（0.82–1.00），**Phone Acc 掉到 ~0.50–0.56**，拖垮 Joint。
- JumpingJacks 在未知朝向下仍明显低于 Week1。
- 单个「好序列」≠该运动整体容易。

### 定性可视化

推荐示例（combo=`lw_rp`，与 Week1 同一可视化协议；主片用于第 3 步三栏 mesh）：

| 类型 | seq-id | 运动 |
|------|--------|------|
| 好序列 | **13** | P1/Kicking |
| 坏序列 | **8** | P1/ArmSwing |
| Week1 对照好 | 110 | P6/Walking |
| Week1 对照坏 | 12 | P1/Boxing |

图：
- `outputs/figures/timeline_seq013_good_test_lw_rp.png`
- `outputs/figures/timeline_seq008_bad_test_lw_rp.png`
- `outputs/figures/mesh_seq013_test_lw_rp.png` / `.gif`
- `outputs/figures/mesh_seq008_test_lw_rp.png` / `.gif`
- `outputs/figures/cm_{watch,phone,joint4}_test_{combo}.png`
- 全序列时间线：`outputs/figures/timelines_all_test_lw_rp/`（167 条）

其它组合自动挑选的好/坏序列：LW+LP seq39 Hopping / seq100 HeadMovements；RW+LP seq38 ClappingFull / seq83 HeadMovements；RW+RP seq13 Kicking / seq100 HeadMovements。

## 与 Week1（无朝向干扰）对照

对照设定：同一批 AMASS 子集、同一 IMUPoser 切窗、同一双头 BiLSTM、同一 W=90。  
差别只有输入与朝向协议：

| | Week1 | Week3 第 1 步 |
|--|-------|----------------|
| 输入 | acc+gyro **12 维** | acc+\(R_{MS}\) **24 维** |
| 朝向 | **忽略**（不做 mount offset） | **未知** \(R_{BS}\)（下表数字是欧拉 \(\pm 45^\circ\)；现行配置已改为每轴 \([0^\circ,180^\circ]\)） |
| 加速度 | 原始 \(a_M\) | 原始 \(a_M\)（不拧） |

### 主指标对照（Joint Acc）

| Split | Week1 | Week3 | Δ |
|-------|------:|------:|--:|
| AMASS Val | **0.928** | 0.903 | −0.025 |
| IMUPoser LW+LP | 0.557 | **0.727** | +0.170 |
| IMUPoser LW+RP | **0.719** | 0.642 | −0.077 |
| IMUPoser RW+LP | 0.546 | **0.769** | +0.223 |
| IMUPoser RW+RP | **0.755** | 0.563 | −0.192 |

Watch / Phone 拆开看：

| Split | Week1 W / P | Week3 W / P |
|-------|-------------|-------------|
| AMASS Val | 0.977 / **0.948** | 0.984 / **0.915** |
| LW+LP | 0.885 / 0.617 | **0.974** / **0.747** |
| LW+RP | 0.891 / **0.790** | **0.975** / 0.650 |
| RW+LP | 0.937 / 0.594 | 0.967 / **0.789** |
| RW+RP | **0.944** / **0.793** | 0.953 / 0.588 |

Seq Joint 对照：Week1 四组合 0.467 / 0.749 / 0.461 / 0.778；Week3 为 0.778 / 0.725 / 0.874 / 0.527。未知朝向后不再是 Week1 那种「RP 序列级明显更高」。

### 差异解读

1. **合成域（AMASS）掉得不多。** Val Joint 从 0.928 降到 **0.903**（约 −2.5 点），几乎全部来自 **Phone**（0.948→0.915）；Watch 持平或略升（0.977→0.984）。未知 \(R_{BS}\) 主要伤害口袋左右可分性：\(R_{MS}\) 不再直接等于骨骼朝向。整段恒定旧协议曾掉到 0.832；窗内恒定后合成域更接近 Week1。
2. **真机不再是「右袋明显更好」。** Week1 是 RP 明显更好（Joint 0.72/0.76 vs LP 0.55/0.55）；本协议下 **LP 组合更好**（0.73/0.77 vs RP 0.64/0.56），最差换成 **RW+RP（0.563）**。Week1 的 RP 优势依赖「朝向未被扰乱」的口袋信号。
3. **Watch 在真机上不降反升。** 四组合 Watch Acc 从 0.88–0.94 到 0.95–0.97。瓶颈仍然在 Phone。
4. **运动层面：** Walking / Kicking 仍最高（Joint ≈0.82）；JumpingJacks / ClappingFull / ArmCrossing 最差。Watch 高、Phone 拖垮 Joint。
5. **窗长趋势一致。** 更长窗抬高窗级 Acc；AMASS W=30→150 为 0.802→0.929。
6. **init_done。** 中位仍约 1 s；AMASS 稳定正确率 0.945。真机正确率 0.56–0.78，RW+RP 最低。

### 简要结论
- 未知朝向下位置分类 **仍然可做**：合成域 Joint **0.90**（相对 Week1 仅 −2.5 点）；真机四组合 Joint 约 **0.56–0.77**。
- 瓶颈仍是 **手机左右袋**；手表左右腕在未知 \(R_{BS}\) 下依然很容易。
- Week1 的「右袋明显好于左袋」**不能**推广到未知朝向设定。
- 更长窗仍然有用；Walking / Kicking 等全身动态最好，上肢精细动作最差。
- 本步输出的 Pred 槽位将作为第 2 步估 \(R_{SB}\) 的条件。

## 第 2 步：由 Pred 位置推断 \(R_{SB}\)

不重训 \(R_{SB}\) 网络。冻结 Week2 双设备 `RotExtrinsicDualNet`（`best_rot_err_dual.pt`，epoch 38），把第 1 步槽位转成 Week2 绝对槽后作为 one-hot 条件。

槽位映射：第 1 步 \(y\in\{0,1\}\times\{0,1\}\) → `slot_watch∈{0,1}`、`slot_phone∈{2,3}`。  
特征都是 24 维 acc+\(R_{MS}\)；**位置网用本目录 `norm_stats.pt`，外参网用 Week2 `norm_stats_dual.pt`**。

协议与第 1 步相同：\(R_{MS}=R_{MB}R_{BS}\)，\(a_M\) 不拧，\(R_{BS}\) 窗内恒定、序列内可变。

> **历史表：** 下面 ±45° 数字里的 **Pred-seq 仍是序列多数投票**（2026-08-16）。现行代码已取消投票，Pred-seq 与 Pred-win 同义。现行 Haar 数字见文末「Haar 重训评测」。

对照（单位 °，越低越好）：

| 条件 | 含义 |
|------|------|
| **None** | \(\hat{R}_{SB}=I\) |
| **Pred-win** | 每窗用第 1 步 Pred 槽位 |
| **Pred-seq** | 同一 (序列, 组合) 上多数投票槽位再喂 Week2（槽位整段恒定；\(R_{BS}\) 仍按窗变） |
| **GT-slot** | 真值位置喂 Week2（本协议上界，应≈ Week2 dual） |
| **Oracle** | 完美 \(R_{SB}\)，0° |

评测日期：2026-08-16（**欧拉 ±45°**）。W=90；AMASS val n=79636；IMUPoser 每组合 n=6003 / 167 序列。

### 主表（\(R_{SB}\) 平均测地线角误差 °）

| Split | None | Pred-win | Pred-seq | GT-slot |
|-------|-----:|---------:|---------:|--------:|
| AMASS Val | 42.82 | 15.75 | **15.15** | 15.12 |
| IMUPoser LW+LP | 42.69 | 26.39 | **25.36** | 25.22 |
| IMUPoser LW+RP | 42.94 | 27.41 | **26.63** | 26.82 |
| IMUPoser RW+LP | 42.74 | 27.85 | **26.90** | 26.57 |
| IMUPoser RW+RP | 42.77 | 28.86 | **27.51** | 27.40 |

Watch / Phone 拆开（Pred-seq / GT-slot）：

| Split | Pred-seq W / P | GT-slot W / P |
|-------|----------------|---------------|
| AMASS Val | 18.58 / 11.71 | 18.57 / 11.67 |
| LW+LP | 29.36 / 21.37 | 29.38 / 21.05 |
| LW+RP | 29.74 / 23.52 | 29.74 / 23.90 |
| RW+LP | 32.24 / 21.56 | 31.87 / 21.26 |
| RW+RP | 32.33 / 22.68 | 32.17 / 22.63 |

### 分层：位置对不对，外参差多少

第 1 步 Joint 正确时，Pred-win 与 GT-slot **逐窗相同**（槽位一致，外参网冻结）。错误时才出现级联惩罚。

| Split | Joint OK n | Pred = GT-slot | Joint BAD n | Pred-win | GT-slot |
|-------|-----------:|---------------:|------------:|---------:|--------:|
| AMASS Val | 71894 | **14.38** | 7742 | 28.47 | 22.05 |
| LW+LP | 4365 | **24.12** | 1638 | 32.44 | 28.15 |
| LW+RP | 3853 | **25.27** | 2150 | 31.24 | 29.59 |
| RW+LP | 4618 | **25.45** | 1385 | 35.87 | 30.30 |
| RW+RP | 3382 | **26.46** | 2621 | 31.95 | 28.61 |

### 与 Week2 dual（位置已知）对照

Week2 dual 在 **已知槽位、只拧朝向** 下：AMASS val **15.12°**（watch 18.55 / phone 11.68）；IMUPoser D5 为 40 条序列子集 **26.03°**。

| | Week2 dual（GT 槽） | Week3 GT-slot | Week3 Pred-seq |
|--|--------------------:|--------------:|---------------:|
| AMASS Val mean ° | **15.12** | 15.12 | 15.15 |
| AMASS watch / phone | 18.55 / 11.68 | 18.57 / 11.67 | 18.58 / 11.71 |

AMASS 上 GT-slot 与 Week2 **对齐到 0.00°**（同一 79636 窗、同一冻结权重），说明本步协议与 Week2 dual 一致。Pred-seq 相对 GT-slot 只多 **0.02°**。

真机不可与 Week2 D5 的 26.03° 直接比绝对值：D5 是 40 序列子集，本步是 167 序列全量。公平上界是本表 GT-slot（25.2–27.4°）；Pred-seq 相对该上界约 **−0.2–0.3°**（lw_rp 上 Pred 略优于 GT-slot，来自序列投票）。

图：
- `outputs/figures/step2_rsb_main.png`：None / Pred-win / Pred-seq / GT-slot 分组柱
- `outputs/figures/step2_amass_watch_phone.png`：AMASS 表/机拆开
- `outputs/figures/step2_amass_stratified.png`：Joint OK vs BAD

### 第 2 步解读

1. **级联几乎吃满 Week2 上界。** AMASS Pred-seq 15.15° vs GT-slot 15.12° vs Week2 15.12°。第 1 步 Joint 0.90 已经够用：90% 窗上外参误差与「位置已知」完全相同（14.38°）；剩下 10% 窗 Pred 28.47 vs GT 22.05，槽位错了大约再罚 **6.4°**。
2. **序列投票略优于逐窗。** AMASS 15.75→15.15°；真机每组合再降约 0.8–1.4°。佩戴**槽位**整段恒定，多数投票抹掉第 1 步的窗级抖动；这与「\(R_{BS}\) 窗内才恒定」不矛盾。
3. **相对 None（≈43°）收益很大。** 合成从 43° 降到 ~15°；真机降到 25–28°。不估外参等于把 \(\pm 45^\circ\) 的 \(R_{BS}\) 吃进后续姿态。
4. **真机瓶颈仍是外参网本身，不是位置错。** Joint BAD 时 Pred 相对 GT-slot 只再差约 2–6°；而 GT-slot 已经在 25–30°（域差）。RW+LP 的级联惩罚最大（~5.6°）。
5. **腕难袋易沿用 Week2。** AMASS Pred-seq watch 18.58° / phone 11.71°，与 Week2 dual 的 18.55 / 11.68 同形态。

### 简要结论
- 未知朝向下：**位置 Pred → 冻结 Week2 dual** 可以把 \(R_{SB}\) 从 ~43° 拉到合成 **15.15°**、真机 **25–28°**，与位置已知上界对齐。
- 不必为第 2 步重训外参网；第 1 步 Joint ~0.90 时，槽位误差对外参的边际伤害很小（AMASS +0.02°）。
- 本步 \(\hat{R}_{SB}\) 供第 3 步 \(R_{MB}=R_{MS}\hat{R}_{SB}^{\top}\) 接 MobilePoser。

## 第 3 步：校准后接 MobilePoser 姿态

公式与 Week2 姿态下游相同：

\[
R_{MB} = R_{MS}\,\hat{R}_{SB}^{\top},\quad a_M = a_{\mathrm{obs}}
\]

冻结第 1 步位置网 + 第 2 步 Week2 dual，把校准后的 \(R_{MB},a_M\) 送入官方 MobilePoser（`checkpoints/weights.pth`）。注入/校准仍在解剖真值通道。默认 **12 序列 × 四组合**。

> **历史表：** 下面 ±45° 四列（None / Pred-seq / GT-slot / Oracle）是 **2026-09-02、序列/段投票、Oracle 整段拧回**。现行代码见 Haar 节：无投票、滑窗覆盖校准、**2×3 六条件**。不要把 7.47 / 9.07 cm 写进新 2×3。

对照（越低越好；**当时口径**）：

| 条件 | 含义 | 进姿态网的槽 |
|------|------|-------------|
| **None** | 不校准，\(R_{MS}\to\) pose | 解剖 GT |
| **Pred-seq** | 第 1 步 **90 帧段内**多数投票槽位 → Week2 dual \(\hat{R}_{SB}\)（段内平均）→ 校准后把**真实表/机 IMU 填进预测槽** | **预测槽** |
| **GT-slot** | 真值位置喂 Week2（本协议上界 ≈ Week2 dual Learned） | 解剖 GT |
| **Oracle** | 完美 \(R_{SB}\) | 解剖 GT |

评测日期：2026-09-02（窗内恒定 / 分段注入 / **Pred-pack** / **欧拉 ±45°**）。W=90；AMASS / IMUPoser 各 12 序列、48 combo-run。  
序列级 Joint（段内多数投票槽位都对，再按 combo-run 平均）：AMASS **0.979**，IMUPoser **0.833**。

### 主表（四组合平均，Pred-pack）

| 数据 | None pos | **Pred-seq pos** | GT-slot pos | Oracle pos | None ang | **Pred-seq ang** | GT-slot ang | Oracle ang |
|------|--------:|-----------------:|-----------:|-----------:|---------:|-----------------:|-----------:|-----------:|
| AMASS | 15.38 | **13.92** | 13.80 | 13.12 | 30.78 | **27.60** | 27.36 | 25.78 |
| IMUPoser | 11.33 | **7.47** | 6.95 | 5.46 | 21.92 | **16.50** | 15.27 | 12.20 |

单位：位置 cm / 角度 °。SIP / mesh 同序：AMASS None 34.5° / 18.8 cm → Pred 31.0° / 17.1 cm；IMUPoser None 23.8° / 13.7 cm → Pred 17.3° / 9.3 cm。

None / GT-slot / Oracle 与 2026-08-16 GT 打包评测逐格相同（打包通道没变）。**只有 Pred-seq 列是新口径。**

### IMUPoser 分组合位置 cm（Pred-pack）

| combo | None | Pred-seq | GT-slot | Oracle |
|-------|-----:|---------:|--------:|-------:|
| lw_lp_h | 11.68 | **7.09** | 6.89 | 5.42 |
| lw_rp_h（官方训配） | 10.15 | **7.07** | 6.92 | 5.33 |
| rw_lp_h | 12.46 | **8.43** | 7.44 | 5.55 |
| rw_rp_h | 11.03 | **7.28** | 6.53 | 5.54 |

AMASS 四分位 Pred 挤在 13.8–14.1 cm（None 15.2–15.7）。官方组合 `lw_rp_h` 上 Pred 与 GT-slot 只差 **0.15 cm**；RW 组合差距更大（`rw_lp_h` 8.43 vs 7.44，`rw_rp_h` 7.28 vs 6.53），和官方权只训过左腕+右袋一致。

### Pred-seq：序列 Joint OK / BAD

打包按 90 帧段，分层按**整段** Joint（窗口多数投票）。不是逐段误差。

| 数据 | Pred Joint-OK | Pred Joint-BAD |
|------|-------------:|---------------:|
| AMASS | 13.96 cm（n=47） | 11.92 cm（n=1，不可读） |
| IMUPoser | 7.52 cm（n=40） | 7.18 cm（n=8） |

真机 BAD 没有崩掉，也不能据此说「填反也不痛」：n=8 很小；序列级 Joint 不等于段级打包错误率。看平均：Pred-pack 相对 GT-slot 多 **0.52 cm**，相对下面作废的 GT 打包 Pred（7.21 cm）多 **0.26 cm**。

### 作废对照：2026-08-16 GT 打包 Pred-seq

当时 Pred-seq 校准写在真值通道、姿态网按解剖槽读取，**从未看到填反**。真机 Pred **7.21 cm**、`lw_rp_h` 6.95 cm 属于该口径，**不要写进 Pred-pack 主表或和新 7.47 cm 平均**。

| 数据 | None | Pred-seq（GT 打包，作废） | GT-slot | Oracle |
|------|-----:|-------------------------:|--------:|-------:|
| AMASS | 15.38 | 13.89 | 13.80 | 13.12 |
| IMUPoser | 11.33 | **7.21** | 6.95 | 5.46 |

### 与 Week2 dual 姿态下游对照

同一 12 序列、同一官方权重。Week2 位置已知；本步位置由第 1 步 Pred。Oracle 应对齐（完美 \(R_{SB}\) 与注入无关）。Pred-seq 列为 **Pred-pack**。

| | Week2 dual Learned | Week3 GT-slot | Week3 Pred-seq | Week2/3 Oracle |
|--|-------------------:|--------------:|---------------:|---------------:|
| AMASS pos cm | **13.53** | 13.80 | 13.92 | 13.12 |
| AMASS ang ° | 26.80 | 27.36 | 27.60 | 25.78 |
| IMUPoser pos cm | **6.87** | 6.95 | 7.47 | 5.46 |
| IMUPoser ang ° | 15.02 | 15.27 | 16.50 | 12.20 |

None 与 Learned 因 \(R_{BS}\) 采样（整段 vs 按窗）不同，不能逐窗对齐；Oracle 两边都是 13.12 / 5.46 cm，说明姿态主网与序列集合一致。

图：
- `outputs/figures/step3_pose_pos.png` / `step3_pose_ang.png`：None / Pred-seq / GT-slot / Oracle
- `outputs/figures/step3_imuposer_pos_combo.png`：真机分组合
- `outputs/figures/step3_mesh_seq013_lw_rp.png` / `step3_mesh_seq008_lw_rp.png`：GT vs \(R_{MS}\to\) pose vs 级联（与第 1 步同一对好/坏序列）
- 三栏视频：`outputs/figures/step3_pyrender/step3_pyrender_seq013_lw_rp_side.mp4`

### 第 3 步解读

1. **未知朝向闭环成立。** None > Pred-seq ≥ GT-slot ≥ Oracle。合成 15.4→13.9 cm（Oracle 13.1）；真机 **11.3→7.5 cm**（Oracle 5.5），角度 21.9°→16.5°。
2. **填进预测槽之后，级联仍接近「位置已知」。** AMASS Pred 与 GT-slot 差 **0.12 cm**（序列 Joint 0.98）。真机差 **0.52 cm**（序列 Joint 0.83）；官方组合 `lw_rp_h` 上 Pred 7.07 vs GT-slot 6.92。旧 GT 打包把这个差压成 0.27 cm / 0.3 mm，那是评测漏洞，不是鲁棒性。
3. **真机收益远大于合成。** acc 未拧，None 在合成上本就不差；真机未校准的 \(R_{MS}\) 会把 \(\pm 45^\circ\) 外参送进姿态网。
4. **四组合都能用，RW 更吃亏。** 官方训配 `lw_rp_h` Pred 7.07 cm；`rw_lp_h` 8.43 cm。解读仍以 `lw_rp_h` 为主。
5. **瓶颈在姿态网与真机域，不在第 1 步。** 真机 GT-slot 已在 6.95 cm，离 Oracle 5.5 cm 是外参网域差。相对 Week2 Learned（6.87 cm），未知位置 + Pred-pack 大约多 **0.6 cm**。

### 简要结论
- 位置 Pred → \(R_{SB}\) → \(R_{MB}\) → 把真实表/机填进预测槽 → MobilePoser **可以接上**：真机从 **11.3 cm 降到 7.5 cm**，仍接近位置已知的 Week2 Learned（6.9 cm）与 Oracle（5.5 cm）。
- 旧真机 Pred **7.21 cm 是 GT 打包，作废**；不能和新 7.47 cm 混用。
- 不必为姿态这一步重训任何网络。未知朝向的主要伤害已经被第 2 步的 \(\hat{R}_{SB}\) 吃掉；槽位填反的额外代价目前是亚厘米。
- \(R_{MS}\to\) pose 基线（None）在真机上明显更差，可视化见 `step3_mesh_seq*` / pyrender 视频。

## 零样本评测：欧拉每轴 \([0^\circ, 180^\circ]\)（现权重，未重训）

设定与现行 yaml 一致：XYZ 欧拉**每个轴** \(\mathrm{Uniform}[0^\circ, 180^\circ]\)（不是轴角幅度 180°，也不是 \(\pm 180^\circ\)）。测地线角均值约 **137°**。  
权重**没有**按新范围重训：第 1 步 `best_joint_acc.pt` epoch 28、第 2 步 Week2 dual `best_rot_err_dual.pt` epoch 38、姿态官方 `checkpoints/weights.pth`，三者都只见过 \(\pm 45^\circ\)（测地线约 43°）。  
评测日期：2026-09-03。第 1/2 步切窗与 ±45° 表相同；第 3 步仍是 **Pred-pack**、12 序列 × 四组合。  
产物：`outputs/logs/euler180/`（`metrics_step1.json` / `metrics_step2.json` / `metrics_step3.json`）。**未覆盖** ±45° 的 `outputs/logs/metrics_*.json`。

### 第 1 步 Joint Acc

| Split | Combo | Watch Acc | Phone Acc | Joint Acc | Seq Joint Acc |
|-------|-------|----------:|----------:|----------:|--------------:|
| AMASS Val | 4 组合混合 | 0.522 | 0.614 | **0.331** | 0.421 |
| IMUPoser | LW+LP | 0.509 | 0.616 | **0.308** | 0.383 |
| IMUPoser | LW+RP | 0.533 | 0.489 | **0.275** | 0.419 |
| IMUPoser | RW+LP | 0.475 | 0.625 | **0.311** | 0.347 |
| IMUPoser | RW+RP | 0.454 | 0.457 | **0.186** | 0.060 |

对照 ±45° 训练分布（上文主表）：

| Split | ±45° Joint | 0–180° Joint |
|-------|-----------:|-------------:|
| AMASS Val | **0.903** | 0.331 |
| LW+LP | **0.727** | 0.308 |
| LW+RP | **0.642** | 0.275 |
| RW+LP | **0.769** | 0.311 |
| RW+RP | **0.563** | 0.186 |

init_done（K=30 帧）：AMASS 触发率 0.788 / 稳定正确率 **0.377** / 中位 1.5 s；真机触发率仍高（0.98–0.99），稳定正确率 0.37 / 0.29 / 0.28 / **0.16**（RW+RP）。

### 第 2 步 \(R_{SB}\) 平均测地线角误差 °

| Split | None | Pred-win | Pred-seq | GT-slot |
|-------|-----:|---------:|---------:|--------:|
| AMASS Val | 136.97 | 117.31 | **117.40** | 113.89 |
| IMUPoser LW+LP | 137.01 | 121.44 | **121.45** | 119.21 |
| IMUPoser LW+RP | 136.62 | 120.77 | **120.67** | 118.58 |
| IMUPoser RW+LP | 136.77 | 122.72 | **122.50** | 118.51 |
| IMUPoser RW+RP | 136.53 | 122.27 | **123.57** | 117.75 |

Watch / Phone 拆开（Pred-seq / GT-slot）：

| Split | Pred-seq W / P | GT-slot W / P |
|-------|----------------|---------------|
| AMASS Val | 123.47 / 111.33 | 115.92 / 111.86 |
| LW+LP | 128.40 / 114.49 | 123.20 / 115.22 |
| LW+RP | 126.71 / 114.64 | 122.15 / 115.01 |
| RW+LP | 128.64 / 116.35 | 121.16 / 115.86 |
| RW+RP | 131.24 / 115.90 | 120.16 / 115.34 |

分层（位置对不对）：

| Split | Joint OK n | Pred = GT-slot | Joint BAD n | Pred-win | GT-slot |
|-------|-----------:|---------------:|------------:|---------:|--------:|
| AMASS Val | 26323 | **98.57** | 53313 | 126.57 | 121.46 |
| LW+LP | 1847 | **111.87** | 4156 | 125.69 | 122.47 |
| LW+RP | 1650 | **110.36** | 4353 | 124.72 | 121.69 |
| RW+LP | 1867 | **116.80** | 4136 | 125.39 | 119.29 |
| RW+RP | 1119 | **108.48** | 4884 | 125.43 | 119.88 |

对照 ±45°（Pred-seq / GT-slot mean °）：AMASS None 42.8→**137.0**（采样变宽，符合预期）。槽位完全正确时外参网仍剩 ~99–114°，说明瓶颈已经是 **Week2 dual 出分布**，不是第 1 步填错槽。

| Split | ±45° Pred-seq | ±45° GT-slot | **0–180° Pred-seq** | 0–180° GT-slot |
|-------|-------------:|-------------:|--------------------:|---------------:|
| AMASS Val | 15.15 | 15.12 | **117.40** | 113.89 |
| LW+LP | 25.36 | 25.22 | **121.45** | 119.21 |
| LW+RP | 26.63 | 26.82 | **120.67** | 118.58 |
| RW+LP | 26.90 | 26.57 | **122.50** | 118.51 |
| RW+RP | 27.51 | 27.40 | **123.57** | 117.75 |

### 第 3 步姿态（Pred-pack）

序列级 Joint：AMASS **0.417**（±45° 为 0.979），IMUPoser **0.250**（±45° 为 0.833）。Oracle 与 ±45° **逐格相同**（完美 \(R_{SB}\) 与注入幅度无关）。

| 数据 | None pos | **Pred-seq pos** | GT-slot pos | Oracle pos | None ang | **Pred-seq ang** | GT-slot ang | Oracle ang |
|------|--------:|-----------------:|-----------:|-----------:|---------:|-----------------:|-----------:|-----------:|
| AMASS | 26.25 | **20.79** | 21.16 | 13.12 | 54.32 | **43.40** | 44.47 | 25.78 |
| IMUPoser | 23.97 | **18.37** | 18.99 | 5.46 | 50.01 | **38.61** | 40.33 | 12.20 |

单位：位置 cm / 角度 °。SIP / mesh：AMASS None 59.7° / 32.4 cm → Pred 47.1° / 26.1 cm；IMUPoser None 54.5° / 29.3 cm → Pred 41.5° / 22.7 cm。

对照 ±45° Pred-pack 主表：AMASS Pred 13.92→**20.79 cm**；真机 Pred 7.47→**18.37 cm**。None 真机 11.33→**23.97 cm**。

### IMUPoser 分组合位置 cm

| combo | None | Pred-seq | GT-slot | Oracle |
|-------|-----:|---------:|--------:|-------:|
| lw_lp_h | 24.28 | **18.69** | 19.46 | 5.42 |
| lw_rp_h（官方训配） | 24.50 | **20.13** | 18.82 | 5.33 |
| rw_lp_h | 23.11 | **17.44** | 18.50 | 5.55 |
| rw_rp_h | 23.98 | **17.25** | 19.18 | 5.54 |

官方组合 `lw_rp_h` 上 Pred **20.13** vs GT-slot 18.82（±45° 曾是 7.07 vs 6.92）。Oracle 仍是 5.3–5.6 cm。

### Pred-seq：序列 Joint OK / BAD

| 数据 | Pred Joint-OK | Pred Joint-BAD |
|------|-------------:|---------------:|
| AMASS | 21.70 cm（n=20） | 20.13 cm（n=28） |
| IMUPoser | 17.38 cm（n=12） | 18.70 cm（n=36） |

### 零样本解读

1. **位置网在大安装角下基本失效。** ori 被拧到接近任意朝向后，网络主要靠未拧的 acc；Joint 从 0.90 掉到 0.33，真机最差 RW+RP **0.186**（序列级 0.06）。单头 Watch/Phone 仍有 0.45–0.63，两头同时对才崩。
2. **外参网上界也一起崩。** None≈137° 只说明采样对了。GT-slot（位置已知）AMASS 仍 **113.9°**，相对 ±45° 的 15.1° 是完全出分布；Joint 正确的窗也只到 98.6°。Pred-seq 相对 GT-slot 只再差约 2–6°，级联惩罚被外参网本身淹没。
3. **姿态闭环还能从 None 拉回一截，但离 Oracle 很远。** 真机 24.0→18.4 cm（Oracle 5.5）；合成 26.3→20.8 cm（Oracle 13.1）。Pred 与 GT-slot 几乎打平（甚至略好），因为剩余 \(\hat{R}_{SB}\) 误差已经 ~115°，槽位对错不再是主因。唯一例外是官方 `lw_rp_h`：Pred 20.13 差于 GT-slot 18.82。
4. **Oracle 对齐确认评测没写错。** 合成 13.12 cm / 25.78°、真机 5.46 cm / 12.20° 与 ±45° 表相同。
5. **这不是新范围的「可达性能」，只是现权重的 OOD 代价。** 要在 \([0^\circ,180^\circ]\) 上工作，需要按新范围重建 Week2 的 `amass_*.pt` 并重训第 1、2 步（姿态官方权仍只见过小安装角）。

### 简要结论
- 把安装旋转从 \(\pm 45^\circ\) 拉到每轴 \([0^\circ,180^\circ]\) 之后，**现成三级权重都不能零样本扛住**：Joint 0.90→0.33，\(R_{SB}\) 15°→117°，真机姿态 Pred 7.5→**18.4 cm**。
- 级联相对不校准仍有收益（真机 24.0→18.4 cm），但上界已经是 GT-slot 的 19.0 cm，不是位置分类的问题。
- 下一步若要覆盖大安装角，应先重训第 1 步位置网和第 2 步 dual，再重测 Pred-pack；不要把本表写进「未知朝向闭环已成立」的 ±45° 结论里。  
  **已做：** 见下一节「重训评测」（2026-09-04）。

## 重训评测：欧拉每轴 \([0^\circ, 180^\circ]\)（第 1/2 步已重训）

设定与零样本相同：XYZ 欧拉**每个轴** \(\mathrm{Uniform}[0^\circ, 180^\circ]\)，测地线角均值约 **137°**，Pred-pack，12 序列 × 四组合。  
差别只有权重：第 1 步 `best_joint_acc.pt` **epoch 23**（AMASS val Joint **0.840**）、第 2 步 Week2 dual `best_rot_err_dual.pt` **epoch 40**（AMASS val **20.72°**），都按 \([0^\circ,180^\circ]\) 从零训了 40 epoch。姿态仍是官方 `checkpoints/weights.pth`，**没有**重训。  
±45° 旧权备份在各自 `outputs/checkpoints/euler45/`。评测日期：2026-09-04。  
产物：`outputs/logs/euler180_retrain/`（`metrics_step1.json` / `metrics_step2.json` / `metrics_step3.json`）。**未覆盖**零样本 `euler180/`，也未覆盖 ±45° 的 `outputs/logs/metrics_*.json`。

### 第 1 步 Joint Acc

| Split | Combo | Watch Acc | Phone Acc | Joint Acc | Seq Joint Acc |
|-------|-------|----------:|----------:|----------:|--------------:|
| AMASS Val | 4 组合混合 | 0.939 | 0.883 | **0.840** | **0.952** |
| IMUPoser | LW+LP | 0.821 | 0.617 | **0.517** | 0.539 |
| IMUPoser | LW+RP | 0.821 | 0.513 | **0.445** | 0.455 |
| IMUPoser | RW+LP | 0.883 | 0.640 | **0.569** | 0.581 |
| IMUPoser | RW+RP | 0.881 | 0.559 | **0.503** | 0.461 |

三套对照（Joint Acc）：

| Split | ±45° 训练分布 | 0–180° 零样本 | **0–180° 重训** |
|-------|-------------:|-------------:|----------------:|
| AMASS Val | 0.903 | 0.331 | **0.840** |
| LW+LP | 0.727 | 0.308 | **0.517** |
| LW+RP | 0.642 | 0.275 | **0.445** |
| RW+LP | 0.769 | 0.311 | **0.569** |
| RW+RP | 0.563 | 0.186 | **0.503** |

init_done（K=30 帧）：AMASS 触发率 0.910 / 稳定正确率 **0.921** / 中位 1.0 s；真机触发率均为 1.00，稳定正确率 0.527 / 0.443 / 0.587 / 0.509。

按运动类型（四组合窗级加权，n≥300）：高分仍是 Walking **0.722**、Kicking 0.640、TennisSwings 0.586；低分仍是 ArmCrossing **0.226**、ClappingFull 0.234、Basketball 0.269、ArmRaises 0.295。瓶颈还是 Phone。

### 第 2 步 \(R_{SB}\) 平均测地线角误差 °

| Split | None | Pred-win | Pred-seq | GT-slot |
|-------|-----:|---------:|---------:|--------:|
| AMASS Val | 136.97 | 23.64 | **21.03** | 20.70 |
| IMUPoser LW+LP | 137.01 | 46.17 | **40.06** | 37.76 |
| IMUPoser LW+RP | 136.62 | 46.26 | **40.32** | 37.60 |
| IMUPoser RW+LP | 136.77 | 43.88 | **39.23** | 38.11 |
| IMUPoser RW+RP | 136.53 | 43.67 | **39.50** | 38.56 |

Watch / Phone 拆开（Pred-seq / GT-slot）：

| Split | Pred-seq W / P | GT-slot W / P |
|-------|----------------|---------------|
| AMASS Val | 25.20 / 16.86 | 24.72 / 16.69 |
| LW+LP | 46.12 / 34.01 | 43.04 / 32.48 |
| LW+RP | 46.08 / 34.55 | 42.24 / 32.95 |
| RW+LP | 46.00 / 32.47 | 44.72 / 31.51 |
| RW+RP | 46.66 / 32.34 | 44.73 / 32.40 |

分层（位置对不对）：

| Split | Joint OK n | Pred = GT-slot | Joint BAD n | Pred-win | GT-slot |
|-------|-----------:|---------------:|------------:|---------:|--------:|
| AMASS Val | 66901 | **18.54** | 12735 | 50.45 | 32.08 |
| LW+LP | 3102 | **33.91** | 2901 | 59.29 | 41.88 |
| LW+RP | 2673 | **33.89** | 3330 | 56.19 | 40.57 |
| RW+LP | 3414 | **35.74** | 2589 | 54.62 | 41.25 |
| RW+RP | 3021 | **35.50** | 2982 | 51.95 | 41.67 |

对照：AMASS GT-slot **20.70°** 与 Week2 dual 重训 val **20.72°** 对齐（同一冻结权重）。Pred-seq 相对 GT-slot 只多 **0.33°**（±45° 时是 +0.03°）。

三套对照（Pred-seq mean °）：

| Split | ±45° 训练分布 | 0–180° 零样本 | **0–180° 重训** |
|-------|-------------:|-------------:|----------------:|
| AMASS Val | 15.15 | 117.40 | **21.03** |
| LW+LP | 25.36 | 121.45 | **40.06** |
| LW+RP | 26.63 | 120.67 | **40.32** |
| RW+LP | 26.90 | 122.50 | **39.23** |
| RW+RP | 27.51 | 123.57 | **39.50** |

三套对照（GT-slot mean °）：

| Split | ±45° 训练分布 | 0–180° 零样本 | **0–180° 重训** |
|-------|-------------:|-------------:|----------------:|
| AMASS Val | 15.12 | 113.89 | **20.70** |
| LW+LP | 25.22 | 119.21 | **37.76** |
| LW+RP | 26.82 | 118.58 | **37.60** |
| RW+LP | 26.57 | 118.51 | **38.11** |
| RW+RP | 27.40 | 117.75 | **38.56** |

真机 Pred-seq 从零样本 **120.67–123.57°** 回到 **39.23–40.32°**，仍高于 ±45° 的 **25.36–27.51°**。GT-slot 同步为 **37.60–38.56°**（±45° 为 25.22–27.40°，零样本 ~118–119°）：大安装角下外参网的真机域差还在，但已经从出分布拉回来。

### 第 3 步姿态（Pred-pack）

序列级 Joint：AMASS **0.958**（零样本 0.417，±45° 0.979），IMUPoser **0.792**（零样本 0.250，±45° 0.833）。Oracle 与 ±45° / 零样本 **逐格相同**（完美 \(R_{SB}\) 与注入幅度、第 1/2 步权重都无关）。

| 数据 | None pos | **Pred-seq pos** | GT-slot pos | Oracle pos | None ang | **Pred-seq ang** | GT-slot ang | Oracle ang |
|------|--------:|-----------------:|-----------:|-----------:|---------:|-----------------:|-----------:|-----------:|
| AMASS | 26.25 | **14.81** | 14.59 | 13.12 | 54.32 | **29.68** | 29.12 | 25.78 |
| IMUPoser | 23.97 | **8.56** | 7.79 | 5.46 | 50.01 | **19.39** | 17.43 | 12.20 |

单位：位置 cm / 角度 °。SIP / mesh：AMASS None 59.7° / 32.4 cm → Pred 33.1° / 18.5 cm；IMUPoser None 54.5° / 29.3 cm → Pred 20.2° / 10.8 cm。

三套 Pred-pack 对照：

| 数据 | ±45° Pred | 0–180° 零样本 Pred | **0–180° 重训 Pred** | Oracle |
|------|----------:|-------------------:|---------------------:|-------:|
| AMASS pos cm | 13.92 | 20.79 | **14.81** | 13.12 |
| IMUPoser pos cm | 7.47 | 18.37 | **8.56** | 5.46 |

### IMUPoser 分组合位置 cm

| combo | None | Pred-seq | GT-slot | Oracle |
|-------|-----:|---------:|--------:|-------:|
| lw_lp_h | 24.28 | **8.68** | 8.02 | 5.42 |
| lw_rp_h（官方训配） | 24.50 | **8.23** | 7.41 | 5.33 |
| rw_lp_h | 23.11 | **8.59** | 8.04 | 5.55 |
| rw_rp_h | 23.98 | **8.75** | 7.67 | 5.54 |

官方组合 `lw_rp_h` 上 Pred **8.23** vs GT-slot 7.41（零样本曾是 20.13 vs 18.82；±45° 是 7.07 vs 6.92）。四组合 Pred 挤在 8.2–8.8 cm。

AMASS 四分位 Pred 挤在 14.6–15.1 cm（None 25.0–28.6）。

### Pred-seq：序列 Joint OK / BAD

| 数据 | Pred Joint-OK | Pred Joint-BAD |
|------|-------------:|---------------:|
| AMASS | 14.66 cm（n=46） | 18.31 cm（n=2） |
| IMUPoser | 8.63 cm（n=38） | 8.31 cm（n=10） |

真机 BAD 没有崩；相对 GT-slot 的平均差是 **0.77 cm**（±45° Pred-pack 是 0.52 cm）。

### 重训解读

1. **第 1 步已经回到可用。** AMASS Joint 0.331→**0.840**（训练曲线 best，对照 ±45° 的 0.903 还差 6 点，主要在 Phone 0.883 vs 0.915）。真机 0.19–0.31→**0.45–0.57**，仍低于 ±45° 的 0.56–0.77，但远好于乱猜。
2. **第 2 步上界回到 Week2 dual。** AMASS GT-slot **20.70°** ≈ dual val 20.72°（零样本 113.89°）。Pred-seq 21.03°，级联只多 0.33°。真机 Pred-seq：**LW+LP 40.06°**、**LW+RP 40.32°**、**RW+LP 39.23°**、**RW+RP 39.50°**（零样本 121.45 / 120.67 / 122.50 / 123.57°；±45° 为 25.36 / 26.63 / 26.90 / 27.51°）。位置对的窗约 33.9–35.7°，错的窗再罚 ~16–25°。
3. **第 3 步闭环重新成立。** 真机 24.0→**8.56 cm**（Oracle 5.46）；合成 26.3→**14.81 cm**（Oracle 13.12）。相对零样本的 18.4 / 20.8 cm 是主收益。相对 ±45° 训练分布（7.47 / 13.92）大约多 **1.1 / 0.9 cm**：剩下的是外参 21° vs 15°、以及官方姿态权只见过小安装角。
4. **官方组合仍然最好读。** `lw_rp_h` Pred 8.23 cm，四组合差距很小（8.2–8.8），不再出现零样本那种 17–20 cm。
5. **Oracle 仍然对齐。** 13.12 cm / 25.78°、5.46 cm / 12.20°，说明评测通道与 ±45° / 零样本一致，变的只是第 1/2 步权重。

### 简要结论
- 按每轴 \([0^\circ,180^\circ]\) 重训第 1、2 步之后，**大安装角级联可以接上**：真机 Pred 从零样本 **18.4 cm 降到 8.6 cm**，合成 20.8→14.8 cm，接近 ±45° 训练分布上的 7.5 / 13.9 cm。
- 第 1 步 AMASS Joint **0.840**、第 2 步 GT-slot **20.7°** 已经够用；真机还差在外参域差（GT-slot 38° vs ±45° 的 26°）和未重训的官方姿态权。
- 不要把零样本 18.4 cm 写进「重训后」结论；也不要把本表 8.6 cm 和 ±45° 的 7.5 cm 当成同一训练分布。

## Q4：错槽外参（只评、不重训）

顾问问：Week2 dual 是否把槽位 one-hot **过拟合**？若乱填槽几乎不掉，槽条件就没用，才值得做 4.6（去掉槽、重训外参）。Q4 **只改条件、不改 IMU、不重训**。

设定与「重训评测」第 2 步同一套窗 / 注入 / live 权重：第 1 步 `best_joint_acc.pt` **epoch 23**，Week2 dual **epoch 40**；欧拉每轴 \([0^\circ,180^\circ]\)。IMU 特征冻结，只换 8 维槽位 one-hot（表 4 + 机 4）。脚本：`eval_step2_slot_ablation.py`。产物：`outputs/logs/ablation_q4/metrics_slot_ablation.json`。

| 条件 | 含义 |
|------|------|
| **None** | 不估 \(R_{SB}\)（恒等），对照采样宽度 |
| **GT-slot** | 真值位置 one-hot（4.0，上界） |
| **Pred-seq** | 第 1 步序列多数投票槽（级联主路径，已在 `eval_step2`） |
| **Random（4.2）** | 每窗独立乱抽：表 \(\{0,1\}\)、机 \(\{2,3\}\) |
| **Swap（4.3）** | 左右对调：LW↔RW、LP↔RP |
| **Zero（4.4）** | 全零 one-hot（训练未见过的码） |

指标：\(R_{SB}\) 平均测地线角误差 °（越低越好）。AMASS Val n=79636；真机每组合 n=6003。

### AMASS Val

| 条件 | mean | watch / phone |
|------|-----:|--------------:|
| None | 136.97 | 136.99 / 136.94 |
| GT-slot | **20.70** | 24.72 / 16.69 |
| Pred-seq | **21.03** | 25.20 / 16.86 |
| Random | **49.83** | 75.79 / 23.87 |
| Swap | **78.97** | 126.89 / 31.06 |
| Zero | 39.66 | 56.75 / 22.58 |

GT-slot / Pred-seq 与重训第 2 步表对齐（20.70° / 21.03°）。Random 相对 GT 再差 **+29°**，Swap **+58°**。表对错槽更敏感（Random 表 75.8° vs 机 23.9°；Swap 表 126.9° 已接近 None）。

### IMUPoser（mean °）

| Split | None | GT-slot | Pred-seq | Random | Swap | Zero |
|-------|-----:|--------:|---------:|-------:|-----:|-----:|
| LW+LP | 137.01 | 37.76 | 40.06 | **62.50** | **87.20** | 71.63 |
| LW+RP | 136.62 | 37.60 | 40.32 | **61.92** | **86.66** | 70.71 |
| RW+LP | 136.77 | 38.11 | 39.23 | **62.39** | **85.82** | 44.60 |
| RW+RP | 136.53 | 38.56 | 39.50 | **61.68** | **84.41** | 43.95 |

真机 Random 约 **62°**（GT-slot 38°），Swap 约 **85–87°**。Zero 在 RW 组合约 44°、LW 组合约 71°，仍明显差于 GT-slot。

### 解读

1. **槽位条件有用。** 乱槽会涨，不是「填什么槽都一样」。
2. **级联主路径几乎吃满上界。** Pred-seq 相对 GT-slot 只多 0.33°（AMASS）/ 约 2°（真机），第 1 步填槽不是第 2 步的主瓶颈。
3. **系统错槽比随机更伤。** Swap 把表拧到接近不校准；Random 平均介于 GT 与 Swap 之间。
4. **不做 4.6。** 去掉槽再重训外参没有必要：错槽已经证明 one-hot 被用上了，而 Pred 槽已经够准。

### 简要结论
- 顾问担心的「错槽外参过拟合到无用」不成立：AMASS Random **49.8°** vs GT **20.7°**，Swap **79.0°**。
- 不要把本表写进 ±45° 第 2 步，也不要覆盖 `euler180_retrain/metrics_step2.json`。

## Haar 重训评测（均匀 SO(3)，第 1/2 步从零重训）

设定：\(R_{BS}\) 窗内恒定；**Haar 单位四元数**（不是欧拉 \([0,180]\)）。第 2 步 None 列测地线均值 **126.6°**（验收约 127°）。姿态仍是官方 `checkpoints/weights.pth`，不重训。第 1 步 Joint 评测日期 2026-09-06；**第 2/3 步按下述 2026-09-12 口径重评**（覆盖 `outputs/logs/haar/metrics_step2.json`、`metrics_step3.json`）。

**做法：**
- 欧拉 [0,180] 权备份到 `checkpoints/euler180/`。**没有覆盖** live `best_joint_acc.pt` / `best_rot_err_dual.pt`。
- 独立配置 `configs/haar.yaml`：ckpt / log / data 全在 `*/haar/`。
- 第 1 步：`best_joint_acc.pt` **epoch 38**，AMASS val Joint **0.742**。
- 第 2 步：在线注入 dual；`best_rot_err_dual.pt` **epoch 40**，AMASS val GT-slot **25.52°**。
- 第 3 步：官方姿态权；**2×3 六条件**。

**2026-09-12 级联协议（与代码一致）：**
- 第 1/2 步训练与窗评测：每个 90 帧滑窗独立一对 \(R_{BS}\)。
- 第 3 步整段注入：不重叠段（前段恰好 90 帧，末段吃余数）内 \(R_{BS}\) 恒定；滑窗不跨段。
- **无序列/段投票。** 每窗第 1 步槽 → 该窗 dual；重叠后窗覆盖。
- 校准（Pred / GT-slot dual / 真 \(R_{SB}\)）都按滑窗写 90 帧；未覆盖尾巴保持 \(R_{MS}\)。
- 预测槽打包：覆盖帧用该窗预测槽；**末段未覆盖帧沿用最后一窗预测槽**（不再默认真槽）。真槽三路仍按解剖 GT 打包。
- 六个姿态条件：

| JSON key | 进姿态网的槽 | 朝向 |
|----------|--------------|------|
| `gt_true` | 真槽 | 真 \(R_{SB}\) |
| `gt_hat1` | 真槽 | dual（真槽 one-hot）\(\hat{R}_{SB}^{1}\) |
| `gt_none` | 真槽 | 不校准 \(R_{MS}\) |
| `pred_true` | 预测槽 | 真 \(R_{SB}\) |
| `pred_hat2` | 预测槽 | dual（预测槽 one-hot）\(\hat{R}_{SB}^{2}\)（级联） |
| `pred_none` | 预测槽 | 不校准 \(R_{MS}\) |

权重路径：
- 第 1 步 `experiments/week3_pos_rsb/outputs/checkpoints/haar/best_joint_acc.pt`
- 第 2 步 `experiments/week2_rot_ext/outputs/checkpoints/haar/best_rot_err_dual.pt`

复现：`bash experiments/week3_pos_rsb/scripts/run_haar_retrain.sh`（训练）或 `python experiments/week3_pos_rsb/eval_step2.py --config experiments/week3_pos_rsb/configs/haar.yaml` / `eval_step3.py`（只评）。**禁止** `default.yaml`（Haar 采样）去加载 live 欧拉 `best_*.pt`。

### 第 1 步 Joint Acc

| Split | Combo | Watch Acc | Phone Acc | Joint Acc | Seq Joint Acc |
|-------|-------|----------:|----------:|----------:|--------------:|
| AMASS Val | 4 组合混合 | 0.843 | 0.846 | **0.742** | **0.881** |
| IMUPoser | LW+LP | 0.524 | 0.517 | **0.292** | 0.317 |
| IMUPoser | LW+RP | 0.505 | 0.498 | **0.290** | 0.240 |
| IMUPoser | RW+LP | 0.706 | 0.519 | **0.369** | 0.359 |
| IMUPoser | RW+RP | 0.716 | 0.469 | **0.363** | 0.329 |

四套 Joint Acc 对照：

| Split | ±45° | 欧拉 0–180 零样本 | 欧拉 0–180 重训 | **Haar 重训** |
|-------|-----:|------------------:|----------------:|--------------:|
| AMASS Val | 0.903 | 0.331 | 0.840 | **0.742** |
| LW+LP | 0.727 | 0.308 | 0.517 | **0.292** |
| LW+RP | 0.642 | 0.275 | 0.445 | **0.290** |
| RW+LP | 0.769 | 0.311 | 0.569 | **0.369** |
| RW+RP | 0.563 | 0.186 | 0.503 | **0.363** |

Haar 比欧拉盒更难：合成 Joint 0.840→0.742，真机从 0.45–0.57 掉到 **0.29–0.37**。Watch 在 RW 组合仍约 0.71，Phone 四组合都在 0.47–0.52。

### 第 2 步 \(R_{SB}\) 平均测地线角误差 °（2026-09-12，无序列投票）

Pred-win 与 Pred-seq **同数**（每窗第 1 步槽）。旧投票口径 AMASS Pred-seq 29.31° **作废**。

| Split | None | Pred（窗=序列） | GT-slot |
|-------|-----:|----------------:|--------:|
| AMASS Val | 126.57 | **34.85** | 25.52 |
| IMUPoser LW+LP | 125.89 | **82.07** | 54.46 |
| IMUPoser LW+RP | 126.18 | **83.90** | 55.24 |
| IMUPoser RW+LP | 126.80 | **75.12** | 59.92 |
| IMUPoser RW+RP | 126.21 | **74.19** | 58.16 |

Watch / Phone 拆开（Pred / GT-slot）：

| Split | Pred W / P | GT-slot W / P |
|-------|------------|---------------|
| AMASS Val | 45.01 / 24.70 | 30.24 / 20.81 |
| LW+LP | 98.94 / 65.19 | 59.73 / 49.20 |
| LW+RP | 98.14 / 69.66 | 60.90 / 49.57 |
| RW+LP | 85.21 / 65.03 | 63.59 / 56.24 |
| RW+RP | 84.56 / 63.83 | 62.42 / 53.91 |

分层：Joint 对时 Pred=GT-slot；错时才有级联罚。

| Split | Joint OK n | Pred = GT-slot | Joint BAD n | Pred | GT-slot |
|-------|-----------:|---------------:|------------:|-----:|--------:|
| AMASS Val | 59099 | **20.63** | 20537 | 75.77 | 39.59 |
| LW+LP | 1753 | **49.28** | 4250 | 95.59 | 56.60 |
| LW+RP | 1742 | **47.99** | 4261 | 98.58 | 58.20 |
| RW+LP | 2218 | **54.54** | 3785 | 87.18 | 63.07 |
| RW+RP | 2180 | **48.27** | 3823 | 88.97 | 63.80 |

对照（Pred / GT-slot °）：

| Split | 欧拉重训 Pred / GT | **Haar Pred / GT（无投票）** |
|-------|-------------------:|----------------------------:|
| AMASS | 21.03 / 20.70 | **34.85 / 25.52** |
| 真机四组合 | 39–40 / 38 | **74–84 / 54–60** |

None≈127° 说明 Haar 采样对了。取消投票后 Pred 相对 GT-slot：合成 **+9.3°**（旧投票只有 +4°）；真机大约再差 **15–29°**。GT-slot 本身仍是 **25.5° / 54–60°**。

### 第 3 步姿态（2×3，positional cm，2026-09-12）— 默认 12 条

**这是默认主表，不是下面 60 条子集。** IMUPoser 为文件前 12 条（`0–11`，以 P1 为主）× 四组合，并含 AMASS 12 条。JSON：`outputs/logs/haar/metrics_step3.json`。旧四列 Haar 真机 Pred-seq **9.07 cm / Oracle 5.46 cm 作废**（当时有投票、Oracle 整段拧回）。`gt_none` 仍为 21.72，与旧 None 一致。**不要**用 `haar/n60/` 的数字改这张表。

**平均位置误差 cm：**

| | 真 \(R_{SB}\) | dual \(\hat{R}_{SB}\) | 不校准 |
|--|--:|--:|--:|
| **AMASS 真槽** | 14.15 | 16.08（hat1） | 24.13 |
| **AMASS 预测槽** | 14.72 | **16.18（hat2）** | 24.11 |
| **IMUPoser 真槽** | 7.81 | 10.45（hat1） | 21.72 |
| **IMUPoser 预测槽** | 10.99 | **10.88（hat2，级联）** | 21.39 |

同表角度 °：AMASS 28.09 / 32.73 / 50.04 与 29.64 / 33.00 / 50.06；真机 16.51 / 22.79 / 45.48 与 24.73 / 24.34 / 45.13。

combo-run 上窗 Joint 正确率 ≥0.5：AMASS **0.812**（hat2 OK/BAD 15.38 / 19.67 cm，n=39/9）；真机 **0.354**（10.72 / 10.97 cm，n=17/31）。这不是帧级「手表填反」。

对照（级联 cm；旧列不可与 2×3 混平均）：

| Split | ±45° Pred-seq（旧投票） | 欧拉重训 | Haar 旧四列 Pred-seq | **Haar pred_hat2** | Haar gt_true |
|-------|------------------------:|---------:|---------------------:|-------------------:|-------------:|
| AMASS | 13.92 | 14.81 | 15.31 | **16.18** | 14.15 |
| IMUPoser | 7.47 | 8.56 | 9.07 | **10.88** | 7.81 |

全身 MPJPE 是骨盆对齐后 24 关节平均，真槽 vs 预测槽在真 \(R_{SB}\) 下真机差 **+3.2 cm**（7.81→10.99），不是「左臂接到右臂」的几十厘米。hat1 vs hat2 只差 0.4 cm，因为 dual 误差已经很大，且两列 \(\hat{R}_{SB}\) 的 one-hot 不同。

### 第 3 步姿态（2×3，2026-09-12）— IMUPoser 60 条分层子集

**与上一节默认 12 条主表分开记，不要混平均、不要覆盖 `metrics_step3.json`。** 只评 IMUPoser（`--seq-ids` 跳过 AMASS）。P1–P10 各 6 条、动作铺开、`n_frames≥90`；与默认 12 条只重叠 `0,3,4,6,8,10`。JSON：`outputs/logs/haar/n60/metrics_step3_subset.json`。协议与上一节相同（无投票、滑窗校准、2×3），并多记帧级槽分层。

`--seq-ids`：

`0,3,4,6,8,10,16,20,21,25,27,30,41,45,46,47,48,50,52,55,56,62,63,64,67,71,72,76,77,78,87,91,92,95,96,97,100,101,107,109,110,114,120,121,122,126,128,132,133,134,137,139,140,149,155,156,157,158,164,165`

复现：`python experiments/week3_pos_rsb/eval_step3.py --config experiments/week3_pos_rsb/configs/haar.yaml --log-dir experiments/week3_pos_rsb/outputs/logs/haar/n60 --seq-ids …`（权重仍是 Haar `haar/` ckpt + 官方姿态权）。

**60 条 × 四组合，平均位置误差 cm（combo-run 再平均，与 12 条主表同口径）：**

| | 真 \(R_{SB}\) | dual \(\hat{R}_{SB}\) | 不校准 |
|--|--:|--:|--:|
| **IMUPoser 真槽** | 9.28 | 11.52（hat1） | 21.95 |
| **IMUPoser 预测槽** | 12.09 | **12.07（hat2，级联）** | 21.72 |

同表角度 °：真槽 20.27 / 26.13 / 46.74；预测槽 27.95 / 27.90 / 46.37。combo-run 窗 Joint≥0.5：**0.250**（hat2 OK/BAD 12.01 / 12.09 cm，n=60/180）。相对默认 12 条真机 pred_hat2 **10.88**、gt_true **7.81**：本子集更难、P1 占比更低，**不是**把 12 条重算一遍。

**帧级槽分层**（预测打包槽 vs 解剖真槽；骨盆对齐 cm；**帧池化**，不要和上面 combo-run 表直接相减）：

`n_frames=150836`；手表对 0.608、手机对 0.504、都对 0.330。

| 条件 | 指标 | 都对 | 表对机错 | 表错机对 | 都错 |
|------|------|-----:|--------:|--------:|-----:|
| 占比 | 帧比例 | 0.330 | 0.277 | 0.173 | 0.219 |
| `pred_true` | 全身 | 7.57 | 9.54 | 14.65 | 15.48 |
| `pred_true` | 左腕 / 右腕 | 12.75 / 13.89 | 17.10 / 18.13 | **37.42 / 43.89** | **40.74 / 43.36** |
| `pred_hat2` | 全身 | 9.44 | 11.51 | 10.94 | 11.76 |
| `pred_hat2` | 左腕 / 右腕 | 17.71 / 18.44 | 22.96 / 23.78 | 22.13 / 21.57 | 25.14 / 23.95 |
| `gt_true` | 全身 | 7.45 | 8.64 | 7.64 | 8.02 |

隔离打包看 `pred_true`：表填错时左右腕到 **37–44 cm**；全身仍是 24 关节平均所以只有 +7–8 cm。`gt_true` 四层都在 7.5–8.6 cm，说明分层标签跟「难动作」几乎无关，差来自预测槽打包。`pred_hat2` 全身四层被 dual 误差抹平（9.4–11.8 cm），不要用它代替 `pred_true` 谈填槽。

### Haar 解读

1. **采样验收通过。** 第 2 步 None 126.6°，不是欧拉盒的 137°。
2. **Haar 比欧拉 [0,180] 更难训。** 位置 Joint 合成 0.84→0.74、真机约 0.29–0.37；外参 GT-slot 合成 20.7°→25.5°、真机 38°→55°。
3. **取消投票后第 1 步填槽对外参不再「几乎免费」。** 合成 Pred 34.85 vs GT 25.52；真机 Pred 74–84 vs GT 54–60。
4. **第 3 步级联仍明显好于不校准。** 默认 12 条真机 21.4→**10.9 cm**（pred_hat2），上界 gt_true 7.81 cm。60 条分层子集真机 21.7→**12.07 cm**，上界 9.28 cm（`haar/n60/`，不要写进 12 条主表）。
5. **不要把 Haar 数字写进欧拉表，也不要把 9.07 cm 当现行级联。** 权重与 JSON 都在 `haar/`；12 条主表 `haar/metrics_step3.json`，60 条 `haar/n60/metrics_step3_subset.json`。

## 已知注意点
- **口径：** 代码默认是 Haar 均匀 SO(3)。欧拉数字：旧 \(\pm 45^\circ\) 在 `outputs/logs/metrics_*.json`；零样本 `euler180/`；欧拉重训 `euler180_retrain/`（真机 Pred **8.56 cm**，旧四列）；Haar 重训默认 12 条 `haar/metrics_step3.json`（真机级联 **pred_hat2 10.88 cm**）；Haar 60 条子集 `haar/n60/`（**12.07 cm**，不要写进 12 条主表）；Q4 `ablation_q4/`。这些目录不要互相覆盖。旧整段协议数字不要写进本周汇报。
- IMUPoser 官方数据是 5 路全开；测试时把录制 ori 当作 \(R_{MB}\) 再乘随机 \(R_{BS}\)。
- 与 Week1 对照时，输入模态也不相同（gyro vs \(R_{MS}\)），AMASS Val 是更干净的「只改朝向协议」对照。
- 第 2 步外参网与位置网 **各自归一化**：勿把 Week3 `norm_stats.pt` 喂给 Week2 dual。
- Week2 D5 外参 26.03° 是 40 序列子集；第 1/2 步 IMUPoser 为 167 序列；**第 3 步姿态默认 12 序列**（`haar/metrics_step3.json`，与 Week2 姿态下游对齐）。另有 **60 条分层子集**（`haar/n60/metrics_step3_subset.json`），只评 IMUPoser、与默认 12 条不是同一批样本。
- **现行级联无序列/段投票。** 每窗自己的槽与 \(\hat{R}_{SB}\)；第 3 步重叠后窗覆盖。README 前半 ±45° 表里的 Pred-seq 投票是历史口径。
- 第 3 步现行是 **2×3 六条件**（`gt_true` / `gt_hat1` / `gt_none` / `pred_true` / `pred_hat2` / `pred_none`）。级联主列是 **pred_hat2**。旧四列 None/Pred-seq/GT-slot/Oracle 与 7.21 / 7.47 / 9.07 cm **不要和新 2×3 混用**。
- 第 3 步需要官方 `checkpoints/weights.pth`。官方权只训过 `lw_rp_h`，主结论用该组合。
- `outputs/` 下 checkpoint / metrics JSON / 图视为可复现产物，默认不提交；以本 README 结果表为对外记录。
