# pos_cls + UWB — 位置分类接入每帧手表–手机距离

> 这是相对 Week3 第 1 步的**独立实验**，代码、数据、权重都在本目录。  
> **不要**写进、也不要覆盖 `experiments/week3_pos_rsb/README.md` 里 Haar / split 的数字和路径。  
> 旧 24 维 `best_joint_acc.pt` **不能** load 进本实验的 25 维网络。

第 1 步位置分类在未知 \(R_{BS}\) 下，手机左右袋一直比手表差，会拖垮 Joint。真机 Walking 里，表固定在左腕、手机换左右袋时，UWB 距离曲线差得很开（同侧约 0.2–0.7 m 且随步态振荡，对侧约 0.4–1.4 m）。本实验把**每帧手表–手机欧氏距离（米）**接到分类器输入上，希望把手机头拉起来。

## 设计思路

Week3 协议不变：

\[
R_{MS}=R_{MB}\,R_{BS},\quad a_M\text{ 不变},\quad R_{BS}\text{ 窗内恒定、对网络未知}
\]

\(R_{BS}\) 仍用 **split**：表 `wrist_spin`（前臂局部 X 满转 + 另两轴 ±15°），机 `pocket_flip`（\(\{I,R_x\pi,R_y\pi,R_z\pi\}\) + XYZ ±15°）。

UWB 是两点**世界坐标**的距离，拧的是朝向，**不改设备位置**，因此：

- 不乘 \(R_{BS}\)、不跟 yaw-align
- 只按当前样本的手表/口袋组合取对应两点
- 单位米，**不再除** `acc_scale=30`；和第 25 维一起进 `norm_stats` 做 z-score

### 仿距离用哪两个点

AMASS / IMUPoser 都没有真机 UWB。用与 `process_amass` 相同的 IMU 蒙皮顶点（`vi_mask` 前 4 个）：

| 槽 | 顶点 | 含义 |
|----|------|------|
| 0 LW | 1961 | 左手腕 |
| 1 RW | 5424 | 右手腕 |
| 2 LP | 876 | 左大腿（口袋） |
| 3 RP | 4362 | 右大腿（口袋） |

每段得到 `uwb4` \(\in\mathbb{R}^{T\times 4}\)，列顺序：

`LW+LP, LW+RP, RW+LP, RW+RP`

窗特征第 25 维 = 该窗标签对应的那一列。只蒙皮这 4 个点，不算 6890 全网格。

IMUPoser 的 `imuposer_full.pt` 没有 `joint`/顶点，用已存 `pose`+`tran` 做 FK（缺 `shape` 时用均值体型，与当初预处理一致）。

### 网络

仍是双头 BiLSTM，只把 `n_input` 24→**25**：

\[
[T,25]=\underbrace{\text{表 }a_M(3)+R_{MS}(9)+\text{机 }a_M(3)+R_{MS}(9)}_{24}\,\|\,\text{uwb\_m}
\]

训练时对 UWB 加 \(\mathcal{N}(0,0.03^2)\)（米），截断到 ≥0；验证 / IMUPoser 测评用干净仿距离。消融若开 `acc`/`ori`，UWB 仍接在最后一维（7 / 19）。`mask_ori` 只清朝向通道，保留 UWB。

第 2 步旋转头 **不加** UWB，仍吃 24 维 IMU；`cascade_pose.py` 里给位置头拼 UWB、给 dual 仍送 24 维。本次不重训第 2/3 步。

真机录制脚本这次没做：最后一维已经是米，以后把录到的距离直接拼上即可。

## 相对 Week3 的隔离

| | Week3 Haar / split | 本实验 |
|--|-------------------|--------|
| 路径 | `experiments/week3_pos_rsb/` | `experiments/week3_pos_rsb/pos_cls+uwb/` |
| 输入 | 24 维 | 25 维 |
| 配置 | `configs/{haar,split}.yaml` | `configs/split_uwb.yaml` |
| 数据/权重 | `outputs/{data,checkpoints,logs}/{haar,split}/` | `pos_cls+uwb/outputs/.../split_uwb/` |

未改 `haar.yaml`、`split.yaml`，也未改 Week3 的 `dataset/`、`train.py`、`eval.py`。

## 目录

```
experiments/week3_pos_rsb/pos_cls+uwb/
  README.md                 # 本文件
  configs/split_uwb.yaml
  dataset/
    uwb.py                  # 4 顶点蒙皮 + [T,4] 距离
    pos_dataset.py          # 在线注射 R_BS，拼第 25 维
    build_amass.py          # AMASS 索引 + amass_uwb.pt + 25 维 stats
    build_imuposer.py       # 与 imuposer_full.pt 对齐的 imuposer_uwb.pt
  models/pos_classifier.py
  train.py
  eval.py
  cascade_pose.py           # 位置头 25 维，旋转头 24 维
  outputs/{data,checkpoints,logs}/split_uwb/
```

造数仍是 **磁盘只存 index + sidecar，窗在线切**，不把 `[N,90,25]` 展开到磁盘。

## 使用步骤（仓库根目录）

```bash
conda activate mobileposer
cd /home/caolindong/projects/mobileposer
CFG=experiments/week3_pos_rsb/pos_cls+uwb/configs/split_uwb.yaml
```

### 1. 造 AMASS 训练/验证（索引 + 仿 UWB + 25 维归一化）

```bash
python experiments/week3_pos_rsb/pos_cls+uwb/dataset/build_amass.py --config $CFG
```

读 `data/processed/{CMU,ACCAD,BioMotionLab_NTroje}.pt` 的 `pose/shape/tran`，分块 FK。  
输出（均在 `outputs/data/split_uwb/`）：

- `amass_index.pt`
- `amass_uwb.pt`（与过滤后序列对齐的 `[T,4]` 列表，单位米）
- `norm_stats.pt`（25 维）

已有 `amass_uwb.pt`、只重算 stats 时加 `--skip-uwb`。

### 2. 造 IMUPoser 测试 sidecar

```bash
python experiments/week3_pos_rsb/pos_cls+uwb/dataset/build_imuposer.py --config $CFG
```

对 `imuposer_full.pt` **每一段**（未过滤下标）写 `imuposer_uwb.pt`。窗仍按 `test_stride` 在 `eval.py` 里切，**不**把 4 组合展开到磁盘。缺这个文件时 eval 会报「先跑 build_imuposer.py」。

### 3. 训练

```bash
python experiments/week3_pos_rsb/pos_cls+uwb/train.py --config $CFG
```

最优：`outputs/checkpoints/split_uwb/best_joint_acc.pt`  
日志：`outputs/logs/split_uwb/train_log.csv`  
有 `last.pt` 会续训。stats 维数与 `input_dim=25` 对不上会直接报错。

### 4. 第 1 步测评

```bash
python experiments/week3_pos_rsb/pos_cls+uwb/eval.py --config $CFG --no-ablation --device cuda:3
```

AMASS Val（4 组合混合）+ IMUPoser 四组合（`LW+LP / LW+RP / RW+LP / RW+RP`），协议与训练相同（在线 \(R_{BS}\) + 仿 UWB）。JSON 写在 `outputs/logs/split_uwb/`。

## 已测结果（2026-09-28）

**尚未跑完造数 / 训练 / 官方 eval**（`build_amass` 要对 CMU+ACCAD+BML 全量 FK，时间较长）。下面是接入后的冒烟，环境 `conda activate mobileposer`。

### 编译

`dataset/*.py`、`models/pos_classifier.py`、`train.py`、`eval.py`、`cascade_pose.py` 全部 `py_compile` 通过。

### 特征与网络

- `feat_dim_for_mode(full, use_uwb=True) = 25`（acc=7，ori=19）
- `make_rms_features(..., uwb)` 输出 `[T,25]`，最后一维等于传入的米制距离
- `mask_ori` 清掉朝向通道后 UWB 仍在
- `PosClassifier(n_input=25)` 前向得到两个 `[B,2]` 头
- `split_uwb.yaml`：`input_dim=25`，`use_uwb: true`，`uwb_noise_std_m: 0.03`，路径都在 `pos_cls+uwb/outputs/.../split_uwb/`

### 四顶点 FK vs 全网格（CMU 第 0 段前 12 帧）

只蒙皮 4 点与 `forward_kinematics(..., calc_mesh=True)` 再取同一 `vi_mask`：

| 项 | 值 |
|----|-----|
| 最大绝对误差 | \(2.38\times 10^{-7}\) m |
| 窗特征形状 | `[12, 25]` |
| 第 25 维 | 与 `uwb4` 中该组合列逐帧一致 |

该 12 帧四组合距离均值（米，顺序 LW+LP / LW+RP / RW+LP / RW+RP）：

`0.714, 0.756, 0.373, 0.203`

量级与真机 Walking 的「零点几米～一米出头」一致；具体哪侧更短取决于这段动作的手臂姿态，不能当成左右袋的全局先验。

### 还没测

全量 `build_amass.py` / `build_imuposer.py`、40 epoch 训练、AMASS Val / IMUPoser 四组合 Joint、以及真机 UWB 录制。训完后把 Watch / Phone / Joint 补进本表即可，**不要**填回 Week3 README。
