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

真机数据现已接入：`data/raw/real_uwb/**/labels.pt` 的 v3 格式已经保存
模型坐标系下的 `acceleration=a_M`、`orientation=R_MS` 和米制 UWB，读取时不再重复
乘 `R_MI`，也不注入合成 `R_BS`。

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
  configs/real_uwb.yaml      # 真实 UWB：group 1/2 train，group 3 val
  configs/real_imu.yaml      # 真实 IMU-only 严格配对消融
  dataset/
    uwb.py                  # 4 顶点蒙皮 + [T,4] 距离
    live.py                 # 真机 labels.pt → a_M / R_MS / 米制 UWB
    pos_dataset.py          # 在线注射 R_BS，拼第 25 维
    build_amass.py          # AMASS 索引 + amass_uwb.pt + 25 维 stats
    build_imuposer.py       # 与 imuposer_full.pt 对齐的 imuposer_uwb.pt
    build_real_uwb.py       # 真实数据 clip split、有效窗索引、25 维 stats
    eval_labels/            # 真机 clips（不注入假 R_BS）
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

### 0. 用真实 UWB 数据训练（新数据）

原始目录结构为 `动作/佩戴组合/gXX_screen_{in,out}/labels.pt`。处理脚本按**整段录制**
切分，避免同一段的重叠窗口同时落到训练和验证：group 1/2 训练，group 3 验证。
窗长 90、stride 15；仅保留 90 帧内双设备 IMU 与至少一路 UWB 都有效的窗口。

```bash
REAL_CFG=experiments/week3_pos_rsb/pos_cls+uwb/configs/real_uwb.yaml

# 生成 real_uwb_index.pt、norm_stats.pt 和数据摘要
python experiments/week3_pos_rsb/pos_cls+uwb/dataset/build_real_uwb.py \
  --config $REAL_CFG

# 复用同一个训练入口；data.source=real_uwb 会自动选择真实数据加载器
python experiments/week3_pos_rsb/pos_cls+uwb/train.py \
  --config $REAL_CFG
```

产物分别写入 `outputs/data/real_uwb/`、`outputs/checkpoints/real_uwb/` 和
`outputs/logs/real_uwb/`，不会覆盖原 `split_uwb` 合成数据实验。若只想检查数据而
不写文件，可给 `build_real_uwb.py` 加 `--dry-run`。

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

### 5. 真机测评（`eval_labels`，不再注入 \(R_{BS}\)）

```bash
python experiments/week3_pos_rsb/pos_cls+uwb/eval.py --config $CFG \
  --split live --no-ablation --device cuda:3
```

读 `dataset/eval_labels/**/labels.pt`。真机已经带着未知安装，**不要**再右乘假 \(R_{BS}\)。

\[
a_M=R_{MI}\,R_{IS}\,a_S,\qquad R_{MS}=R_{MI}\,R_{IS}
\]

第 25 维用录到的手表–手机距离（米）：优先 iPhone 通道（更完整），缺测时用手表通道。窗长 90、stride 15，与 IMUPoser 相同；手表 IMU 或 UWB 缺连续 90 帧的窗丢掉。跳过 `_trial/`。JSON：`outputs/logs/split_uwb/metrics_live.json`（**不覆盖** `metrics_step1.json`）。

## 已测结果（2026-09-28）

环境 `conda activate mobileposer`，配置 `configs/split_uwb.yaml`，设备 `cuda:3`。对照是同一套 split \(R_{BS}\)（wrist_spin + pocket_flip）、**不加 UWB** 的 24 维网（`experiments/week3_pos_rsb/outputs/logs/split/`，`best_joint_acc` epoch 35）。本实验 IMUPoser 上的 UWB 仍是 **pose FK 仿距离**，不是真机测距。

### 冒烟（造数前）

- 源码 `py_compile` 通过；`PosClassifier(n_input=25)` 前向两个 `[B,2]` 头。
- CMU 第 0 段前 12 帧：4 顶点蒙皮 vs 全网格再取同一 `vi_mask`，最大误差 \(2.38\times 10^{-7}\) m；窗特征 `[12,25]`，第 25 维与对应组合列一致。
- 该 12 帧四组合均值（米，LW+LP / LW+RP / RW+LP / RW+RP）：`0.714, 0.756, 0.373, 0.203`。量级和真机 Walking 对得上，哪侧更短取决于这段手臂姿态，不能当全局先验。

### 造数

| 产物 | 规模 |
|------|------|
| AMASS 序列（CMU+ACCAD+BioMotionLab_NTroje） | 5387（val 序列 1077） |
| `amass_uwb.pt` | 与上面对齐，`[T,4]`，单位 m |
| 训练 / 验证窗 | 336412 / 79636 |
| `norm_stats.pt` | 25 维；UWB 通道 mean≈0.47 m，std≈0.21 m |
| IMUPoser FK | 167 段，`cuda:3`，约 1 s → `imuposer_uwb.pt` |

训练窗在线注射 \(R_{BS}\)，UWB 不随 \(R_{BS}\) 变。

### 训练

40 epoch，每 epoch 1315 batch，约 55 s。`train_log.csv` 与终端一致。

| | 值 |
|--|-----|
| 最优 | epoch **38**，`best_joint_acc.pt` |
| AMASS Val（训练过程） | watch 0.987 / phone 0.951 / **joint 0.9419** |
| epoch 1 | joint 0.879（phone 已 0.892，无 UWB 的 split 第 1 轮 phone 只有 0.777） |
| epoch 40 | joint 0.940，略低于 38 |

训练 loss 从 0.37 降到 0.028，val loss 约 epoch 9 最低（0.197）后回升到 0.29，有过拟合，但 joint 在 16 轮之后就在 0.936–0.942 之间抖，选 38 合理。

### 第 1 步测评（`eval.py --no-ablation`）

权重 epoch=38，`train_joint=0.9419`。IMUPoser 每组合 6003 窗、167 序列。

**窗级 vs Seq Joint**（`eval.py` 里 `metrics_from_pred` / `sequence_majority_vote`）：

- 每个样本是一个 90 帧窗。网络输出手表左右、手机左右，合成四类标签 \(c=2\,y_{\text{watch}}+y_{\text{phone}}\)（0–3 = LW+LP / LW+RP / RW+LP / RW+RP）。
- **Watch / Phone / Joint** 都是**按窗**平均：Watch = 手表头对的窗比例；Phone 同理；**Joint** = 同一窗里两头都对的比例（不是 Watch×Phone）。表里加粗的也是这个 Joint。
- **Seq Joint** 不是把窗 Joint 再平均一遍，而是**先按「一条序列 + 一种佩戴组合」把所有窗收成一桶，再多数投票**：
  1. 分桶：IMUPoser 为 `(seq, y_watch, y_phone)`（本表每个 combo 各 167 桶）；AMASS Val 同样按 `(seq, y_watch, y_phone)`（4 组合都在同一 split 里，共 3600 桶）。
  2. 桶内把每窗的 GT、预测都编成上述四类 \(c\)。
  3. GT 取该桶出现次数最多的 \(c_{\text{gt}}\)（本协议下一桶标签恒定，就是该组合本身）。
  4. 预测取该桶出现次数最多的 \(c_{\text{pred}}\)（票数并列时与 Week3 相同，依赖 `set` 顺序）。
  5. 该桶算对当且仅当 \(c_{\text{pred}}=c_{\text{gt}}\)。Seq Joint = 对的桶数 / 桶数。
- 因此 Seq Joint 回答的是「整段多数票能不能给出正确佩戴」，对个别窗的抖动不敏感。它可以**高于**窗级 Joint（多数窗对、少数窗错，投票仍对，如 RW+LP 0.894→0.928），也可以几乎贴着窗级（LW+RP 0.889 vs 0.892，说明错是整段系统性的，投票救不回来）。

| Split | Combo | Watch | Phone | Joint | Seq Joint |
|-------|-------|------:|------:|------:|----------:|
| AMASS Val | 4 组合混合 | 0.9867 | 0.9505 | **0.9419** | 0.9867 |
| IMUPoser | LW+LP | 0.9830 | 0.9479 | **0.9340** | 0.9820 |
| IMUPoser | LW+RP | 0.9820 | 0.8947 | **0.8887** | 0.8922 |
| IMUPoser | RW+LP | 0.9587 | 0.9170 | **0.8937** | 0.9281 |
| IMUPoser | RW+RP | 0.9768 | 0.9407 | **0.9259** | 0.9222 |

init_done（K=30 帧）：AMASS Val rate 0.925 / correct 0.979 / 中位 1.0 s；IMUPoser 四组合 rate 均为 1.0，correct 0.92–0.98，中位 1.0 s。

对照 **split、无 UWB**（同一注射协议）：

| Split | 无 UWB Joint | 有 UWB Joint | Δ Joint | 无 UWB Phone | 有 UWB Phone | Δ Phone |
|-------|-------------:|-------------:|--------:|-------------:|-------------:|--------:|
| AMASS Val | 0.915 | 0.942 | +0.027 | 0.930 | 0.951 | +0.021 |
| LW+LP | 0.835 | 0.934 | +0.099 | 0.874 | 0.948 | +0.074 |
| LW+RP | 0.684 | 0.889 | **+0.205** | 0.710 | 0.895 | +0.184 |
| RW+LP | 0.821 | 0.894 | +0.073 | 0.863 | 0.917 | +0.054 |
| RW+RP | 0.695 | 0.926 | **+0.231** | 0.723 | 0.941 | +0.217 |

手表本来就高（split 已 ~0.95），UWB 再抬 1–3 个点。手机才是原来拖垮 Joint 的头：尤其 **右袋**（LW+RP / RW+RP）phone 从 0.71 / 0.72 拉到 0.90 / 0.94。

### 分析

1. **UWB 对「左右袋」有效。** 无 UWB 时右袋几乎糊成左袋；距离把同侧/对侧、左右腿的几何差送进共享 LSTM，手机头明显好转，Joint 跟着涨。这和真机 Walking「表在左腕、左右袋距离曲线差得开」的动机一致。
2. **仍是仿 UWB，不是真机测距。** IMUPoser 测评用的是 GT pose 蒙皮顶点距离，噪声只有训练时的 3 cm 高斯，没有 NLOS、漏测、天线偏置。官方测试变好，**不能**直接当成真机 UWB 已经能用；下一步才是把录到的米制距离接到第 25 维。
3. **最差组合仍是 LW+RP。** phone 0.895，低于同侧 LW+LP 的 0.948。该组合里 phone 错几乎全是 RP→LP（632 / 6003）。动态大、双手离身的动作更差：ClappingFull joint 0.39、Boxing 0.58、startclapping 0.60、Hopping 0.66；Walking 仍有 0.95。腕–袋距离在剧烈上肢动作里变化大，左右袋的可分性会变弱。
4. **手表偶发变差。** RW+LP watch 0.959，低于另外三组合的 0.98。UWB 是相对量，表侧判错时距离会把机侧也带偏；双头仍共享编码器，不是两条独立网络。
5. **AMASS Val 已经很高**（joint 0.942），再涨主要看 IMUPoser / 真机。val loss 后半段上升，加 UWB 后几何信号很强，网络可能在记训练窗的距离模式；3 cm 噪声可能还不够模拟真机。

JSON：`outputs/logs/split_uwb/metrics_{val,test_*,summary,step1}.json`。不要把这些数填回 Week3 README。

## 真机测评（2026-09-28）

权重仍是 epoch 38 的 `best_joint_acc.pt`。数据：`dataset/eval_labels/`，跳过 `_trial`。手表**全部左腕**，手机左右袋各半；没有 RW 组合。`plan.json` 40 段里还缺 Standing 的两次 repeat=2，以及 Hopping 四段。

覆盖：34 段 × 约 20 s @ 30 Hz。可能窗 1190，因手表 IMU/UWB 空洞丢掉 213，**实评 977 窗 / 34 段**。手表通道空洞较重的段（Kicking 右袋 1、Standing 左袋 1、Clapping 右袋 1、Boxing 右袋 2）只剩 3–9 个窗。

| Split | Combo | n 窗 | Watch | Phone | Joint | Seq Joint |
|-------|-------|-----:|------:|------:|------:|----------:|
| Live | 混合（仅 LW） | 977 | 0.436 | 0.241 | **0.133** | 0.147 |
| Live | LW+LP | 499 | 0.363 | 0.341 | **0.184** | 0.235 |
| Live | LW+RP | 478 | 0.513 | 0.136 | **0.080** | 0.059 |

对照：同一权重在 IMUPoser **仿 UWB** 上 LW+LP Joint 0.934、LW+RP 0.889。真机测距接上之后，**没有**把官方测试上的涨幅搬过来。

Seq Joint 34 段里只对 5 段：JumpingJacks 左袋两次、Jogging 左袋 1、Boxing 左袋 2、Clapping 右袋 1（后者只有 7 窗，不稳）。Walking 四段窗级 Joint 0.00–0.14，投票全错。Waving 四段手表窗正确率全是 0。

按动作窗级 Joint：JumpingJacks 0.37、Jogging 0.28、Boxing 0.14、Clapping 0.12，其余 <0.08。

混淆（行=GT，列=Pred；真值只有 LW+*）：

- 手表：GT 全是左腕。426 窗预测左、551 窗预测右。不存在「随机二分类」，是系统性往右腕偏。
- 手机：左袋 170→LP / 329→RP；右袋 413→LP / 65→RP。右袋几乎被当成左袋。
- 四类：真 LW+LP 最常被预测成 **RW+RP**（240/499）；真 LW+RP 最常被预测成两个 LP 组合（207+206）。同侧短距离更像被读成「某一侧的同侧」，但手表左右先错，同侧就被映射到右腕+右袋。

### 真机分析

1. **这是真机模块距离，不是 pose FK。** 和 IMUPoser 表不能横着比「UWB 加了多少点」。官方测试变好，只说明干净仿距离有用。
2. **IMU 域差仍然在。** 真机 `a_S` 是 Apple userAcceleration（不含重力），再变到 \(a_M\)；训练 acc 来自 AMASS 蒙皮。\(R_{MS}=R_{MI}R_{IS}\) 也不再额外注射 split \(R_{BS}\)。LSTM 共享编码器时，朝向/加速度一偏，UWB 这一维救不回手表头；手表判成右腕后，同侧距离会被解释成 RW+RP。
3. **UWB 两条曲线在 Walking 上仍然分得开，但分类器没用上。** 同侧振荡约 0.2–0.7 m、对侧更宽更高，和录制图一致。网络却把右袋窗的 86% 判成左袋。可能是 z-score 后的距离模式和训练（mean≈0.47、std≈0.21、3 cm 噪声）对不上 NLOS/双边各报一次/hold 到 30 Hz。
4. **评测全集只有 LW。** 不能外推 RW。缺 Hopping、Standing 各少两段，对当前 Joint 结论影响小于域差。
5. **init_done 触发率 1.0、稳定正确率 0.03。** 多数票很快锁死在错误四类上，投票救不了。

下一步若要让真机 UWB 真起作用：先单独看「只输入第 25 维」能不能分左右袋；手表 IMU 缺测不要用 hold 硬评；或者把真机距离的噪声/偏置补进训练，而不是沿用 3 cm 高斯。

## 真实数据协议核查与固定验证入口（2026-10-19）

从仓库根目录运行：

```bash
python experiments/week3_pos_rsb/pos_cls+uwb/eval_real.py --audit-only
python experiments/week3_pos_rsb/pos_cls+uwb/eval_real.py --device cpu
python experiments/week3_pos_rsb/pos_cls+uwb/eval_real.py --split live \
  --live-dir experiments/week3_pos_rsb/pos_cls+uwb/dataset/eval_labels --device cpu
```

`val` 默认只读取 `real_uwb_index.pt` 中冻结的 group 3 片段和窗口，校验索引与现有原始数据一致；不会把整个 `data/raw/real_uwb` 当作验证集。输出 `protocol_audit_real_val.json` 与 `metrics_real_val.json`。外部旧录制集须显式指定 `--split live --live-dir`，输出单独命名，不混入 group 3。默认 `num_workers=0`，避免受限服务器的多进程套接字报错。

231 段 v3 数据审计：矩阵均接近 SO(3)（最大正交误差约 `1.55e-6`），手表/手机元信息的 `R_MI` 逐元素相同，保存值与离线重算的差异为 `0°`；30 Hz 网格正常；有效 UWB 样本最大保持时长 `0.4995 s`。元信息明确采用**手机标定得到的共同 `R_MI`**，不是两个设备独立标定；旧 34 段则逐设备保存 `R_MI`，34/34 段两设备矩阵不同。按列向量约定，旧格式从 `a_S`/`R_IS`/`R_MI` 计算 `a_M=R_MI R_IS a_S`、`R_MS=R_MI R_IS`；v3 已直接存 `a_M`/`R_MS`，加载器不能再乘一次 `R_MI`。真实佩戴不额外注入合成 `R_BS`。

同步的证据边界：v3 的 `quality.json` 报告手表/手机原始采样最大间隙分别不超过约 `0.022/0.010 s`，导出时共用 30 Hz 网格；手机时钟偏移由 UDP 中位数估计，手表继承手机偏移。**但 v3 `labels.pt` 没有逐帧原始 IMU 时间戳和原始 IMU 值，无法从当前导出独立证明残余跨设备延迟或物理坐标轴完全正确。**旧 `eval_labels` 的绝对 IMU/UWB 时间戳为 float32，在 Unix 秒量级已失去亚秒精度，不能用来验证其同步误差；入口对此只警告、不伪造精确结论。验证权重仍由 group 3 选出，所以结果不是最终独立测试。

## 真实数据 IMU-only 严格配对消融（2026-10-19）

### 目的与口径

为区分「换成真实数据训练」和「加入 UWB」各自的贡献，在同一批真实数据上新训一套
IMU-only 模型。对照配置为 `configs/real_imu.yaml`，与 `configs/real_uwb.yaml`
保持以下条件一致：

- group 1/2 训练，group 3 验证；按完整 clip 分割，不泄漏重叠窗；
- 90 帧窗、stride 15，train/val 分别 4,975 / 2,535 窗；
- BiLSTM hidden 128、2 层、双向、dropout 0.3；
- batch 128、AdamW lr `1e-3`、weight decay `1e-4`、60 epoch、seed 42；
- 保留同一套有效窗筛选，但 IMU-only 不将 UWB 数值输入网络。

两实验的 train/val 索引逐元素相同，IMU 前 24 维的归一化均值和标准差最大差异均为
0。因此这是同一数据、同一网络与训练设置下，只去掉第 25 维 UWB 的严格配对消融。

### 总体结果

IMU-only 最优 checkpoint 为 epoch 31；IMU+UWB 最优 checkpoint 为 epoch 55。下表均在
group 3 的 2,535 个验证窗 / 78 条有效序列上评估。

| 模型 | 训练域 | Watch | Phone | Joint | 序列 Joint |
|------|--------|------:|------:|------:|-----------:|
| 旧 24 维 IMU 模型 | 合成 AMASS | 22.56% | 67.89% | **14.60%** | 15.38% |
| 新 IMU-only | 真实 group 1/2 | 91.28% | 84.58% | **78.70%** | 78.21% |
| 新 IMU+UWB | 真实 group 1/2 | 95.58% | 90.10% | **88.05%** | 91.03% |
| UWB 对严格配对基线的变化 | — | **+4.30 pt** | **+5.52 pt** | **+9.35 pt** | **+12.82 pt** |

真实数据训练本身就将 Joint 从 14.60% 抬到 78.70%，说明旧合成模型的首要问题是
合成到真实的 IMU 域差。在此基础上加入真实 UWB，窗级 Joint 再提升 9.35 个百分点，
序列多数投票提升 12.82 个百分点。

### 四种佩戴组合

| 组合 | n 窗 | IMU-only Joint | IMU+UWB Joint | 变化 |
|------|-----:|---------------:|---------------:|-----:|
| LW+LP | 612 | 77.78% | 87.58% | **+9.80 pt** |
| LW+RP | 680 | 90.29% | 94.26% | **+3.97 pt** |
| RW+LP | 590 | 83.22% | 80.68% | **-2.54 pt** |
| RW+RP | 653 | 63.40% | 88.67% | **+25.27 pt** |

UWB 对 RW+RP 的改善最明显，Joint 提升 25.27 个百分点；这是 IMU-only 中最弱的组合，
说明表–机距离对同侧右手+右袋的判别很有帮助。RW+LP 则下降 2.54 个百分点，表明 UWB
的收益不是对所有组合一致，后续需要多 seed 复验这一小幅负增益。

### 混淆矩阵与配对错误迁移（2026-10-21）

为检验 UWB 是否按预期修正错误，进一步对同一批 2,535 个验证窗逐窗比较 IMU-only
与 IMU+UWB。四分类顺序均为 `LW+LP / LW+RP / RW+LP / RW+RP`，混淆矩阵行为真实
类别、列为预测类别：

```text
IMU-only                         IMU+UWB
[[476,   5,  85,  46],          [[536,  25,  10,  41],
 [ 58, 614,   0,   8],           [ 39, 641,   0,   0],
 [  1,  20, 491,  78],           [  7,  10, 476,  97],
 [  6,  55, 178, 414]]           [  9,  35,  30, 579]]
```

将错误按两个分类头拆成「仅手机错」「仅手表错」「手表和手机同时完整镜像」后：

| 结果类型 | IMU-only | IMU+UWB | 数量变化 |
|----------|---------:|--------:|---------:|
| 两个设备均正确 | 1,995 | 2,232 | +237 |
| 仅手机位置错误 | 319 | 191 | **-128** |
| 仅手表位置错误 | 149 | 52 | **-97** |
| 完整镜像错误 | 72 | 60 | -12 |
| 全部错误 | 540 | 303 | -237 |

仅看两张混淆矩阵只能得到净变化；逐窗配对后，错误状态迁移如下。行是 IMU-only 的
状态，列是加入 UWB 后的状态：

| IMU-only → IMU+UWB | 正确 | 仅手机错 | 仅手表错 | 完整镜像错 |
|---------------------|-----:|-----------:|-----------:|-------------:|
| 正确 | 1,915 | 49 | 22 | 9 |
| 仅手机错 | **198** | 119 | 0 | 2 |
| 仅手表错 | **108** | 0 | 30 | 11 |
| 完整镜像错 | **11** | 23 | 0 | 38 |

因此，IMU-only 的 319 个仅手机错误中有 198 个被 UWB 完全修正，修正率为 **62.1%**；
149 个仅手表错误中有 108 个被修正，修正率为 **72.5%**；72 个完整镜像错误中只有
11 个被修正，修正率为 **15.3%**。这与 UWB 提供表–机相对距离约束的预期一致：它
明显改善单设备错误，但对两台设备同时左右镜像的情况帮助有限。原本正确的 1,995 个
窗口中也有 80 个在加入 UWB 后变错，所以 UWB 并非只产生修正。

完整镜像错误的绝对数量由 72 降到 60，但其占全部错误的比例从 `72/540=13.33%`
升至 `60/303=19.80%`。准确表述应为「镜像错误小幅减少，但其他错误下降得更多，
因此镜像成为剩余错误中更大的部分」，不能表述成镜像错误数量增加。

RW+LP 的负增益也不是由完整镜像错误增加导致。该类 590 个窗口中，UWB 修正了 27 个
原有错误，却使 42 个原本正确的窗口变错，净减少 15 个正确窗口，即 `-2.54 pt`。
这 42 个回退窗口中，36 个被判成 RW+RP（仅手机侧由左袋翻成右袋），6 个被判成
LW+LP（仅手表侧错误），没有一个被判成完整镜像 LW+RP。RW+LP 原有的 20 个完整
镜像错误中，10 个仍为完整镜像，另外 10 个转为仅手机错误，没有被完全修正。下一步
应定位这 36 个 `RW+LP → RW+RP` 回退窗口对应的 clip、动作、手机朝向和 UWB 距离
分布，而不是先把该组合的下降归因于镜像混淆。

验证集四类录制段数为 `19/20/19/20`，有效窗口数为 `612/680/590/653`。四类录制段
基本均衡，但有效窗口数并不完全相同；后续汇报同时给出 clip 数和有效窗口数。

### 多随机种子复验（2026-10-22）

在相同数据划分、窗口、归一化、网络结构和训练超参数下，补充 seed 43、44，并与原
seed 42 组成三组严格配对实验。每个 seed 都分别从头训练 IMU-only 与 IMU+UWB 60
个 epoch；下表使用各自按 group 3 验证窗级 Joint 选择的最佳 checkpoint。

| Seed | IMU 最佳 epoch | IMU Joint | UWB 最佳 epoch | UWB Joint | 配对变化 | IMU Seq Joint | UWB Seq Joint | Seq 变化 |
|-----:|---------------:|----------:|---------------:|----------:|---------:|--------------:|--------------:|---------:|
| 42 | 31 | 78.70% | 55 | 88.05% | **+9.35 pt** | 78.21% | 91.03% | +12.82 pt |
| 43 | 13 | 77.95% | 44 | 88.17% | **+10.22 pt** | 79.49% | 89.74% | +10.26 pt |
| 44 | 25 | 79.17% | 6 | 84.81% | **+5.64 pt** | 79.49% | 88.46% | +8.97 pt |

三 seed 均值与样本标准差（`mean ± sample SD`）：

| 指标 | IMU-only | IMU+UWB | 配对变化 |
|------|---------:|--------:|---------:|
| Watch | 92.75 ± 1.29% | 94.53 ± 0.91% | +1.78 ± 2.19 pt |
| Phone | 83.20 ± 1.38% | 90.65 ± 1.17% | **+7.46 ± 2.43 pt** |
| Joint | 78.61 ± 0.62% | 87.01 ± 1.90% | **+8.40 ± 2.43 pt** |
| Seq Joint | 79.06 ± 0.74% | 89.74 ± 1.28% | **+10.68 ± 1.96 pt** |

三次配对中 UWB 的总体 Joint 变化都为正，说明在当前固定划分上，“加入 UWB 有帮助”
的方向对这三个 seed 稳定；但提升幅度为 `5.64–10.22 pt`，原 seed 42 的 `+9.35 pt`
不能当作固定收益。Phone 的平均提升明显大于 Watch，仍支持距离信息主要改善手机位置头。

各佩戴组合的 UWB Joint 变化如下：

| 组合 | seed 42 | seed 43 | seed 44 | 均值 ± 样本标准差 |
|------|--------:|--------:|--------:|------------------:|
| LW+LP | +9.80 pt | +9.64 pt | +1.80 pt | +7.08 ± 4.58 pt |
| LW+RP | +3.97 pt | -2.65 pt | +6.47 pt | +2.60 ± 4.71 pt |
| RW+LP | **-2.54 pt** | **+16.10 pt** | **+9.49 pt** | +7.68 ± 9.45 pt |
| RW+RP | +25.27 pt | +18.84 pt | +4.90 pt | +16.33 ± 10.41 pt |

因此，RW+LP 的 `-2.54 pt` 没有跨 seed 重复，当前不能把它解释为 UWB 对该组合稳定
有害；组合级结果对训练随机性很敏感。RW+RP 三个 seed 都提升，但幅度也有较大差异。

错误类型的绝对数量同样按 seed 分开报告：

| Seed | 仅手机错 IMU→UWB | 仅手表错 IMU→UWB | 完整镜像错 IMU→UWB | 全部错误被完全修正 / 原正确变错 |
|-----:|------------------:|------------------:|--------------------:|---------------------------------:|
| 42 | 319→191 | 149→52 | 72→60 | 317 / 80 |
| 43 | 389→146 | 98→97 | 72→57 | 308 / 49 |
| 44 | 368→235 | 102→128 | 58→22 | 245 / 102 |

仅手机错误在三个 seed 中都明显减少；仅手表错误的净变化不稳定，seed 44 反而增加。
从逐窗配对看，IMU-only 错误被 UWB **完全修正**的比例分别为：仅手机错
`62.1% / 61.7% / 57.3%`，仅手表错 `72.5% / 61.2% / 31.4%`，完整镜像错只有
`15.3% / 11.1% / 3.4%`。完整镜像在三个 seed 中始终最难被真正修正；错误类型之间
的转换不能等同于预测正确。

若要分别回答“手机头/手表头在加入 UWB 后有多少错变对、多少对变错”，应把联合四状态
按单个分类头折叠为配对的 2×2 迁移。下表中的修正率以该头在 IMU-only 下的错误窗口数
为分母，回退率以该头在 IMU-only 下的正确窗口数为分母；净收益为“错→对”减去
“对→错”。

| 分类头 | Seed | 错→对（修正率） | 对→错（回退率） | 净增加正确窗口 | 准确率净变化 |
|--------|-----:|----------------:|----------------:|---------------:|-------------:|
| 手机 | 42 | 209 / 391（53.5%） | 69 / 2144（3.2%） | **+140** | +5.52 pt |
| 手机 | 43 | 294 / 461（63.8%） | 36 / 2074（1.7%） | **+258** | +10.18 pt |
| 手机 | 44 | 237 / 426（55.6%） | 68 / 2109（3.2%） | **+169** | +6.67 pt |
| 手表 | 42 | 142 / 221（64.3%） | 33 / 2314（1.4%） | **+109** | +4.30 pt |
| 手表 | 43 | 81 / 170（47.6%） | 65 / 2365（2.7%） | **+16** | +0.63 pt |
| 手表 | 44 | 57 / 160（35.6%） | 47 / 2375（2.0%） | **+10** | +0.39 pt |

![加入 UWB 后手机头和手表头的逐窗配对翻转](outputs/logs/multiseed_real/head_flip_transitions.png)

该图用向上的绿色柱表示“错→对”，向下的红色柱表示“对→错”，黑色菱形表示净收益。
手机头三个 seed 的净收益均较大；手表头虽然三个 seed 的净收益仍为正，但从 `+109`
降到 `+16/+10`，效果明显不稳定。seed 44 的“仅手表错”由 `102→128`，与手表头净
增加 10 个正确窗口并不矛盾：“仅手表错”只是联合错误的一种；手表头总错误还包括完整
镜像错，二者之和实际由 `102+58=160` 降至 `128+22=150`。

为判断回退是否发生在同一验证样本，按相对 clip 路径和窗口起始帧对齐三个 seed 的
group 3 共 2535 个验证窗，使用与正式评估一致的 GPU 推理。联合预测“IMU 对→UWB 错”
分别有 `80/49/102` 个窗口；其中 210 个窗口只在一个 seed 回退，9 个窗口在两个 seed
回退，仅 1 个窗口在三个 seed 都回退。至少两个 seed 回退的 10 个窗口只属于 4 条 clip：

| 录制片段 | 重复回退窗口起始帧 | 数量 | 观察 |
|----------|--------------------|-----:|------|
| `Jogging/rw_lp/g03_screen_out` | 180、195、210、225 | 4 | seed 42、44 均为 `RW+LP→RW+RP`；180 帧窗口三个 seed 都回退 |
| `Clapping/lw_lp/g03_screen_out` | 255、270 | 2 | seed 43、44 均为 `LW+LP→RW+LP` |
| `Kicking/lw_lp/g03_screen_in` | 120、135 | 2 | seed 43、44 回退；seed 42 在这两窗反而被 UWB 修正 |
| `Sitting/lw_rp/g03_screen_in` | 75、90 | 2 | seed 42、43 均为 `LW+RP→LW+LP` |

相邻窗口长 90 帧、步长 15 帧，重叠较多；表中 4 个 Jogging 窗口应理解为同一片段的
一段连续易错区间，不能当作 4 次独立事件。特别针对 seed 42 的 36 个
`RW+LP→RW+RP` 回退，seed 43 只有 3 个、seed 44 有 12 个同类回退；与 seed 42
在**同一窗口**重复的只有 Jogging 片段的上述 4 个窗口（其中 1 个三 seed 重复）。
这支持“36 窗整体并非稳定重现”，同时保留了一个值得优先检查的重复案例。
逐窗结果：`outputs/logs/multiseed_real/regression_overlap/{summary.json,all_windows.csv,repeated_joint_windows.csv}`。

这组实验只量化固定 group 3 划分下的优化随机性。三个 seed 的最佳 epoch 差异较大，
且同一验证集同时用于 checkpoint 选择和结果报告，因此 `87.01 ± 1.90%` 仍不是独立
测试结论，也不能回答跨会话或跨人员泛化。完整产物：

- `outputs/logs/multiseed_real/multiseed_summary.json`：逐 seed 指标、四组合变化和配对错误迁移；
- `outputs/logs/multiseed_real/multiseed_runs.csv`：每个训练运行的平铺指标；
- `outputs/logs/multiseed_real/multiseed_summary.{png,svg}`：总体、组合和错误类型汇总图；
- `outputs/logs/multiseed_real/head_flip_transitions.{csv,png,svg}`：手机头/手表头的错对翻转；
- `configs/real_{imu,uwb}_seed{43,44}.yaml`：新增实验配置。

### 录制组留一交叉验证（2026-10-22）

为检验原来 group 3 验证的 `+9.35 pt` 是否依赖该次录制，把三个录制组依次作为验证组。
每折用其余两组训练，IMU-only 与 IMU+UWB 使用相同完整片段和有效窗口；固定训练
seed 42、模型和超参数，各训练 60 epoch。group 1、2 折重新建立独立的窗口索引与仅由
训练组计算的归一化统计；group 3 折复用原始 seed 42 结果。验证窗口不进入训练或归一化。

| 验证组 | 训练组 | 验证片段/窗口 | IMU 最佳 epoch / Joint | UWB 最佳 epoch / Joint | UWB−IMU Joint | 序列 Joint IMU→UWB |
|-------:|--------|---------------:|-----------------------:|-----------------------:|--------------:|---------------------:|
| 1 | 2+3 | 77 / 2508 | 27 / 84.37% | 34 / 91.03% | **+6.66 pt** | 88.16→90.79%（+2.63 pt） |
| 2 | 1+3 | 75 / 2467 | 38 / 90.80% | 52 / 95.10% | **+4.30 pt** | 93.33→96.00%（+2.67 pt） |
| 3 | 1+2 | 78 / 2535 | 31 / 78.70% | 55 / 88.05% | **+9.35 pt** | 78.21→91.03%（+12.82 pt） |

![三折录制组交叉验证的 Joint 与 UWB 增益](outputs/logs/group_cv_real/group_cv_joint.png)

三折窗级 Joint 的配对提升均为正，均值 `+6.77 ± 2.53 pt`（样本标准差），范围
`+4.30～+9.35 pt`。因此原来的提升方向不只在 group 3 成立；但 `+9.35 pt` 是三折
中最大的一次，不宜作为固定收益。group 2 的 IMU 基线已经达到 `90.80%`，group 3
只有 `78.70%`，说明不同录制组的难度或录制条件确有明显差异。序列投票收益的变化更大
（`+2.63/+2.67/+12.82 pt`），也不能只报告原 group 3 的序列提升。三折均由同一人、
同一套设备录制；每折又使用本折验证集挑选最佳 checkpoint，因此这里只排查录制组划分
的敏感性，不能当作独立测试或跨人员泛化证据。231 条录制片段只有三个组，三折不是三个
独立受试者实验。

各折配置为 `configs/real_{imu,uwb}_cv_g{1,2}.yaml`；新折的权重、训练日志和评估文件
分别保存在同名的 `outputs/checkpoints/` 与 `outputs/logs/` 目录。逐折机器可读结果在
`outputs/logs/group_cv_real/group_cv_summary.json`、`group_cv_runs.csv`，图有 PNG/SVG。

### p02 独立受试者测试（2026-10-26）

旧 `eval_p02` 派生数据及对应 `p02_external` 结果已按要求移入系统回收站；本节仅记录
`data/raw/real_uwb/p02/test_p02/` 的新测试。新测试共有 88 条有效录制，四种腕袋组合
分别为 24、19、22、23 条；90 帧、步长 15 得到 2,959 个双 IMU+UWB 完整窗口，
全部 88 条均有可评估窗口。三个 seed 的 IMU-only / IMU+UWB 使用原训练者的同一批
checkpoint 和各自训练归一化统计，p02 不参与训练或选权重；比较在同一批窗口上进行。

| Seed | IMU-only Joint | IMU+UWB Joint | UWB 增益 | UWB 序列 Joint |
|-----:|---------------:|--------------:|---------:|---------------:|
| 42 | 35.52% | 48.23% | +12.71 pt | 48.86% |
| 43 | 25.82% | 46.57% | +20.75 pt | 45.45% |
| 44 | 32.34% | 42.38% | +10.04 pt | 39.77% |

平均窗级增益 `+14.50 pt`，但 UWB 模型跨人 Joint 仍只有 `42.38%–48.23%`。
seed 42 的手表/手机准确率为 82.90%/58.87%，四组合 Joint 分别为
`LW+LP 35.47%`、`LW+RP 50.08%`、`RW+LP 31.95%`、`RW+RP 75.58%`；
误差主要集中于左袋被预测为右袋。完整分析见
`outputs/logs/p02_test/p02_test_report.md`，逐 seed、动作、朝向、片段、混淆矩阵及
协议审计见同目录 JSON。可从仓库根目录复现：
`python experiments/week3_pos_rsb/pos_cls+uwb/eval_p02_external.py --device cpu`。

同窗错误类型统计已加入详细报告和 `summary.json` 的 `error_analysis`：三个 seed 加 UWB
后“只错手表”从 `521/662/416` 窗降为 `315/302/320`，而“两个都错”从
`344/375/436` 降为 `191/244/189`；“只错手机”则为
`1043→1026 / 1158→1035 / 1150→1196`，仍是主要残余错误。

为追踪具体修复和退化，新增 `outputs/logs/p02_test/recovery_regression_report.md`：
以原错窗为分母，三 seed 完全修复率为 `33.39% / 39.18% / 27.67%`；以原正确窗为分母，
退化率为 `24.83% / 32.20% / 26.85%`。报告提供两组条件比例柱图、逐行归一化转移热图，
以及 `regression_windows.csv`（具体退化窗及时间）、`regression_intervals.csv`
（连续退化窗覆盖区间）、`clip_recovery_regression.csv`（逐片段净收益）。
评估脚本会保存全部逐窗预测，之后可运行 `analyze_p02_transitions.py` 单独重生成分析图表。

### 原受试者 group 3 动作级 Joint 对比

| 动作 | IMU-only | IMU+UWB | 变化 |
|------|---------:|--------:|-----:|
| ArmCrossing | 95.16% | 95.16% | +0.00 pt |
| Boxing | 85.33% | 97.30% | +11.97 pt |
| Clapping | 66.18% | 84.56% | +18.38 pt |
| Jogging | 97.06% | 97.48% | +0.42 pt |
| JumpingJacks | 84.56% | 97.43% | +12.87 pt |
| Kicking | 63.24% | 81.62% | +18.38 pt |
| Sitting | 63.67% | 85.16% | +21.49 pt |
| Standing | 85.71% | 77.73% | -7.98 pt |
| Walking | 86.67% | 85.19% | -1.48 pt |
| Waving | 67.28% | 81.25% | +13.97 pt |

UWB 在 Sitting、Kicking、Clapping、Waving 和 JumpingJacks 上收益最大；Standing 和 Walking
没有收益。这说明网络使用的不只是静态距离阈值，其效果会受动作中表–机距离轨迹影响。

### 训练现象与结论

IMU-only 在 epoch 9 已达到 77.24% Joint，epoch 31 达到最优 78.70%。到 epoch 60，训练损失已降到
`0.000041`，验证损失却从 epoch 1 的 1.10 升到 2.25，后期准确率基本不再提升，存在明显过拟合。

本次单 seed 严格配对实验支持两个结论：

1. **真实 IMU 适配是主要改善来源**：合成训练的 14.60% Joint 在真实数据重训后达到 78.70%。
2. **UWB 在真实 IMU 基线上仍有独立价值**：Joint 从 78.70% 到 88.05%，序列 Joint 从 78.21% 到 91.03%，但收益集中于部分组合和动作。

产物：

- 配置：`configs/real_imu.yaml`
- 最优权重：`outputs/checkpoints/real_imu/best_joint_acc.pt`（epoch 31）
- 训练日志：`outputs/logs/real_imu/train_log.csv`
- 索引与 24 维归一化：`outputs/data/real_imu/`

   