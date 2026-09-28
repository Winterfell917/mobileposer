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
    live.py                 # 真机 labels.pt → a_M / R_MS / 米制 UWB
    pos_dataset.py          # 在线注射 R_BS，拼第 25 维
    build_amass.py          # AMASS 索引 + amass_uwb.pt + 25 维 stats
    build_imuposer.py       # 与 imuposer_full.pt 对齐的 imuposer_uwb.pt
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

