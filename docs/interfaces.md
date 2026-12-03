# 接口与数据契约

本文件记录模块间必须稳定的语义。张量形状相同不代表协议相同；坐标系、单位、顺序、
有效掩码和归一化来源也属于接口。

项目位置范围统一为：**手表左/右手腕；手机左/右手或左/右大腿口袋**，共八组合。
本文件同时记录新八组合契约与已实现的旧四组合接口；未特别说明的现有 CLI、
`labels.pt` v3 和 `PosClassifier` 均仍属于旧口袋实现。
机器可读契约在 [数据登记表](../registry/datasets/real_uwb.yaml) 的 `placement_protocols`，
决策见 [ADR 0003](adr/0003-eight-placement-contract.md)。

## 稳定命令行入口

| 功能 | 模块入口 |
|---|---|
| 真实/合成位置分类训练 | `python -m mobileposer_research.position.train` |
| 固定真实划分评估 | `python -m mobileposer_research.position.evaluate_real` |
| p02 独立测试 | `python -m mobileposer_research.position.evaluate_p02` |
| 合成/历史协议评估 | `python -m mobileposer_research.position.evaluate` |
| 构建真实索引 | `python -m mobileposer_research.position.data.build_real_uwb` |
| 多 seed 汇总 | `python -m mobileposer_research.position.analysis.multiseed` |
| 构建冻结 yaw 评测视图 | `python -m mobileposer_research.position.data.heading_eval_views` |
| 评估冻结 yaw 视图 | `python -m mobileposer_research.position.analysis.evaluate_heading_eval_views` |

`experiments/week3_pos_rsb/pos_cls+uwb/` 下的同名脚本是兼容包装器，不应再承载新实现。
`evaluate_real` 可用 `--output-dir` 为不同外部测试指定独立结果目录。

## 原始真实片段

一个片段目录由 `labels.pt`、`meta.json`、`quality.json` 共同定义，不能拆开移动。

### `labels.pt` schema v3（已实现的旧口袋协议）

| 字段 | 类型/形状 | 语义 |
|---|---|---|
| `devices` | `['apple_watch','iphone']` | 后续设备维顺序 |
| `model_slots` | `[2]`，整数 | 手表 0/1，手机 2/3 |
| `orientation` | `[T,2,3,3] float32` | `R_MS`，传感器向量到模型坐标 |
| `acceleration` | `[T,2,3] float32` | `a_M`，m/s² |
| `motion_valid` | `[T,2] bool` | 两设备运动数据新鲜度 |
| `grid_time_s` | `[T]` | 正式动作窗口内的公共时间网格 |
| `uwb_distance_m` | `[T,2] float32` | 两来源最新 UWB 距离，米 |
| `uwb_timestamp_s` | `[T,2] float64` | hold 后样本时间戳 |
| `uwb_valid` | `[T,2] bool` | UWB 年龄不超过协议阈值 |
| `fps` | 标量 | 当前要求 30 Hz |

`meta.json` 保存动作、佩戴组合、group、屏幕朝向、坐标约定和校准来源；
`quality.json` 保存会话 ID、时间偏移、采样率、最大间隔和校准质量。

## 标签与槽位

### 项目目标：`watch_wrist_phone_hand_pocket_v2`（八组合契约）

| 设备 | 位置键 | 缩写／路径键 | 分类标签 |
|---|---|---|---:|
| 手表 | `left_wrist` | LW／`lw` | `y_watch=0` |
| 手表 | `right_wrist` | RW／`rw` | `y_watch=1` |
| 手机 | `left_thigh_pocket` | LP／`lp` | `y_phone=0` |
| 手机 | `right_thigh_pocket` | RP／`rp` | `y_phone=1` |
| 手机 | `left_hand` | LH／`lh` | `y_phone=2` |
| 手机 | `right_hand` | RH／`rh` | `y_phone=3` |

手机保留旧口袋标签 0/1，新增手持标签 2/3。这里的整数是**各自设备分类标签**，
不是 MobilePoser 骨骼槽位。手机 LH/RH 指手持，不得记作 LW/RW；手表始终在手腕。

联合编码为 `4*y_watch + y_phone`，固定顺序为：

| 联合标签 | 展示名 | 片段佩戴键 |
|---:|---|---|
| 0 | LW+LP | `lw_lp` |
| 1 | LW+RP | `lw_rp` |
| 2 | LW+LH | `lw_lh` |
| 3 | LW+RH | `lw_rh` |
| 4 | RW+LP | `rw_lp` |
| 5 | RW+RP | `rw_rp` |
| 6 | RW+LH | `rw_lh` |
| 7 | RW+RH | `rw_rh` |

这八项是 2×4 的完整笛卡尔积，不是 12 项；`lw_lh`、`rw_rh` 等同侧组合合法。
同异侧只比较物理左右：手机标签 0/2 为左、1/3 为右，不能把四类 `y_phone`
直接与 `y_watch` 做 XOR 后当成手机类别。左右侧正确也不代表手持／口袋类别正确。

新八组合导出和缓存的契约要求声明 `placement_protocol`，并明确每设备的
`watch_placement`、`phone_placement`，同时记录类序和特征版本。它们是下一版导入器
必须实现的字段；**本次没有将现有 v3 读取器升级为八组合读取器**。
缺少协议字段的现有四组合记录按旧契约解释；新八组合记录不得省略协议身份。

### 已实现：`watch_wrist_phone_pocket_v1`（四组合口袋协议）

| 槽位 | 整数 | 二分类标签 |
|---|---:|---:|
| LW 左腕 | 0 | `y_watch=0` |
| RW 右腕 | 1 | `y_watch=1` |
| LP 左袋 | 2 | `y_phone=0` |
| RP 右袋 | 3 | `y_phone=1` |

四类联合顺序固定为 `LW+LP, LW+RP, RW+LP, RW+RP`，联合类别编码为
`2*y_watch + y_phone`。错误状态编码为：0 正确、1 只错手机、2 只错手表、3 两者都错。

旧联合标签 2/3（RW+LP/RW+RP）在新联合编码中为 4/5；不得直接混合旧新联合整数。
旧数据、已有缓存和 checkpoint 不原地迁移；需要使用旧片段构建八类实验时，必须明确
记录源协议和转换后的新缓存版本，且缺失手持样本不能宣称已覆盖八组合。

### 身体槽位与错误类型的边界

- `devices=['apple_watch','iphone']` 的设备维始终分开保存，同侧也不能覆盖另一设备。
- 现有 `model_slots` 0/1/2/3 是旧腕／腿槽位，不要为 LH/RH 随意新增骨骼槽位整数。
  手持手机是否以腕部近似、如何处理同侧两设备落入同一模型槽位，要在后续动捕适配器
  中显式决定并验证；八类位置约定本身不保证已有动捕模型支持全部组合。
- 八组合仍可统计全对／仅手机错／仅手表错／两者都错，但**两者都错不再等于镜像错**。
  完整镜像要求手表左右交换，同时手机 LP↔RP 或 LH↔RH；口袋↔手持另算位置类型错误。

## 特征契约

完整 IMU 特征顺序：

```text
[W_acc(3), W_R_MS row-major(9), P_acc(3), P_R_MS row-major(9)]
```

加速度先除以 `acc_scale=30.0`；UWB 以米为单位作为最后一个标量通道：

```text
IMU-only: [B,T,24]
IMU+UWB:  [B,T,25]
acc-only: [B,T,6]  或加 UWB 后 [B,T,7]
ori-only: [B,T,18] 或加 UWB 后 [B,T,19]
```

归一化使用训练窗口统计的逐通道 `(x-mean)/std`。IMU-only 与 IMU+UWB 必须引用与自身
输入维度匹配的 `norm_stats.pt`。

可选 `data.heading_aug: uniform_yaw` 是单独的数据处理版本：仅在真实 p01 训练窗口读取时，
对两台设备全部帧的 `a_M` 和 `R_MS` 左乘同一个绕模型 Y 轴的随机旋转；UWB 和标签不变。
验证与外部测试不旋转。该版本的 `norm_stats.pt` 只用训练窗口的均匀 yaw 分布一、二阶矩，
不能与无增强版本互换。缓存保留原窗口索引；增强窗口不作为独立录制存盘。

`real_uwb_uniform_yaw_eval_views_v1.yaml` 单独定义评测派生视图：group 3 和 p02 的固定
原窗口各有 5 组 seed 42–46 的逐窗口角度，存于各自 `data/processed/position/<dataset_id>/view_index.pt`
及 `manifest.json`。`view_index.pt` 内为 `clip_dirs`、`index[N,2]`、
`angles_rad[5,N]` 和 `manifest`；该缓存不含新训练统计或预生成特征。评测结果写入
训练 run 下对应 `evaluations/<dataset_id>/`，跨 checkpoint 比较写入 `analyses/`。
原始 group 3 与 p02 指标和数据路径不变；派生视图只用于冻结模型的数学扰动诊断。

## `PosClassifier`

```python
model = PosClassifier(
    n_input=25,
    n_hidden=128,
    n_lstm_layers=2,
    bidirectional=True,
    dropout=0.3,
)
watch_logits, phone_logits = model(x)
```

现有旧口袋模型输入 `[B,T,C]`，输出两个 `[B,2]` logits。内部为线性投影→ReLU/Dropout→BiLSTM→
时间均值→两个线性头。当前模型不接收日期、受试者 ID、身高或动作标签。

八组合若沿用双头结构，输出契约须为手表 `[B,2]`、手机 `[B,4]`，联合混淆矩阵为
8×8。这是待实现的新版本，不是本例模型已支持的参数；现有手机头权重不能直接当作
四分类头加载。输入的设备数及 IMU+UWB 25 维特征约定不因位置类别扩展自动改变。

## 数据集对象

`LiveRmsPosDataset.__getitem__` 返回：

```text
(x[T,C], y_watch scalar int64, y_phone scalar int64)
```

`real_uwb_index.pt` 的 `train_index/val_index` 均为 `[N,2] int64`，每行为
`[clip_index,start_frame]`。clip 顺序由 `clip_dirs` 冻结，不能在加载后重新排序。

## 归一化缓存

`norm_stats.pt` 至少包含：`mean[C]`、`std[C]`、`input_dim`、`feat_mode`、`use_uwb`、
`source` 和协议文本。统计只能来自训练窗口。

## checkpoint

位置分类 checkpoint 至少包含：

```text
epoch: int
model: state_dict
cfg: 完整配置快照
metrics: {loss, watch_acc, phone_acc, joint_acc}
```

`best_joint_acc.pt` 由验证集 joint accuracy 选择；因此在报告独立测试时必须标明测试集
没有参与 checkpoint 选择。

## run manifest

新 run 根目录的 `manifest.json` 记录实验、受试者、split、数据缓存、归一化、checkpoint
目录、日志目录和 Git commit。新增依赖字段时应向后兼容，不要修改历史 checkpoint 内容。

八组合的新数据／run／checkpoint／评估结果还须记录 `placement_protocol` 与有序
`watch_classes`、`phone_classes`、`joint_classes`。接口实现必须核对它们一致，不能只
根据 25 维输入或相同张量形状认定模型与数据兼容；旧对象缺字段时只按原口袋协议处理。

## 兼容性规则

- 稳定入口可以新增可选参数，不应静默改变现有参数含义。
- 特征顺序、标签编码、窗口身份改变时必须创建新数据/协议版本。
- 模型参数名改变会破坏 checkpoint；需要迁移器或保留兼容类。
- 指标口径改变必须使用新字段名或 schema_version，不能覆盖旧结果。
