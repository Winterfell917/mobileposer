# 接口与数据契约

本文件记录模块间必须稳定的语义。张量形状相同不代表协议相同；坐标系、单位、顺序、
有效掩码和归一化来源也属于接口。

项目位置范围统一为：**手表左/右手腕；手机左/右手或左/右大腿口袋**，共八组合。
八组合由真实数据和 `amass_paraattach` 两条独立数据链路支持。旧 `amass` 固定顶点数据、
历史分析和级联入口保持四组合协议。合成数据的构建和验收见 [ADR 0007](adr/0007-amass-paraattach.md)。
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
| 构建 AMASS 八组合数据 | `python -m mobileposer_research.position.data.build_paraattach` |
| 核对合成数据和分类器输入 | `python -m mobileposer_research.position.data.check_paraattach` |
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

受控朝向交付包经 `tools.import_controlled_front_eight` 适配时，确认源 schema 2 已是
模型坐标、设备与物理标签一致、RMI 合法和 UWB 保持年龄正确后，生成 schema 3 副本。
所有张量数值保持不变，记录源文件 SHA-256 和转换身份，不能把任意 schema 2 直接改号。
`meta.uwb_timestamp_basis: clip_relative` 明确表示 UWB 时间戳相对本片段首帧，
审核年龄为 `grid_time_s - uwb_timestamp_s`；片段开头的负测距时间戳可以是合法历史保持值。
`time_origin_unix_ns` 保存原始首帧 Unix 纳秒字符串，不把相对值强行转换为大数浮点。
旧绝对时间协议仍使用 `record_start_unix_s`，两个时间基准不可混用。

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

真实八组合读取器要求导出声明 `placement_protocol`，并明确每设备的
`watch_placement`、`phone_placement` 和完整有序类名。字段可位于 `meta.json` 或
`labels.pt` 顶层；两处都有时必须一致。八组合要求 schema≥3 的模型坐标
`acceleration/orientation`，以及 `meta.convention.r_mi_mode: per_device`。
审核器检查两设备各自的 RMI 为旋转矩阵，不要求两者相等。元数据与 split 示例见
[接入说明](data_onboarding.md#八组合运行配置与元数据)。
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

八组合使用同一骨干，构造时增加 `n_phone_classes=4`，输出手表 `[B,2]`、手机 `[B,4]`。
训练／评测入口使用 `PosClassifier.from_config(cfg)` 验证协议；默认构造仍为手机二分类。
损失仍是两个头的交叉熵之和；手机头学习完整物理位置，不由手表与同异侧 XOR 推导。
旧手机头权重不能直接当作四分类头加载，新协议从头训练，不续接旧优化器。
两设备 IMU+UWB 的 25 维特征、BiLSTM 参数名和时间聚合方式保持不变。

八组合 `evaluate_real` 返回 `cm_watch` 2×2、`cm_phone` 4×4、`cm_joint8` 8×8，
均为行真实／列预测的窗口数量；另外有手机侧别与位置类型矩阵、各组合 support/recall、
`by_combo/by_action/by_clip` 和片段投票。无样本类别的比例为 JSON `null`，不是 0%。
投票使用八类联合预测的众数，平票取较小联合类号。`errors.complete_mirror` 是
`both_wrong` 的子集，不可把两项相加。当前八类结果不提供旧口袋的初始化延迟指标。
历史 `evaluate_p02`、多 seed／错误转移和 yaw 视图分析脚本尚未升级八类，不能复用其四类编码。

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

真实数据缓存还记录`heading_aug`和`phone_orientation_aug`，历史缺省值为`none`。
`pocket_flip4`仅改变口袋手机的设备安装朝向：`R_MS @ F`，不改变已在模型坐标系中的加速度。
训练Dataset参数`phone_orientation_aug`控制随机翻转，验证默认`none`。
`fixed_phone_flip=0/1/2/3`分别是identity/x180/y180/z180，只用于明确指定的固定视图；手持标签2/3不受影响。
`eval_live_windows(..., phone_flip=0)`默认原样评测；`evaluate_real --phone-flip x180`等非identity参数
要求独立`--output-dir`，不能覆盖原始验证指标。窗口、标签、UWB和有效性不变。
独立缓存还包含`augmentation_manifest.json`。实现及物理边界见[ADR 0005](adr/0005-pocket-phone-orientation-augmentation.md)。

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

2026-12-07新增可选接口：`train.selection`默认`best_joint_acc`，必须有验证数据；
`fixed_epochs`只用于预先选定轮数的全训练集重训，必须声明`epoch_selection_source`、
使用空验证集并保存`final.pt`。不填充虚假的验证指标，不允许直接运行模板。
`evaluate_real --split live --split-manifest <path>`按冻结test-only清单加载，拒绝重复、
越界路径及混入训练/验证成员；不扫描根目录加载未指定动作。旧命令行为保持不变。

- 稳定入口可以新增可选参数，不应静默改变现有参数含义。
- 特征顺序、标签编码、窗口身份改变时必须创建新数据/协议版本。
- 模型参数名改变会破坏 checkpoint；需要迁移器或保留兼容类。
- 指标口径改变必须使用新字段名或 schema_version，不能覆盖旧结果。
