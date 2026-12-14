# ADR 0007  AMASS 八组合安装区域合成

2026-12-13，已实现。采用 [八组合标签顺序](../interfaces.md#标签与槽位)，注册独立
`data.source=amass_paraattach`。旧 `amass` 的六顶点数据、四列距离、安装旋转增强及级联评估保持原协议。

## V7 按佩戴位置校准加速度告警

[默认配置](../../configs/position/amass_paraattach_eight_v7.yaml)保留 V6 的信号、安装、窗口与划分。
`data.anomaly_thresholds.acceleration_m_s2` 分三组，左右侧共用阈值。新明细的每个加速度事件
记录 `threshold_m_s2`，汇总中的 `peaks_by_placement` 分别统计六个设备位置的超限帧数。
[旧配置](../../configs/position/amass_paraattach_eight_v6.yaml)仍可传单个数值，明细和汇总格式保持不变。

在仓库根目录运行 `python -m mobileposer_research.position.data.calibrate_paraattach` 可只读复核。
[统计脚本](../../mobileposer_research/position/data/calibrate_paraattach.py)按 `data/raw/real_uwb/pos_eight`
随附的两份冻结清单读取 p01–p05 共 528 个片段。对每台设备仅使用 `motion_valid` 有效的
30 Hz 线加速度帧，按三轴模长统计，切窗前每帧只计一次。每个位置先对每人计算 P99.99，
取五人中最高值，再向上取整到 5 m/s² 的整数倍。这是偏保守的复核规则，避免长录制主导分位数。

| 位置 | 有效设备帧 | 最高个人 P99.99 | 实测最大值 | 告警阈值 | 实测超限帧 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 腕表 wrist | 498986 | 95.68 | 115.65 | 100 | 9 |
| 裤兜 thigh_pocket | 273195 | 88.22 | 98.43 | 90 | 3 |
| 手持 hand | 225791 | 91.85 | 101.19 | 95 | 2 |

加速度单位均为 m/s²。实测 14 个超限设备帧均出现在开合跳中，超限本身不能判定动作错误。
本批仅 2 名女性、3 名男性，组内个体差异较大，暂不按性别分别设限。
真实记录没有同步的 SMPL 关节姿态，旋转跳变阈值仍为 45°，跨帧间隔仍为 2。

统计包含验证人员 p04 和外部测试人员 p05，以上计数是样本内描述。阈值仅影响报告，
不参与样本筛选、数值裁剪、归一化或训练。若要用于这些环节，应只用对应训练划分另行估计。
生成与验收合成缓存不依赖这批真实数据。

## V6 跨帧平滑与异常检测

在 30 Hz 的设备世界位置轨迹上，令 `h = data.smooth_n`，使用
`a[t] = (p[t-h] + p[t+h] - 2*p[t]) * (30/h)²`。默认 h 为 2，前后各跨约 66.7 ms。
这等价于对相邻帧差分得到的三个加速度按 1/4、1/2、1/4 加权。h 为 1 时关闭平滑。
两侧帧数不够的内部帧回退到 h 为 1，首尾帧去重力后为零，继续排除在窗口外。
朝向、位置、UWB、安装采样与划分沿用 V5。旧版配置未声明该字段，沿用相邻帧差分。

`data.anomaly_thresholds` 中的阈值仅用于复核。超过阈值的动作、设备信号和窗口全部保留，
不裁剪数值，归一化仍使用所有训练窗口。快速投掷等真实动作也可能超限。

- `rotation_jump_deg` 默认 45°。抽帧前对原始 AMASS 前 22 个关节（根朝向和其余局部旋转）
  计算相邻帧的最短相对旋转角。使用单位四元数内积的绝对值，避免轴角在 ±180° 附近产生假跳变。
  阈值按原始帧间隔设置，60 Hz 和 120 Hz 下对应的角速度不同。
- V6 的 `acceleration_m_s2` 统一为 100 m/s²。平滑、去重力后，在缩放和切窗前检查六个设备的三轴模长。
  每个超限的安装变体、帧、设备记一次，连续超限逐帧计数，八种组合共享设备时不重复计数。

构建时在新缓存根目录写入 `anomalies.jsonl`，每条已处理且超限的源动作一行。
`rotation_jumps` 给出原始帧对、关节编号、名称和角度，`acceleration_peaks` 给出安装变体、
30 Hz 帧号、佩戴位置及模长。编号从 0 开始，用 `time_s` 对齐两种帧率，旋转事件取后帧时间。
`summary.json` 的 `anomalies.by_split` 统计各划分的超限动作数和事件数，
`flagged_motions` 为两类超限动作的并集。验收重新读取原始 AMASS 和缓存，逐条核对明细和汇总，
并从设备位置独立复算加速度。只有读取缓存训练时无需原始 AMASS。

## V5 按 AMASS 性别字段选择 SMPL 模板

V5 在正向运动学前读取动作的 `gender`，用对应的 SMPL 模板和原始前 10 个
`betas` 计算关节位置。保留 V4 的源动作划分、采样规则、安装种子和输入格式。
姿态与根平移的提取方式不变，骨架变化会影响设备轨迹及测距。

在本地准备标准 SMPL 模型（24 关节，10 个形状参数）。`data.smpl_files.male`
指向 `mobileposer/smpl/basicmodel_m.pkl`，`data.smpl_files.female` 指向
`mobileposer/smpl/basicmodel_f.pkl`。两份文件在构建开始时各加载一次。
缺少文件或两份文件内容相同会中止构建。性别字段支持字符串和字节串，
去掉首尾空白并转小写。缺失或无法匹配的动作沿用异常记录和恢复流程，
验收会报告未恢复的异常，避免静默套用其他模板。

`summary.json` 的 `smpl_sha256` 分别记录两个文件的摘要，`by_template` 统计各模板
处理的动作数。旧配置仍按 `data.smpl_file` 使用单模板。已有 V4 缓存可用
`python -m mobileposer_research.position.data.check_paraattach --config configs/position/amass_paraattach_eight_v4.yaml`
验收。V5 指向独立的输出目录，需在生成后才能读取。

## V4 起各划分的安装采样

沿用 [V3 的动作划分和安装范围](../../configs/position/amass_paraattach_eight_v3.yaml)。
每条动作只属于一个划分。每套安装参数在整条动作内固定，生成八种佩戴组合，八类的窗口数相等。

| 划分 | 每条动作套数 | 采样方式 |
| --- | ---: | --- |
| 训练 | 4 | 每个手机区域独立覆盖翻面状态与平面角的四个组合 |
| 验证 | 4 | 固定随机采样 |
| 测试 | 8 | 固定随机采样 |

`data.train_sampling: stratified` 将四个手机区域各自的 `normal_twist_deg` 从中点分为两段。
左右手按偏角大小分成 0°～30° 和 30°～60°，右手保留负号。裤兜分成 60°～90° 和
90°～120°。每段各抽一次翻面、一次未翻面，段内均匀采样。每个区域独立打乱四组的顺序。
手表和其余安装参数仍在原范围内随机采样。验证、测试不强制分层，允许出现重复的翻面状态。

安装采样由 `data.mount_seed` 和源相对路径确定。模型的 `experiment.seed` 可独立改变，
同一缓存的安装配置和窗口保持固定。旧配置若只给出一个整数 `variants`，则三个划分共用该套数，
未设置安装种子时沿用实验种子。V4 索引的 `variants` 按划分保存套数，每个动作文件的
`variants` 为当前动作的整数套数。归一化仅统计训练窗口。

验收报告的 `replayed_mount_sets` 记录各划分按种子重新采样后与缓存逐项一致的安装套数。
`stratified_training_motions` 记录通过四个手机区域分层检查的训练动作数，包括过短而未产生窗口的动作。

## V3 起的手持朝向

手机 +Y 沿长边，人体在 T-pose 中朝 +Z。以肘到腕为安装轴正向，从垂直位置偏转 0°～60°。
若 +Y 朝前，向腕外延长线偏。若 +Y 朝后，向肘偏。安装参数在每段动作内固定，
转身或弯腕时设备跟随手腕，逐帧的肘腕夹角可以超出安装范围。

| 手持区域 | `normal_twist_deg` | 未翻面时的 +Y | 翻面后的 +Y |
| --- | --- | --- | --- |
| 左手 | 0°～60° | 朝后，向肘偏 | 朝前，向指尖偏 |
| 右手 | −60°～0° | 朝前，向指尖偏 | 朝后，向肘偏 |

两侧前臂在 T-pose 中的延伸方向相反。当前绕轴角为 ±60°，以右手规则绕设备法线旋转 θ 后，
未翻面的 +Y 沿安装轴的投影为 −sin(θ)。ParaAttach 翻面时同时反转 +Y 和 +Z，
所以 +Y 的前后分量和沿轴分量会同时反号，保持上表关系。无需随翻面再次修改 θ。
两手离轴距离均为 0～2 cm，零半径时法线仍由绕轴角决定。左右裤兜平面角均为 60°～120°，
手表参数沿用 [V1](../../configs/position/amass_paraattach_eight_v1.yaml)。
旧 V2 将 +Y 统一偏向腕外，保留历史缓存供比对，已停用该生成规则。

启用 `checks.hand_tpose` 后，[验收脚本](../../mobileposer_research/position/data/check_paraattach.py)
用腕部全局旋转的逆还原手机 +Y，用肘部全局旋转的逆还原肘腕轴。对全部帧检查
方向是否一致，并核对沿轴投影是否等于前后符号乘以 sin(|θ|)。报告中的
`hand_tpose_mounts` 按手和前后方向统计安装次数，`max_error.hand_tpose_projection`
记录最大投影误差。扩大绕轴或平面角范围后需复验上述关系。

## 构建和读取

在仓库根目录使用 mobileposer Python 环境。默认配置见
[amass_paraattach_eight_v7.yaml](../../configs/position/amass_paraattach_eight_v7.yaml)。
已有缓存可直接运行验收。构建命令只创建新目录，修改参数后需指定新的 `data.out_dir`。

```bash
python -m mobileposer_research.position.data.build_paraattach
python -m mobileposer_research.position.data.check_paraattach
```

两条命令都支持 `--config`。验收可用 `--report 新文件.json` 保存结果。用下面的代码读取首批训练窗口。

```python
from mobileposer_research.common.paths import resolve_path
from mobileposer_research.position.data import load_config, load_norm_stats
from mobileposer_research.position.data.paraattach_dataset import make_paraattach_loaders

cfg = load_config(resolve_path("configs/position/amass_paraattach_eight_v7.yaml"))
stats = load_norm_stats(resolve_path(cfg["data"]["out_dir"]) / "norm_stats.pt")
train, val = make_paraattach_loaders(cfg, stats)
x, y_watch, y_phone = next(iter(train))
print(x.shape, y_watch.shape, y_phone.shape)
```

训练入口为 `python -m mobileposer_research.position.train --config configs/position/amass_paraattach_eight_v7.yaml`。
训练会创建独立 run，默认设备为 CPU。验收只用随机初始化的分类器核对输入和双头输出。

## 四步实现与验收

1. [读取原动作](../../mobileposer/amass_motion.py)。沿用原脚本的 SMPL+H 关节映射、
   前 10 个 betas 和同步抽帧。记录源 gender，V5 起据此选择对应的模板。
   仅接受可整倍数降至 30 Hz 的数据。检查 `summary.json` 中的输入数、模型摘要、
   排除原因和恢复清单。若解压文件不可读，可在原始数据根下的 `_recovered/<原相对路径>`
   保存从同一压缩包重新提取的完整副本，程序优先尝试原件。
2. [恢复骨架](../../mobileposer_research/position/data/paraattach.py)。将根旋转左乘
   AMASS 到模型系的坐标变换，平移按 `(x,z,-y)` 转换。24 关节 SMPL FK 关闭网格，
   不传平移，取前 22 关节并减 root。缓存 `pose22[T,22,3,3]`、`joint22[T,22,3]`、
   `trans[T,3]`。验收检查旋转正交、右手性、root 为零。可与带平移 FK 对照
   `joint22 + trans[:,None]`，确认根平移只加一次。
3. [模拟设备](../../artificial_imu/animo/para_imu_attach/core.py)。用 seed 和源相对路径派生固定随机种子。
   每条动作按所属划分采样，每套安装参数在整个动作中固定。传感器顺序是左右腕表、
   左右裤兜、左右手持，关节键依次为 18、19、1、2、20、21。六个位置共享同一动作，
   供八组合索引配对。手持沿腕部的继承轴短距离延伸，使用腕部旋转。
   每条动作的 `motions/*.pt` 保存安装配置、位置与去重力加速度 `[K,T,6,3]`、
   含安装旋转的设备朝向 `[K,T,6,3,3]`、理想距离 `[K,T,8]`。
   检查安装参数界限、到关节的几何距离、轨迹二阶差分、八对欧氏距离和有限值。
4. [按标签读取](../../mobileposer_research/position/data/paraattach_dataset.py)。
   `manifest.json` 含来源与配置，`paraattach_index.pt` 含记录和三个划分的索引，
   每行是动作序号、安装变体号、联合类号、起始帧。按 `divmod(combo,4)` 还原双标签，
   从同一变体取设备通道 `w` 和 `2+p` 及对应距离。加速度除以 30，旋转矩阵按行展开。
   仅用训练窗口逐通道统计均值和标准差，重复覆盖的帧按出现次数计权，保存 `norm_stats.pt`。
   窗口长 90 帧，步长 15 帧，排除中心差分首尾无效帧。少于 3 帧的动作无法计算信号，
   3 到 91 帧的动作保存但不入窗口。验收逐条核对窗口索引、划分、八类回读与网络形状。
   [回归测试](../../tests/test_paraattach.py) 还验证已知加速度、训练统计隔离、临时一轮训练及缓存错配拒绝。

## 适用范围

当前划分用于打通数据流程。TotalCapture 单独保留，配置列出的 CMU 和 BioMotionLab_NTroje
受试者目录用于验证，其余用于训练。同一源动作的八个组合、所有变体和窗口留在同一划分。
该策略未跨子集核验受试者身份。安装范围是初始几何假设，手机与骨段刚性绑定，未模拟手指、
口袋晃动、真实测距误差或遮挡。原始动作不保证包含真实握持行为。二阶差分会放大动作中的跳变，
`check_paraattach` 给出峰值及来源，供训练前复核。通过一致性检查不代表已验证真实识别精度。
