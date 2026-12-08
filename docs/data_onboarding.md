# 新数据接入流程

## 原则

新受试者数据进入仓库并不意味着自动进入任何训练。数据版本、split 和 run 是三个独立
对象，必须分别登记。

项目位置范围为手表 LW/RW，手机 LP/RP/LH/RH，目标八组合。已有口袋数据按旧协议
继续使用；新数据先声明采用哪个 [位置契约](interfaces.md#标签与槽位)。八组合读取器
消费已预处理的模型坐标导出，不直接处理原生离线日志，不能把手持手机伪装为旧口袋槽位。

## 1. 接收与只读检查

放入独立根目录，例如：

```text
data/raw/real_uwb/p03/<Action>/<combo>/<clip>/
```

这是已有导出片段的层级示例，不改变已冻结的数据根。`combo` 从
`lw_lp/lw_rp/lw_lh/lw_rh/rw_lp/rw_rp/rw_lh/rw_rh` 中选择。
原生离线文件保留在 `data/raw/` 的独立数据版本／受试者目录；服务器生成的导出、
索引及缓存进入 `data/processed/`，不改写原始文件。具体根路径先在现有
`registry/datasets/` 登记；不新增平行数据目录，也不扫描总目录重建旧 split。

先检查文件数量、层级、大小、软链接和是否存在 `labels.pt/meta.json/quality.json`，不要
直接运行会写缓存的构建器。

## 2. 协议审核

使用真实评估器的 audit 模式或等价脚本检查：

- 设备顺序是否为 watch、phone；
- `placement_protocol`、真实 `watch_placement/phone_placement` 与有序类名；
- 手持握法／方向与口袋屏幕、顶部方向分别记录；同侧两设备数据不得合并覆盖；
- fps、帧数和矩阵形状；
- 旋转矩阵正交性与行列式；
- motion/UWB valid 形状；
- 会话 ID 和时间偏移来源；
- UWB hold age；
- 校准来源和质量字段。

审核失败的数据不能通过“多丢一些窗口”静默纳入训练。

## 3. 建立数据版本

在 `registry/datasets/` 新增 ID，记录：

- 受试者匿名 ID 和必要的人体条件（如研究需要的身高/体型条件）；
- 采集设备、固件/采集端版本、导出 schema；
- 动作、佩戴方式、朝向、录制组；
- 位置协议、各组合的片段数和有效时长，缺失组合显式记录；
- 文件清单与校验值；
- 已知缺失、异常和排除原因。

不要在公开仓库登记姓名或其他不必要的个人信息。

## 4. 冻结 split

显式列出受试者和片段，确保：

- 同一片段的重叠窗口不会跨 train/val/test；
- normalization 只来自 train；
- 外部 test 不参与 checkpoint 选择和调参；
- 新增 p04 不会改变已有 p01/p02 实验。

## 5. 构建缓存

先 `--dry-run` 核对片段数、窗口数、标签分布和动作分布，再写入新的缓存目录。不要覆盖
历史 `real_uwb_index.pt`。记录构建代码 commit、配置和 split 校验值。

## 6. 接入评估

外部测试应输出：数据摘要、协议审核、总体/分头/联合混淆矩阵、按动作/佩戴/朝向分层、
序列投票结果，以及与 baseline 的同窗口转移。

旧口袋联合矩阵为 4×4；八组合联合矩阵为 8×8，手表 2×2、手机 4×4，并补充手机
左右侧与手持／口袋类型的错误。采集未满八类时保留完整类序，缺失类分母标为 N/A，
不能把缺失记为 0% 或宣称全八类性能。每个动作尽量覆盖八组合，动作侧不与设备位置绑定。

## 数据泄漏检查清单

- [ ] 测试受试者未出现在训练片段中
- [ ] 测试片段未进入 normalization
- [ ] checkpoint 未按该测试集选择
- [ ] paired IMU/UWB 比较使用同一批窗口
- [ ] 报告明确窗口分母与被丢弃窗口
- [ ] 数据不均衡时同时报告各类样本数

## 八组合运行配置与元数据

当前八组合支持的是已预处理的 `labels.pt/meta.json/quality.json`，原生离线日志仍先经
采集端预处理。两设备各自计算 RMI 后导出共同模型坐标；加载器不重复旋转已得到的
`a_M/R_MS`。数值数组、掩码、单位与 30 Hz 网格见 [接口契约](interfaces.md)。

每条片段的 `meta.json` 增加下列字段（示例为左腕＋右手持手机）：

```json
{
  "placement_protocol": "watch_wrist_phone_hand_pocket_v2",
  "watch_classes": ["left_wrist", "right_wrist"],
  "phone_classes": ["left_thigh_pocket", "right_thigh_pocket", "left_hand", "right_hand"],
  "joint_classes": ["lw_lp", "lw_rp", "lw_lh", "lw_rh", "rw_lp", "rw_rp", "rw_lh", "rw_rh"],
  "watch_placement": "left_wrist",
  "phone_placement": "right_hand",
  "convention": {"r_mi_mode": "per_device"}
}
```

这只是新增字段示例，不替代动作、group、屏幕／握法、时间与校准来源元数据。
保留 `calibration.apple_watch.R_MI` 和 `calibration.iphone.R_MI` 两个 3×3 矩阵，
以及 `quality.json` 中的会话、时间对齐和有效性记录；不得为了通过审核编造矩阵或标签。
新协议分类不使用 `model_slots` 推断手机位置。旧导出不能只改协议名后冒充独立标定新数据。

冻结 JSON split 放在 `registry/splits/`，需包含上述协议和三组有序类名，以及：

| 字段 | 内容 |
|---|---|
| `source_root` | 与配置 `raw_real_uwb_dir` 解析后完全相同的数据根 |
| `clip_order` | 根目录内所有入选片段的相对路径列表，确定 clip ID 顺序 |
| `train_clips` | 训练片段相对路径，必须属于 `clip_order` |
| `val_clips` | 验证片段相对路径，必须属于 `clip_order`，不得与训练重复 |

构建器只读取该冻结列表，拒绝重复和越界路径，不扫描总目录吸收新录制。记录数据版本、
受试者身份和划分理由；外部测试另存独立根目录，不能放进训练归一化集合。

复制 [八组合模板](../configs/position/real_uwb_eight_class_template.yaml) 为实际配置：

1. 填写数据根、受试者、冻结 split；在现有 dataset/experiment registry 登记新版本。
2. 指定独立缓存、run、checkpoint、日志和评测路径，随后去掉 `template_only`。
3. 先审核，再 dry-run、构建、从头训练、评估；以下 `<实际配置>` 等是占位符，需替换。

```bash
python -m mobileposer_research.position.evaluate_real --config <实际配置> \
  --split live --live-dir <导出根目录> --audit-only --output-dir <独立审核目录>
python -m mobileposer_research.position.data.build_real_uwb --config <实际配置> --dry-run
python -m mobileposer_research.position.data.build_real_uwb --config <实际配置>
python -m mobileposer_research.position.train --config <实际配置> --device cuda:3
python -m mobileposer_research.position.evaluate_real --config <实际配置> --split val
python -m mobileposer_research.position.evaluate_real --config <实际配置> \
  --split live --live-dir <独立测试根目录> --output-dir <该run下独立测试结果目录>
```

新协议审核／评测不覆盖已有结果目录；重复运行应创建独立输出位置。模板沿用已实现的
共同 yaw 增强，作用于训练窗口；验证／测试不变。固定窗口、特征与增强规则后再比较
模型，避免将数据协议变化与网络变化的效果混为一谈。

## 2026-12-05 受控朝向八组合数据已接入

本批沿用交付方人员划分，不覆盖历史p01/p02口袋实验。原包包含采集端预处理结果，
原始NDJSON仍在采集端。原包和其中本地Windows缓存保留，只读取；服务器使用独立版本：

| 用途 | 仓库相对路径 |
|---|---|
| 原始交付包 | `data/raw/real_uwb/eight_class_v1/` |
| 标准片段版本 | `data/processed/position/real_uwb_controlled_front_v1_eight_server_v1/` |
| 训练／验证片段 | 上述版本的 `development/clips/<subject>/<Action>/<combo>/<clip>/` |
| 独立测试片段 | 上述版本的 `external_test/clips/p05/<Action>/<combo>/<clip>/` |
| 共同yaw训练缓存 | `data/processed/position/real_uwb_controlled_front_v1_eight_yaw_v1/` |
| 开发集划分 | `registry/splits/eight_controlled_front_server_v1_development.json` |
| p05测试清单 | `registry/splits/eight_controlled_front_server_v1_external_test.json` |
| 未清洗对照配置 | `configs/position/real_uwb_eight_p01p03_train_p04_val_yaw_s42_v1.yaml` |

训练为p01–p03的372条、19,418窗口；验证为p04的77条、4,175窗口；测试为p05的79条、
5,282窗口。窗口为30 Hz、90帧、步长15。每个人均覆盖八种佩戴和十种动作，但并非每个
动作×佩戴条件都齐全，也不是每条20秒或每条件重复三次。

适配器核验文件哈希、模型坐标语义、物理标签、RMI与相对UWB时间后，创建schema 3副本。
不重新标定、不再次旋转、不更改源张量；输出的 `import_manifest.json` 保存来源和
输出哈希、路径映射、split哈希及逐窗口身份一致性。原始 `source_files.path` 中的Windows
路径仍作为采集端来源记录保留，不用于服务器加载；实际加载路径和校准引用已移植。

`uwb_timestamp_basis: clip_relative` 明确相对时间基准。两设备共同yaw只作用于训练，
缓存归一化是训练窗口的均匀yaw矩统计；本地交付的未增强统计未用于此缓存。
测试评估沿用训练缓存统计，不需要为p05重新估计归一化。

原适配版协议审核：528条均无错误，但物理航向和残余跨设备时延尚未独立验证。超过3米的UWB
只标记：24条出现有效高读数，其中17条的95个入选窗口受影响（训练41、验证49、测试5）。
不自动截断、删除、插值或用手表值覆盖手机值；现有手机优先、手表回退规则保持不变。
这不是“全部测距准确”的声明，3米也不是已验证的排除阈值。

复核产物：

- [逐片段UWB清单](../analyses/position-eight-class-uwb-review-2026-12-05-v1/flagged_clips.csv)
- [训练片段曲线](../analyses/position-eight-class-uwb-review-2026-12-05-v1/uwb_review_train.png)
- [验证片段曲线](../analyses/position-eight-class-uwb-review-2026-12-05-v1/uwb_review_val.png)
- [测试片段曲线](../analyses/position-eight-class-uwb-review-2026-12-05-v1/uwb_review_test.png)

以下清洗配置已于2026-12-05完成60轮训练及p04/p05评测，结果见
[评测报告](eight_class_clean_evaluation_2026-12-05.md)。本次执行命令如下；重新从头训练时
须先复制配置并更改experiment/run/checkpoint/log/eval输出路径，不能覆盖已有产物：

```bash
python -m mobileposer_research.position.train \
  --config configs/position/real_uwb_eight_p01p03_train_p04_val_yaw_max3m_s42_v1.yaml \
  --device cuda:3
```

适配复现入口为 `python -m tools.import_controlled_front_eight --help`，异常复核入口为
`python -m tools.review_eight_uwb --help`。已有输出拒绝覆盖，重做时使用新版本路径，
更新对应dataset/split/run登记。若后来过滤UWB，另建处理版本并记录窗口分母变化。

### 当前使用：超过3米窗口清洗版本

按用户要求，生成 `real_uwb_controlled_front_v1_eight_max3m_v1`。执行原有手机优先、
手表回退后，只要选用距离大于3米，该帧两来源都设为无效，避免通过再次回退保留被拒绝
窗口。未选用来源的大于3米标记也清除。3米恰好值保留；不额外猜测小距离或跳变阈值。
距离原值仍存在文件中供溯源，但无效帧及跨越它的窗口不会进入模型或归一化。
`source_uwb_valid` 保留源掩码，`uwb_range_rejected` 标记被拒绝帧，IMU和时间轴不变。

| 划分 | 清洗前窗口 | 剔除 | 清洗后窗口 | 有窗口片段数 |
|---|---:|---:|---:|---:|
| p01–p03训练 | 19,418 | 41 | 19,377 | 372 |
| p04验证 | 4,175 | 49 | 4,126 | 76 |
| p05测试 | 5,282 | 5 | 5,277 | 79 |

仍保留528条片段文件。p04／WavingLeft／lw_rh／g01原有3个有效窗口全部被剔除，
因此验证有窗口片段由77条降为76条；不将无窗口片段记成错误或加入投票分母。
人员划分和片段清单未重分配，新增清单只更改数据根和清洗来源身份。

- 标准数据：`data/processed/position/real_uwb_controlled_front_v1_eight_max3m_v1/`
- 训练缓存：`data/processed/position/real_uwb_controlled_front_v1_eight_max3m_yaw_v1/`
- 开发清单：`registry/splits/real_uwb_controlled_front_v1_eight_max3m_v1_development.json`
- 测试清单：`registry/splits/real_uwb_controlled_front_v1_eight_max3m_v1_external_test.json`
- [清洗汇总](../analyses/position-eight-class-clean-max3m-2026-12-05-v1/summary.json)
- [被剔除窗口及起止时间](../analyses/position-eight-class-clean-max3m-2026-12-05-v1/removed_windows.csv)

归一化仅从19,377个清洗后的训练窗口重算共同yaw矩统计，验证和测试沿用这一统计。
清洗不证明所有3米以内的测距准确，后续报告须注明本过滤规则和变化后的测试分母。
复现入口 `python -m tools.clean_eight_uwb --help`，输出目录及配置、split均拒绝覆盖。

### 2026-12-06 五折人员划分

清洗数据内容保持不变，新增 `registry/splits/eight_max3m_subject_cv_s42_v1_fold*.json`
固定各折开发及测试片段；按既有清单取片段，不扫描原始数据总目录重分配。
每折3人训练、1人验证、1人测试，p01–p05各当一次测试人员。新增四折缓存位于
`data/processed/position/eight_max3m_subject_cv_yaw_s42_v1/<fold>/`，归一化只使用该折训练窗口。
数据根中的`development/external_test`是首次划分留下的目录名称，新折用途以新split为准。

所有训练产物统一入口为 `runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/`。
其中`fold01_val-p04_test-p05`链接原实验，其他折各有独立实体目录；原数据和首轮结果均未覆盖。
完整划分、样本量与指标见[交叉验证报告](eight_class_subject_cv_2026-12-06.md)。

### 2026-12-06 口袋手机朝向增强

沿用以上清洗数据与五折split；不改写raw、标准片段或旧缓存。增强在训练读取窗口时生成，
每次选择一个窗口内固定的设备轴翻转，保留已有共同yaw。手持手机不采用口袋翻转。
新缓存位于`data/processed/position/eight_max3m_subject_cv_yaw_phoneflip4_s42_v1/<fold>/`，
包含`real_uwb_index.pt`、仅训练数据计算的`norm_stats.pt`及`augmentation_manifest.json`。
索引窗口与旧折完全一致，不额外存四倍原始片段。

产物在原五折统一父目录下的`yaw_phoneflip4_s42_v1/<fold>/`，每折独立权重、日志、主评测和图片；
固定翻转测试在各折`robustness/`，全组对比在`yaw_phoneflip4_s42_v1/comparison/`。
原始验证/测试仍为主结果；固定翻转测试是派生视图，不能登记为新增受试者或真实手机重新放置数据。
细节见[ADR 0005](adr/0005-pocket-phone-orientation-augmentation.md)。

### 2026-12-06 RSB补充包（只读旁文件）

`data/raw/real_uwb/eight_class_v1_rsb/`包含528条manifest记录、411个双设备`rsb.json`，
其余117条因找不到合格开头静止窗口而不可用。58条来自独立`0rsb`，353条来自
`clip_opening_npose`；后者仍依赖实际站姿符合N-pose的假设。

原始交付包按manifest的`clip`相对路径连接；服务器处理后目录额外按动作分层，不能直接
拼接处理后的相对路径查找RSB。应用时用`subject + wear + session_id`唯一匹配，并核对
两设备RMI与原meta一致。当前所有记录身份匹配、已有RSB满足SO(3)，RMI逐元素一致。
`R_SB`将骨骼坐标变到传感器坐标；已有`orientation=R_MS`，故姿态输入为`R_MS @ R_SB`，
不重复乘RMI，也不再转置RSB。模型坐标加速度不因这一换基而再次旋转。

此包不改写清洗数据、训练缓存、分类权重或位置分类结果；缺RSB不能用单位矩阵替代。
现有五槽动捕模型的同侧手表/手持手机会竞争同一腕槽，不得静默覆盖。
完整核查见[RSB审计](../analyses/position-eight-rsb-audit-2026-12-06-v1/README.md)。

### 2026-12-07 p1235人员/动作泛化实验

只读取`real_uwb_controlled_front_v1_eight_max3m_v1`及其冻结清单。p04固定为边界测试，
p01/p02/p03/p05轮换外层测试。三个批准留出组为左右挥手、左右抬腿、直线行走+交替出拳+深蹲。
选模和最终重训分别计算独立归一化；最终阶段使用三名训练人员全部允许动作，不保留验证数据，
不允许测试人员、p04或留出动作进入归一化。

缓存：`data/processed/position/eight_p1235_generalization_yaw_s42_20261207_v1/`；
清单：`registry/splits/eight_p1235_yaw_20261207_v1/`；配置：
`configs/position/eight_p1235_yaw_20261207_v1/`。统一结果：
`runs/position/position-eight-p1235-generalization-yaw-s42-20261207-v1/`。
正式入口`suite_approved_manifest.json`保留用户修订来源；原remaining_six仅为废弃准备方案，未训练。
细节见[执行计划](eight_p1235_generalization_2026-12-07.md)。
