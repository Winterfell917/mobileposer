# Position classification configs

合成八组合默认使用 [amass_paraattach_eight_v7.yaml](amass_paraattach_eight_v7.yaml)。
V7 根据五人实测数据，设置腕表、裤兜、手持的加速度告警阈值为 100、90、95 m/s²。
这些阈值使用了外部测试人员的数据，仅用于诊断。V6 的统一阈值配置仍可使用。
V6 起在 30 Hz 设备位置上用 `data.smooth_n: 2` 做跨帧二阶差分，设为 1 可关闭平滑。
`data.anomaly_thresholds` 控制原始关节旋转和合成加速度的报告阈值，超限记录在
`anomalies.jsonl`，保留原窗口和标签。
V5 起从 AMASS 的 `gender` 选择 `data.smpl_files` 中的男女模板，模型文件在本地准备。
读取现有单模板缓存时使用 [V4 配置](amass_paraattach_eight_v4.yaml)。
每条动作在训练集分层采样 4 套，在验证集和测试集分别固定随机采样 4 套和 8 套。
`data.mount_seed` 固定为 42，模型可以独立修改 `experiment.seed`。
手持手机在 T-pose 中 +Y 朝前时向指尖偏，朝后时向肘偏。左右手分别使用
`[0, 60]` 和 `[-60, 0]`，翻面沿用 ParaAttach 的原始约定。
六个区域的安装范围在 `data.regions`，角度用度，半径用米。构建和回读方法见
[ADR 0007](../../docs/adr/0007-amass-paraattach.md)。

`real_uwb_eight_yaw_phoneflip4_fold*_s42_v1.yaml`：2026-12-06五折口袋手机朝向增强，
保留共同yaw；仅口袋手机随机右乘设备轴180度旋转，手持不翻转。
每折新建归一化和窗口缓存，输出在原五折父目录的`yaw_phoneflip4_s42_v1/<fold>/`。
详见[ADR 0005](../../docs/adr/0005-pocket-phone-orientation-augmentation.md)。

历史实验配置属于 `watch_wrist_phone_pocket_v1`（四组合口袋协议）。八组合真实数据链路
已实现，使用 `real_uwb_eight_class_template.yaml` 模板创建独立配置；模板尚未绑定数据，
直接运行会报错。接入步骤见 [说明](../../docs/data_onboarding.md#八组合运行配置与元数据)。
标签和兼容边界见 [接口契约](../../docs/interfaces.md#标签与槽位)。

2026-12-06新增 `real_uwb_eight_subject_cv_fold*_s42_v1.yaml`，四个新配置加上已完成的首轮组成
固定5折人员交叉验证。每折3人训练、1人验证、1人测试；缓存和归一化独立，产物统一放在
`runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/`的各折子目录。
首轮以相对符号链接纳入，不移动原产物。详见[结果](../../docs/eight_class_subject_cv_2026-12-06.md)。

- `real_imu*.yaml` / `real_uwb*.yaml`：已完成的 p01 历史实验配置。缓存、权重和日志仍引用旧输出目录，以保证结果身份不变。
- `*_cv_g1.yaml` / `*_cv_g2.yaml`：录制组交叉验证；默认配置即 group 3 验证折。
- `real_uwb_fresh_seed42.yaml`：新目录中的从头训练示例，不会续接旧 checkpoint。
- `split_uwb.yaml`：历史合成 UWB 协议，不等同于当前真实数据协议。
- `real_uwb_eight_p01p03_train_p04_val_yaw_s42_v1.yaml`：已接入受控朝向八组合数据；p01–p03训练、p04验证、p05独立测试。已建共同yaw缓存，尚未真实训练。
- `real_uwb_eight_p01p03_train_p04_val_yaw_max3m_s42_v1.yaml`：已完成60轮清洗版训练，最佳第12轮；p04/p05联合准确率75.33%/83.32%。剔除最终选用UWB超过3米的帧所影响的窗口，训练统计已重建。前一项只保留未过滤的数据与配置，尚无训练对照。复现需复制配置并指定新run路径。

历史真实数据配置固定 `subject_id: p01`、`data/raw/real_uwb/p01` 和
`registry/splits/*.json`，因此新增 p02/p03 不会改变旧划分。
