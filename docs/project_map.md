# 项目地图

当前研究目标是在无 T-Pose 预校准、系统未知设备位置时，先识别 Apple Watch 位于
左/右手腕、iPhone 位于左/右手或左/右大腿口袋（八组合），再为后续外参与动捕级联
提供位置条件。现有可运行基线和历史结果仅覆盖四组合口袋任务；八组合契约见
[接口说明](interfaces.md#标签与槽位)。

| 研究任务 | 当前入口 | 状态 |
|---|---|---|
| 真实 IMU/UWB 位置分类 | `mobileposer_research/position/` | 当前主线 |
| 合成位置分类 | `experiments/week1_pos_cls/` | 历史基线，保留 |
| 设备外参估计 | `experiments/week2_rot_ext/` | 历史/依赖任务，保留 |
| 合成位置＋外参＋级联 | `experiments/week3_pos_rsb/` | 历史协议，保留 |
| 原始 MobilePoser 动捕 | `mobileposer/` | 上游实现和级联依赖 |

新代码使用 `mobileposer_research` 明确包名。`experiments/week3_pos_rsb/pos_cls+uwb`
保留兼容脚本、历史 README 和原输出，旧命令仍可用；新工作不再创建 week4/week5。

导航：数据身份见 `registry/datasets/`，划分见 `registry/splits/`，实验对应关系见
`registry/experiments/position.yaml`，旧新路径见 `registry/migration/path_map.csv`。
