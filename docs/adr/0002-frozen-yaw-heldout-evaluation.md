# ADR 0002：验证与测试的冻结共同 yaw 派生视图

- 状态：accepted
- 日期：2026-11-23
- 影响范围：data / evaluation / reporting

## 背景与决策

[ADR 0001](0001-real-uwb-shared-yaw-augmentation.md)规定正式训练时仅增强 p01 group 1/2，
而原 group 3 与 p02 保持不变，以便检验真实观察分布上的效果。为了额外量化模型面对
随机绝对朝向变换时的稳定性，创建**独立命名**的 group 3 和 p02 派生评测集，绝不
覆盖上述原始评测。

每个原窗口生成 5 个 seed 42–46 的固定视图；每视图为该窗口独立抽取 `[-π,π)` 共同
世界 Y 轴 yaw，窗口内所有帧和两设备使用同一个 `Q`。对 `a_M`、`R_MS` 左乘 `Q`，
记录的 UWB 与左右标签不变。处理缓存仅保存原窗口的片段相对路径、起始帧、固定角度和
身份校验；读取时重建特征，不复制原数据。两个冻结模型各自使用其训练集统计，评测
过程不重算统计、不训练、不按派生结果选择 checkpoint。

## 放置与解释

派生数据位于 `data/processed/position/<dataset_id>/`，新训练 run 的逐视图结果位于
`runs/position/<run_id>/evaluations/<dataset_id>/`，两个 checkpoint 的比较位于
`analyses/<analysis_id>/`。具体路径由
[评测配置](../../configs/position/real_uwb_uniform_yaw_eval_views_v1.yaml)和登记表给出。

这 5 个视图高度相关，均来自同一批重叠窗口和同一批录制。逐视图均值/范围只反映角度
抽样敏感性，不能作五个独立数据集的统计推断。该协议是数学坐标扰动压力测试，不模拟
重新标定、身体尺寸、佩戴安装或真实换方向执行动作。主要跨人泛化结论仍以原始 p02
测试集为准。
