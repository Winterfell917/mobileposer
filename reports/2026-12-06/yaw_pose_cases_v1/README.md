# 人体姿态估计与位置分类案例展示

[打开播放页面](index.html)。这里只使用人体共同 yaw 增强的五折位置分类模型，不包含手机朝向增强结果。

## 展示口径

左侧人体来自预训练 MobilePoser：输入真实佩戴位置、交付包的 RSB 和两个设备的 IMU。右侧位置判断来自各受试者作为独立测试人员时的冻结分类模型，使用 IMU+UWB。两者并行展示；位置预测没有用于驱动人体。

因此，这是**已知位置与标定下的估计姿态辅助展示**，不是免标定端到端动捕，也不是动作真值。没有真人视频或姿态真值可计算重建误差。预览中部分动作幅度偏小，人体估计质量需要另行验证；不能由分类成功推断姿态准确。

## 五个完整片段

|编号|人员|动作/真实配置|分类结果|联合正确窗口|RSB来源|视频|
|---|---|---|---|---:|---|---|
|01|p05|胸前交叉手臂 / lw+lp|成功|78/78 = 100.00%|开头静止窗（假定N-pose）|[MP4](assets/01_p05_ArmsCrossingAcrossTorso_lw_lp_screen_in_g01_pose_positions.mp4)|
|03|p02|左腿抬起 / lw+lp|基本成功|30/31 = 96.77%|独立0rsb|[MP4](assets/03_p02_LeftLegRaises_lw_lp_screen_in_g03_pose_positions.mp4)|
|05|p04|胸前交叉手臂 / lw+lp|持续失败|0/59 = 0.00%|开头静止窗（假定N-pose）|[MP4](assets/05_p04_ArmsCrossingAcrossTorso_lw_lp_screen_in_g01_pose_positions.mp4)|
|07|p03|交替出拳 / lw+lp|成功|76/76 = 100.00%|开头静止窗（假定N-pose）|[MP4](assets/07_p03_BoxingAlternateArms_lw_lp_screen_in_g01_pose_positions.mp4)|
|08|p05|交替出拳 / lw+rp|持续失败|0/75 = 0.00%|开头静止窗（假定N-pose）|[MP4](assets/08_p05_BoxingAlternateArms_lw_rp_screen_in_g01_pose_positions.mp4)|

优先播放01与05：相同胸前交叉手臂、左腕左袋、屏幕朝内，分别表现为全部正确与手机持续判错，但受试者及模型折次不同，不能据此归因某个单一因素。07与08是出拳的成功/失败补充，佩戴组合也不同。03展示一次短暂错误。

这是按表现挑选的示例，不用于估计总体准确率。总体五折测试人员等权均值为82.89%，详见[正式五折报告](../../../docs/eight_class_subject_cv_2026-12-06.md)。

## 坐标、时间与输入边界

- 使用清洗后数据：`orientation=R_MS`、`acceleration=a_M`；姿态网络旋转输入为 `R_MB = R_MS @ R_SB`，不重复乘RMI，不转置RSB。
- 原IMU与姿态推断为30Hz；视频取每3帧之一，以10fps展示完整时长。身体根位置固定、使用平均体型；保存的平移不显示。
- 旧姿态网络以真实位置放入五槽中的两个槽，其余槽置零，加速度按原网络约定除以30。姿态网络不使用UWB。
- 分类使用完整3秒窗、0.5秒步长；当前预测在窗口末端后出现，开头不足3秒显示等待。右侧曲线是完整片段总览，不是在线未见未来数据的可视界面。
- 旧六例中的02/04为同侧腕与手持手机，竞争旧姿态网络同一腕输入槽，未强行渲染；06缺RSB。本版只选择有RSB的口袋案例。
- 4例RSB由录制开头静止窗估计：数值合法与静止性检查通过，不能独立证明当时确实处于规定N-pose。

## 文件与复现

- `render_manifest.json`：分类配置、权重、片段、RSB的来源及哈希；`verification.json`：完整视频与预测核查结果。
- `assets/`：MP4、完整曲线图及渲染预览；`tables/`：逐窗概率；`pose/`：30Hz估计姿态与平移（大型产物不进Git）。
- `tools/prepare_yaw_pose_cases.py`准备案例；`mobileposer/render_pose_cases_worker.py`在独立进程中加载旧姿态模型，隔离上游裸模块名。
- 原始数据、分类缓存、模型权重和既有评测保持不变。RSB审计见[核查报告](../../../analyses/position-eight-rsb-audit-2026-12-06-v1/README.md)。

复现时先给准备脚本设置一个新的独立输出目录，禁止覆盖现有产物。在仓库根目录执行准备脚本，再以仓库根为`PYTHONPATH`、以`mobileposer/`为工作目录，调用`python -m render_pose_cases_worker --manifest <新输出目录的绝对路径>/render_manifest.json`。无显示环境使用`PYOPENGL_PLATFORM=egl`。当前服务器ffmpeg需要子进程预加载系统`libmpg123.so.0`，脚本仅对子进程设置，不修改系统环境。

视频任务中断时可用`--case-id`只补该案例；应先将残缺MP4移为`.interrupted.mp4`，不能把残缺文件作为正式结果。
