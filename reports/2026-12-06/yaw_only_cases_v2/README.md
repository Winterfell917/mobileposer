# 人体朝向增强模型：组会案例展示

仅展示共同yaw增强的五折IMU+UWB模型；不包含手机朝向增强结果。
全体测试联合准确率人员等权82.89%，范围68.25%–93.50%。下列片段是有目的挑选的演示，不能代替总体结果。

**当前动作视频/全身姿态未交付。MP4展示真实位置预测随时间变化，人体轮廓仅作静态位置示意，不是人体动作重建。**
每个片段完整展示，不只截取正确区间；初始3秒无预测，之后每0.5秒显示刚结束的3秒窗口结果。该回放不是实时性能测量。

| 编号 | 测试人员 | 动作及佩戴 | 类型 | 正确窗口/全部 | 联合准确率 |
|---|---|---|---|---:|---:|
| 01 | p05 | 胸前交叉手臂 / 左腕+左袋 | 成功 | 78/78 | 100.00% |
| 02 | p01 | 直线行走 / 右腕+右手 | 成功 | 93/93 | 100.00% |
| 03 | p02 | 左腿抬起 / 左腕+左袋 | 基本成功 | 30/31 | 96.77% |
| 04 | p03 | 交替出拳 / 右腕+右手 | 成功 | 66/66 | 100.00% |
| 05 | p04 | 胸前交叉手臂 / 左腕+左袋 | 持续失败 | 0/59 | 0.00% |
| 06 | p03 | 交替出拳 / 左腕+右手 | 混合失败 | 41/83 | 49.40% |

## 建议播放顺序

先讲总体五折指标，再播01（成功）、02（手持）、03（偶发错误）；04可作补充。
随后将01与05配对展示：同动作、同佩戴、同手机朝向，不同受试者的表现仍有差别。不能由这一对片段推断唯一根因。
最后播06展示时变失败；04与06同是出拳、手机在右手，但手表侧不同，因此不是严格单变量对照。

可以对老师说：“独立测试上多数窗口已经能判断设备位置；这里展示几条完整成功片段及失败片段。持续手机错误说明跨人的问题尚未完全解决，下一步需要定位条件差异。”

## 文件

打开`index.html`可选择案例并播放位置示意MP4，也可在有对应动作视频后本地选择文件同步播放；不会上传视频。
`assets/`包含6张时间图和6个位置预测MP4，可直接用于汇报；`tables/`含所有527条测试片段指标、所选案例与逐窗口概率。
`case_manifest.json`保存权重SHA、完整片段路径、原始session ID、动作在session中的时间区间，便于匹配动作视频。
动作视频若从原录制session起点开始，播放器中偏移填动作起始秒；若视频已经裁到动作开始，填0。应确认同步事件后再展示。

## 01 p05 胸前交叉手臂：成功

与案例5匹配动作、佩戴和手机朝向，跨人表现不同

![时间图](assets/01_p05_ArmsCrossingAcrossTorso_lw_lp_screen_in_g01.png)

[播放位置预测示意](assets/01_p05_ArmsCrossingAcrossTorso_lw_lp_screen_in_g01_positions.mp4)

## 02 p01 直线行走：成功

右腕+右手：覆盖手持手机

![时间图](assets/02_p01_WalkingStraight_rw_rh_handheld_g01.png)

[播放位置预测示意](assets/02_p01_WalkingStraight_rw_rh_handheld_g01_positions.mp4)

## 03 p02 左腿抬起：基本成功

保留短暂错误，避免只展示完美片段

![时间图](assets/03_p02_LeftLegRaises_lw_lp_screen_in_g03.png)

[播放位置预测示意](assets/03_p02_LeftLegRaises_lw_lp_screen_in_g03_positions.mp4)

## 04 p03 交替出拳：成功

与案例6同动作、同手机手持侧，手表侧不同

![时间图](assets/04_p03_BoxingAlternateArms_rw_rh_handheld_g01.png)

[播放位置预测示意](assets/04_p03_BoxingAlternateArms_rw_rh_handheld_g01_positions.mp4)

## 05 p04 胸前交叉手臂：持续失败

与案例1相同动作和佩戴，展示持续手机错误

![时间图](assets/05_p04_ArmsCrossingAcrossTorso_lw_lp_screen_in_g01.png)

[播放位置预测示意](assets/05_p04_ArmsCrossingAcrossTorso_lw_lp_screen_in_g01_positions.mp4)

## 06 p03 交替出拳：混合失败

展示预测随时间变化，不能仅用片段投票掩盖

![时间图](assets/06_p03_BoxingAlternateArms_lw_rh_handheld_g01.png)

[播放位置预测示意](assets/06_p03_BoxingAlternateArms_lw_rh_handheld_g01_positions.mp4)
