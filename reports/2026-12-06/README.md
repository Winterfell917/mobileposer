# 2026-12-06 组会展示素材

本次只展示人体共同yaw增强后的五折IMU+UWB位置分类结果，不包含手机朝向增强实验。

- [人体姿态估计与分类：五个完整案例](yaw_pose_cases_v1/README.md)
- [人体渲染视频播放页面](yaw_pose_cases_v1/index.html)
- [新交付RSB的核查报告](../../analyses/position-eight-rsb-audit-2026-12-06-v1/README.md)
- [案例说明、成功与失败片段、时间图](yaw_only_cases_v2/README.md)
- [本地播放页面](yaw_only_cases_v2/index.html)
- [案例指标表](yaw_only_cases_v2/tables/selected_cases.csv)
- [模型来源与总体五折结果](../../docs/eight_class_subject_cv_2026-12-06.md)

`yaw_pose_cases_v1`使用新交付RSB，将有标定的口袋案例送入旧MobilePoser估计姿态，
与冻结分类模型的真实输出并排展示。姿态输入使用真实位置与RSB，不是免标定端到端结果。
没有真人视频或全身姿态真值，且部分动作估计幅度偏小，不能由动画宣称准确动作还原。
`yaw_only_cases_v2`保留原分类示意图与六个案例，其人体轮廓是静态位置示意。

生成入口：`python -m tools.build_yaw_case_gallery --output reports/<date>/<new-version>`。
脚本位于`tools/`，沿用仓库路径解析；每个案例仅用其受试者作为独立测试的那一折模型。
当前正式版本为`yaw_only_cases_v2`；`yaw_only_cases_v1`是字体/视频编码检查时的未完成草稿，不用于展示。
