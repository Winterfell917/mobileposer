# 当前项目状态

## 研究问题

目标是在用户不执行专门 T-Pose、系统事先不知道设备位置的情况下完成动作捕捉。当前
主线先解决设备位置识别：Apple Watch 限定在左/右腕，iPhone 限定在左/右大腿口袋。
模型输入是两台设备的加速度、朝向以及可选的设备间 UWB 距离。

## 当前有效结论

- p01 同人验证中，IMU+UWB 相对 IMU-only 的提升在多 seed 和录制组交叉验证中总体为正。
- p02 跨人测试中，UWB 的相对增益仍为正，但绝对准确率明显偏低，说明跨人泛化是当前
  主要瓶颈。
- 错误主要集中在手机左右口袋判断。不能只比较总准确率，应使用同一窗口的错→对、
  对→错转移和四类混淆矩阵解释 UWB 的作用。
- 目前只有 p01 参与训练；不能把现有结果表述为具有充分的人群泛化能力。

精确数字和模型对应关系以 `registry/experiments/position.yaml` 及其引用的指标文件为准，
不要从 PPT 截图或目录名称反推实验身份。

## 当前主线与历史实现

- 当前主线：`mobileposer_research/position/`
- 当前配置：`configs/position/`
- 原 MobilePoser：`mobileposer/`
- 历史合成位置分类、外参和级联：`experiments/week1_pos_cls`、
  `experiments/week2_rot_ext`、`experiments/week3_pos_rsb`

历史目录仍是部分 checkpoint 和分析的依赖，不等同于“可删除旧代码”。新工作不要再创建
`week4/week5`，而应进入当前研究包、`runs/`、`analyses/` 和登记表。

## 当前优先级

1. 扩充受试者，建立训练人员与完全独立测试人员的明确边界。
2. 分析 UWB 在不同人员、体型、动作和同侧/异侧配置下的分布漂移。
3. 将模型结构实验与数据/划分实验分开，保持可归因性。
4. 在位置识别稳定后，再推进位置→外参→MobilePoser 的真实数据级联。

## 已知技术债

- 原 MobilePoser 部分模块依赖“从 `mobileposer/` 目录运行”的顶层导入方式。
- `requirements.txt` 较老且同时列出 `lightning` 与 `pytorch-lightning`，需要在升级前单独
  建立环境锁定与兼容性实验。
- 历史输出仍在 `experiments/**/outputs`，尚未全部物理迁入 `runs/`。
- 历史 `real_uwb_index.pt` 中的 `raw_root` 是旧绝对路径元数据；当前加载以配置中的
  `data/raw/real_uwb/p01` 为准，不能直接依赖该旧字段。
