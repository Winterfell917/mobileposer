# 口袋手机朝向增强：五折训练与评测（2026-12-06）

已完成全部五次从头训练、每折60轮，以及原始验证/测试和配对固定翻转评测。
**原始跨人测试联合准确率人员等权82.89%→79.11%（−3.79个百分点）；
口袋子集四种合成朝向视图平均30.81%→70.74%（+39.93个百分点）。**
本次增强获得了翻转鲁棒性，但没有提高原始分布的平均准确率。

## 主对比

旧模型已有共同yaw增强；新模型在此基础上增加口袋手机翻转。其余划分、seed42、模型、
优化器及训练轮数不变，均按各折原始验证联合准确率选checkpoint，不按测试结果挑选。

| 折 | 训练 | 验证 | 测试 | 原始验证：旧→新 | 原始测试：旧→新 | 测试变化(pp) |
|---|---|---|---|---:|---:|---:|
| 1 | p01+p02+p03 | p04 | p05 | 75.33%→72.42% | 83.32%→75.88% | −7.45 |
| 2 | p02+p03+p04 | p05 | p01 | 88.23%→85.03% | 89.87%→75.85% | −14.02 |
| 3 | p03+p04+p05 | p01 | p02 | 90.41%→87.29% | 79.51%→79.21% | −0.30 |
| 4 | p01+p04+p05 | p02 | p03 | 89.39%→87.15% | 93.50%→90.57% | −2.94 |
| 5 | p01+p02+p05 | p03 | p04 | 94.91%→87.86% | 68.25%→74.02% | +5.77 |

共有28,780个测试窗口、527条有效片段。按窗口合并的联合准确率为84.15%→78.88%，
与上面的人员等权平均口径不同。五折各用一个测试人员，但训练人员有重叠；本次只有一个seed，
不能把重叠窗口或五折当作独立随机重复做显著性结论。

![原始验证和测试](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/comparison/raw_accuracy_comparison.png)

## 翻转鲁棒性

两个模型对完全相同的冻结测试窗口评测，分别使用自身训练归一化。
只翻转口袋手机，手持窗口保持原样；下表仅统计口袋子集，五个测试人员等权。

| 合成视图 | 旧模型联合准确率 | 新模型联合准确率 |
|---|---:|---:|
| 原始identity | 74.05% | 67.58% |
| 设备x轴180° | 1.13% | 71.56% |
| 设备y轴180° | 47.62% | 71.88% |
| 设备z轴180° | 0.45% | 71.96% |
| 四视图等权平均 | 30.81% | 70.74% |

四种视图来自同一批窗口，不能当作四倍独立数据。旧模型在部分翻转上接近失效，新模型表现更稳定；
但identity口袋准确率也下降。固定翻转测试未用于选checkpoint。

![口袋翻转鲁棒性](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/comparison/pocket_flip_robustness_v2.png)

## 实现及验证

- `data.phone_orientation_aug: pocket_flip4`：每次读取训练窗口等概率选identity/x180/y180/z180，窗口内固定。
- 手机姿态右乘设备轴旋转`R_MS F`；已有加速度为模型坐标`a_M`，不因安装翻转而旋转。
  已有共同yaw仍左乘两设备姿态及模型坐标加速度。UWB、标签、有效性和窗口身份不变。
- 手持手机不进行口袋翻转；360°等于identity。每折重新计算训练归一化，保持原始窗口等权。
- 几何、显式枚举统计和临时八类端到端测试已通过。主测评协议审计零错误；
  固定视图identity重新推理的混淆矩阵与主测评一致，手持窗口四视图预测一致。
- 原始清洗片段和全部旧实验文件经过SHA256校验，未覆盖。第四折已训练完60轮后执行器退出143，
  仅恢复评测，保留原训练日志与权重，记录在该折`evaluation_recovery.json`。

几何约定与假设详见[ADR 0005](adr/0005-pocket-phone-orientation-augmentation.md)。
该数学变换不能模拟翻转带来的手机滑动、测量点变化和UWB遮挡，不能替代真实翻转数据。

## 产物与后续判断

- [完整报告及统一实验目录](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/README.md)
- [主评测CSV](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/comparison/fold_metrics.csv)
- [分视图/口袋及手持子集CSV](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/comparison/robustness_metrics.csv)
- [动作、佩戴、片段分层CSV](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/comparison/test_condition_metrics.csv)
- [逐窗口错误转移](../runs/position/position-real_uwb-eight-subject-cv-yaw-max3m-s42-v1/yaw_phoneflip4_s42_v1/comparison/paired_transitions.json)

父目录沿用原五折实验，新增子目录`yaw_phoneflip4_s42_v1`，其中五折分别独立保存checkpoint、
日志、主评测、图表和固定视图预测。缓存位于
`data/processed/position/eight_max3m_subject_cv_yaw_phoneflip4_s42_v1/<fold>/`；增强在线生成，
不另造原始录制片段。

下一步优先用真实朝外/头朝上口袋录制检验收益，并固定新测试方案。
若要调增强概率，使用训练/验证集预先比较，不能反复根据这里的测试分数调参。
本次新旧模型都用UWB，不能据此判断UWB是否有效；联合准确率同时要求两设备正确，
本来就不超过任一单设备准确率。
