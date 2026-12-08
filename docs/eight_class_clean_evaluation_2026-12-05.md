# 清洗版八组合位置分类训练与评测（2026-12-05）

已从头完成 seed42 的60轮 IMU+UWB 训练。按 p04 验证集联合准确率选择第12轮权重，
p04 验证联合准确率 **75.33%**，p05 独立测试联合准确率 **83.32%**。
手机仍是主要短板，而且不同受试者的失败类型不同：p04左腕左袋严重失败，p05口袋左右混淆突出。
这是一轮八组合、多训练受试者实验；不能直接与旧四组合、单人训练成绩比较，也不能据此归因清洗或UWB的增益。

## 实验身份和划分

- Run：`position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1`。
- [配置](../configs/position/real_uwb_eight_p01p03_train_p04_val_yaw_max3m_s42_v1.yaml)、[实验登记](../registry/experiments/position.yaml)。
- 数据：`real_uwb_controlled_front_v1_eight_max3m_v1`；[清洗规则](data_onboarding.md#当前使用超过3米窗口清洗版本)。
- [开发集清单](../registry/splits/real_uwb_controlled_front_v1_eight_max3m_v1_development.json)、[独立测试清单](../registry/splits/real_uwb_controlled_front_v1_eight_max3m_v1_external_test.json)。
- 手表二分类：左腕、右腕；手机四分类：左袋、右袋、左手、右手。
- 八组合类序：`lw_lp, lw_rp, lw_lh, lw_rh, rw_lp, rw_rp, rw_lh, rw_rh`。手持不是手机戴在腕上。

| 数据用途 | 人员 | 有效窗口 | 有窗口片段 | 处理方式 |
|---|---|---:|---:|---|
| 训练 | p01–p03 | 19,377 | 372 | 每个训练窗口随机共享yaw旋转；训练数据计算归一化 |
| 验证、选择权重 | p04 | 4,126 | 76 | 不做yaw增强；沿用训练归一化 |
| 独立测试 | p05 | 5,277 | 79 | 不做yaw增强；沿用训练归一化；未用于选权重 |

所有输入窗口为30 Hz、90帧（3秒），步长15帧（0.5秒）。只保留双设备IMU有效且特征有限、
UWB有效的完整窗口；超过3米的选用UWB导致相应窗口剔除。相对于原有效窗口，额外剔除
训练41、验证49、测试5个窗口。验证保留77条片段文件，其中一条没有合格窗口，投票分母为76。

本次评测重新检查了冻结验证索引，p05的79条片段与冻结测试清单完全相符。
全部可切窗口中，p04保留4,126/4,580，p05保留5,277/5,379；其余因原有效性规则或新增3米规则丢弃。
这些分母是数据质量筛选后的覆盖范围，不表示原始每一秒均可推理。

## 训练设置与权重选择

25维输入为双设备加速度、旋转矩阵和一维UWB距离。模型为输入投影、两层双向LSTM
（hidden=128）、时间均值池化、手表二分类头和手机四分类头；dropout=0.3。
使用两头交叉熵之和、AdamW、学习率0.001、weight decay=0.0001、batch size=128，
GPU 3，seed42；从第1轮开始，没有续接旧模型。

第12轮在p04取得最高联合准确率。最后第60轮联合准确率为67.72%，未用于正式评测。
后期训练损失接近零，验证损失偏高且联合准确率波动，提示拟合训练数据后仍有泛化问题。
该现象不能单独定位为标定、UWB、某个动作或人员体型所致。

![训练与验证曲线](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/summary/training_curves.png)

## 总体评测

| 指标 | p04验证 | p05独立测试 |
|---|---:|---:|
| 手表准确率 | 94.06% | 97.74% |
| 手机四分类准确率 | 77.19% | 83.55% |
| 八组合联合准确率 | **75.33%** | **83.32%** |
| 片段多数投票联合准确率 | 76.32%（58/76） | 84.81%（67/79） |
| 八类召回率等权平均 | 75.16% | 83.30% |
| 手机左右侧准确率 | 94.62% | 84.04% |
| 手机手持／口袋类型准确率 | 81.41% | 96.91% |

联合准确率要求两台设备同时正确。序列投票对八组合预测ID取众数；票数相同取较小ID。
手机左右侧忽略手持／口袋差异，手机类型忽略左右差异，两者不能替代手机四分类准确率。
p04用于选权重，p05为独立人员；p05高于p04不构成数据泄漏证据，也不说明对任意新人员均有同样表现。

| 窗口错误类型 | p04 | p05 |
|---|---:|---:|
| 全对 | 3,108 | 4,397 |
| 仅手机错 | 773 | 761 |
| 仅手表错 | 77 | 12 |
| 两设备都错 | 168 | 107 |
| 其中完整左右镜像错（双错子集） | 88 | 23 |

这是一个模型的错误组成，不是IMU-only与IMU+UWB间的错误转移。尚无本数据版本的配对IMU-only对照，
因此本次不能报告“UWB修复率”或清洗带来的净提升。

## 按佩戴组合检查

下表为各真实组合下的联合准确率，括号内是窗口数。

| 真实组合 | p04 | p05 |
|---|---:|---:|
| 左腕＋左袋 | **4.10%（536）** | 95.17%（725） |
| 左腕＋右袋 | 83.98%（487） | 69.15%（710） |
| 左腕＋左手 | 99.83%（593） | 100.00%（635） |
| 左腕＋右手 | 87.47%（447） | 100.00%（633） |
| 右腕＋左袋 | 66.97%（436） | 65.92%（672） |
| 右腕＋右袋 | 81.68%（573） | **49.03%（618）** |
| 右腕＋左手 | 87.62%（525） | 96.48%（654） |
| 右腕＋右手 | 89.60%（529） | 90.63%（630） |

p04左腕左袋仅22/536窗口全对，其中288个被判为左腕左手。
p05右腕右袋的618个窗口中，315个被判为右腕左袋，303个全对。
p05手机错误868个，其中787个来自真实口袋位置，约90.67%；手机口袋样本上的四分类准确率为71.12%。
这说明不能用“手机整体83.55%”代替口袋识别能力。

![p04八组合混淆](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/summary/p04_validation_joint8_confusion.png)

![p05八组合混淆](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/summary/p05_test_joint8_confusion.png)

图中行是真实类别、列是预测类别；格内为窗口数和行内百分比。
手机4×4混淆图也保存在同一summary目录。按动作、组合和每条片段的数量与指标均见
[条件明细CSV](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/summary/condition_metrics.csv)。
p05深蹲联合准确率58.09%，直线行走98.38%；应继续按动作×佩戴组合拆分，不能据总体动作分数断言原因。

## 质量核查和解释边界

训练/验证/测试均使用清洗版有效窗口，原交付数据和旧实验未覆盖。评测协议审核无错误：
p04评测审核整个开发包449条，p05审核79条。保留的警告为：导出包存有共同时间网格，
没有逐帧原生IMU时间戳，不能据此证明设备间残余时延为零；也不能把3米以内等同于物理测距准确。

保存的验证指标与第12轮checkpoint指标一致，60轮日志完整，p05清单一致。
源代码、配置、缓存、split的训练时指纹经核验未发生变化；见
[核验记录](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/verification.json)。
当前工作树包含未提交实现，run内另存代码快照`source_snapshot_v1.tar.gz`和`execution_provenance.json`，
不能仅凭manifest中的Git commit复原本次实现。

本次仅一个seed、一个独立测试人员；重叠窗口不是独立实验重复。下一步优先复查p04左腕左袋的
标签、放置和坐标条件，再定位p05口袋错误的动作与片段；需要论证稳定性或UWB作用时，另建多seed和
同窗口IMU-only对照。本次没有依据测试分数再调整权重或训练参数。

## 产物与复现

- [最佳权重](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/checkpoints/best_joint_acc.pt)
- [60轮日志](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/logs/train_log.csv)
- [p04完整指标](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/evaluations/p04/metrics_real_val.json)
- [p05完整指标](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/evaluations/p05/metrics_real_live.json)
- [指标汇总CSV](../runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/summary/metrics_summary.csv)

本次训练命令见[接入文档](data_onboarding.md#2026-12-05-受控朝向八组合数据已接入)。
以下为已执行的评测命令。已有评测和summary拒绝覆盖；复评须指定新的`--output-dir`，
重新生成图表须指定新的`--output`。重新训练必须复制配置并更改全部run输出路径。

```bash
python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb_eight_p01p03_train_p04_val_yaw_max3m_s42_v1.yaml \
  --split val --device cuda:3

python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb_eight_p01p03_train_p04_val_yaw_max3m_s42_v1.yaml \
  --split live \
  --live-dir data/processed/position/real_uwb_controlled_front_v1_eight_max3m_v1/external_test \
  --output-dir runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1/evaluations/p05 \
  --device cuda:3

python -m tools.summarize_eight_position_run \
  --run runs/position/position-real_uwb-eight-p01p03-p04-yaw-max3m-s42-v1
```
