# p01/p02/p03/p05跨人及跨动作实验（2026-12-07）

最新主方案已调整为[八组动作轮换留出](eight_action_group_generalization_2026-12-07.md)，
覆盖全部十种动作、32个人员/动作组合，复用本页挥手和抬腿的8个模型。本页原三组方案
及数值保留为历史实验；新的动作泛化主表请使用八组方案结果，不覆盖或混写旧汇总。

## 目的与范围

用户要求另建实验：在p01、p02、p03、p05中轮换三人训练、一人测试；p04永远作为边界测试，
不进入归一化、选模或训练。p04存在较低的大腿侧面口袋这一已知条件变化，不自动认定其数据错误。
沿用已清洗八组合数据、3秒/30Hz窗口、0.5秒步长、seed42和原BiLSTM结构；仅共同yaw增强，
手机朝向增强明确为none。现有五折结果和原始/清洗片段均不覆盖。

## 冻结实验设计

1. `same_actions`：4个外层人员划分，三名训练人员的全部动作，测试剩余人员全部动作。
2. 跨动作：每组在三名训练人员中仅使用非留出动作；测试留出人员的留出动作（主结果），
   同时报告其已见动作（辅助结果）。默认动作组如下：

| 留出组 | 留出动作 | 训练动作数 | 外层模型数 |
|---|---|---:|---:|
| waving | WavingLeft、WavingRight | 8 | 4 |
| leg_raises | LeftLegRaises、RightLegRaises | 8 | 4 |
| walk_box_squat | WalkingStraight、BoxingAlternateArms、Squats | 7 | 4 |

用户已明确第三组只留出直线行走、交替出拳、深蹲。原remaining_six计划未训练，保留为已废弃计划；
正式入口为`suite_approved_manifest.json`，第三组冻结清单位于`protocol_revision_01/`。
左右成对动作共同留出，避免仅将左右版本互换称为跨动作。三组含2/2/3种动作，分别报告。双臂抬起、交叉手臂、开合跳始终可用于训练；
本实验并未将全部十种动作都作为未见动作测试。

## 选模与最终训练

| 外层测试 | 最终训练 | 内层验证 | 内层训练 |
|---|---|---|---|
| p01 | p02+p03+p05 | p02 | p03+p05 |
| p02 | p01+p03+p05 | p03 | p01+p05 |
| p03 | p01+p02+p05 | p05 | p01+p02 |
| p05 | p01+p02+p03 | p01 | p02+p03 |

内层仅使用允许训练的动作，最多60轮，按验证联合准确率第一次达到最大值的轮次选定E。
随后重置模型与优化器，用三人全部允许动作、重新计算的三人训练归一化，从头训练E轮。
最终使用`final.pt`，不使用外层测试人员或p04早停；最终阶段无验证集，CSV验证指标留空，
不把空验证伪报为0准确率。内层是单次固定人员划分，不宣称完整嵌套CV。

总计16个最终模型、16个内层选模训练。第三组入口为
`python -m tools.eight_generalization_revision run --job walk_box_squat/test-p01 --device cuda:0`。所有超参数固定，不看测试结果更换配置。

## 每个模型的评测

- 留出人员：`test_all`；跨动作另有`test_unseen`主结果与`test_seen`辅助结果。
- p04：`p04_all`；跨动作另有`p04_unseen`和`p04_seen`。p04指标在各模型下重复出现，
  不能当作多个独立人员或将窗口重复计入主测试分母。
- 指标：手表/手机/联合准确率、八组合召回率、片段投票、混淆矩阵、按动作/组合/片段明细。
- p04额外按真实口袋与真实手持分开统计，均仍为手机四分类和联合准确率。
- 跨动作增量对照：将`same_actions`模型在同一留出动作窗口上的结果，与相应跨动作模型比较。
  测试窗口身份必须一致；注意训练数据量也减少，不能将下降全部归因动作语义本身。
- 不把数学yaw增强当成新真人录制；窗口重叠，报告片段数，不用窗口数计算独立样本置信区间。

## 产物与复现

统一实验目录：`runs/position/position-eight-p1235-generalization-yaw-s42-20261207-v1/`。

```
<统一实验目录>/
  suite_manifest.json            # 原计划保留
  suite_approved_manifest.json   # 正式批准计划
  source_inventory.json
  <same_actions|waving|leg_raises|walk_box_squat>/test-pXX/
    selection/                  # 两人训练、一人验证
    selection_decision.json      # 冻结轮数及来源
    final/                      # 三人全部允许数据重新训练
    evaluations/<评测角色>/
    execution_provenance.json
    source_snapshot.tar.gz
    verification.json
  comparison/                   # 完成后汇总表和图
```

配置：`configs/position/eight_p1235_yaw_20261207_v1/`；冻结划分：
`registry/splits/eight_p1235_yaw_20261207_v1/`；独立缓存：
`data/processed/position/eight_p1235_generalization_yaw_s42_20261207_v1/`。

入口：`python -m tools.eight_generalization_cv prepare`（拒绝覆盖）；
`python -m tools.eight_generalization_cv run --job same_actions/test-p01 --device cuda:0`。
最终配置在内层结束后由模板生成，E固定于首次外层评测之前；模板不可用于直接训练。
所有数据依据现有清洗split载入，不扫描原始数据总目录重划分。审计全部清单身份、有效窗口数、
动作隔离、人员隔离和来源哈希；同一物理录制不跨训练与评测。

## 当前状态

16个最终模型和16个内层选模训练已全部完成，逐实验`verification.json`均通过。
同动作测试人员等权联合准确率85.91%；未见挥手63.71%、未见抬腿84.94%、未见走路/出拳/深蹲58.66%。
同窗口对照相对全动作训练分别下降26.00、5.20、17.46个百分点。
完整结果见[结果总览](../runs/position/position-eight-p1235-generalization-yaw-s42-20261207-v1/README.md)。现有人员数据已被分析过，本实验属于开发阶段泛化评测，
不宣称全新盲测。新人员最终外部测试仍应在方法确定后另行开展。
