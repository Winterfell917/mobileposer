# 开发文档索引

这套文档服务于当前“无预校准设备位置识别”研究，也保留原 MobilePoser 和历史实验的
维护入口。第一次接触项目时，建议按下面顺序阅读。

统一位置范围：手表左/右腕；手机左/右手或左/右大腿口袋，共八组合。
真实数据链路已有八组合清洗版训练权重，历史结果仍为四组合口袋协议；定义与兼容规则见
[接口契约](interfaces.md#标签与槽位) 和 [ADR 0003](adr/0003-eight-placement-contract.md)。
网络实现与验收范围见 [ADR 0004](adr/0004-eight-class-network.md)。

## 第一次开始开发

1. [项目现状与边界](current_status.md)
2. [快速开始与环境配置](getting_started.md)
3. [系统架构](architecture.md)
4. [接口与数据契约](interfaces.md)
5. [文件管理规范](file_management.md)
6. [开发与实验工作流](development_workflow.md)

## 按工作内容查阅

| 要做的事 | 文档 |
|---|---|
| 理解各目录和研究任务 | [项目地图](project_map.md) |
| 查询所有主要模块职责 | [模块参考](module_reference.md) |
| 维护原 MobilePoser | [原项目维护说明](upstream_mobileposer.md) |
| 配置环境或换服务器 | [环境与依赖](environment.md) |
| 增加受试者或录制数据 | [数据接入流程](data_onboarding.md) |
| 理解坐标、标签、单位 | [数据协议](data_protocol.md) |
| 新建/续训/评估实验 | [实验管理](experiment_management.md) |
| 查配置字段 | [配置参考](configuration.md) |
| 调用 Python 模块或读取产物 | [接口与数据契约](interfaces.md) |
| 写代码、命名和处理路径 | [编码规范](coding_standards.md) |
| 做测试和提交前验收 | [测试与质量保证](testing.md) |
| 提交 Git 或发布可复现版本 | [Git 工作流](git_workflow.md) |
| 生成周报/PPT | [汇报材料工作流](reporting.md) |
| 查看跨人手机错误与UWB分布诊断 | [2026-11-01分析报告](cross_subject_diagnostics_2026-11-01.md) |
| 查看左袋与重点片段的冻结模型干预 | [2026-11-02机制探索](cross_subject_mechanism_2026-11-02.md) |
| 复核跨人评估划分与共同条件基线 | [2026-11-04可比基线](cross_subject_comparable_baseline_2026-11-04.md) |
| 查看受控朝向／标定敏感性复测 | [2026-11-07朝向复测](orientation_sensitivity_retest_2026-11-07.md) |
| 定位常见报错 | [故障排查](troubleshooting.md) |
| 查询缩写和符号 | [术语表](glossary.md) |
| 处理隐私、共享和数据保留 | [数据治理](data_governance.md) |
| 备份或灾难恢复 | [备份与恢复](backup_recovery.md) |
| 复现已有结果 | [复现说明](reproduction.md) |
| 记录重要技术决策 | [ADR 说明](adr/README.md) |
| 理解真实 UWB 训练窗口的共同 yaw 增强 | [ADR 0001](adr/0001-real-uwb-shared-yaw-augmentation.md) |
| 查看共同 yaw 增强训练的正式评测 | [2026-11-23 评测](shared_yaw_aug_evaluation_2026-11-23.md) |
| 查看清洗版八组合跨人训练评测 | [2026-12-05 评测](eight_class_clean_evaluation_2026-12-05.md) |
| 查看五折人员划分训练与成绩对比 | [2026-12-06 交叉验证](eight_class_subject_cv_2026-12-06.md) |
| 查看最新八组动作轮换留出与跨人泛化 | [2026-12-07 八组动作实验](eight_action_group_generalization_2026-12-07.md) |
| 查看跨人同动作基线及原三组动作留出 | [2026-12-07 原泛化实验](eight_p1235_generalization_2026-12-07.md) |
| 理解口袋手机翻转增强及坐标处理 | [ADR 0005](adr/0005-pocket-phone-orientation-augmentation.md) |
| 查看口袋手机增强五折训练与翻转鲁棒性对比 | [2026-12-06 增强评测](eight_class_phoneflip_evaluation_2026-12-06.md) |
| 查看验证集与 p02 的额外冻结 yaw 评测 | [2026-11-23 派生视图评测](shared_yaw_augmented_heldout_eval_2026-11-23.md) |
| 理解额外评测集的身份与限制 | [ADR 0002](adr/0002-frozen-yaw-heldout-evaluation.md) |

## 机器可读登记表

- 数据版本：`registry/datasets/`
- 固定划分：`registry/splits/`
- 实验身份：`registry/experiments/`
- 旧新路径：`registry/migration/path_map.csv`
- 全文件清单：`registry/migration/inventory_2026-10-31.csv`

本轮文档审计的覆盖范围和限制见 [文档审计记录](documentation_audit_2026-10-31.md)。

文档描述当前约定，登记表描述具体对象。两者冲突时，不要自行猜测：先核对代码和登记
文件，再通过 ADR 或提交更新文档。
