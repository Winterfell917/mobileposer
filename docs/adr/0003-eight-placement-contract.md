# ADR 0003：统一手表双腕、手机双手与双大腿口袋的位置契约

- 状态：accepted（位置契约已采用；后续运行实现见 ADR 0004）
- 日期：2026-12-03

## 背景

用户明确要求项目统一为手表左/右腕、手机左/右手或左/右大腿口袋，并要求遵循已有
目录和接口约定。现有位置分类器、导出读取器及多数分析实现的是手机只在口袋的四组合。
直接把旧标签或槽位改成八类会破坏 checkpoint、冻结 split 和历史指标的语义。

## 决策

1. 项目目标为 2×4＝8 种组合，包含同侧两设备。手机手持 LH/RH 不等于腕部 LW/RW。
2. 沿用 `docs/interfaces.md` 作为接口说明，`docs/data_protocol.md` 作为数据说明；
   在现有 `registry/datasets/real_uwb.yaml` 中登记 `placement_protocols`，不另建目录体系。
3. 旧协议 ID 为 `watch_wrist_phone_pocket_v1`；新目标契约 ID 为
   `watch_wrist_phone_hand_pocket_v2`。该版本号是位置协议版本，不是 `labels.pt` schema 版本。
4. 新手机标签按 LP/RP/LH/RH 编为 0/1/2/3，手表仍为 LW/RW 的 0/1。
   新联合编码为 `4*y_watch+y_phone`；旧协议的 `2*y_watch+y_phone` 继续用于旧结果。
5. 新数据、缓存、run 和 checkpoint 应声明位置协议与有序类名。该要求需在八组合
   运行链路实现时落地；单纯在旧 YAML 中写新字段不能使旧代码获得八类支持。
6. 保留历史数据、配置、checkpoint 和日期化报告，不将旧四类实验重写成八类实验。
   已有合成/级联代码和上游 MobilePoser 槽位定义也不因项目目标变更自动扩展。

## 文件与接口影响

沿用已有 `data/raw/`、`data/processed/`、`registry/datasets/`、`registry/splits/`、
`configs/position/`、`runs/position/` 和 `analyses/` 规范。新位置键为
`lw_lp, lw_rp, lw_lh, lw_rh, rw_lp, rw_rp, rw_lh, rw_rh`，与现有路径结构兼容。
不得把手机手持标签整数当作 MobilePoser 骨骼槽位；同侧两设备不能互相覆盖。

## 待实现及验收

- 新版本读取器使用明确物理位置字段，不只靠旧 `model_slots` 猜测手持位置。
- 手机四分类头、训练损失、8×8 联合矩阵、片段投票和标签解码要共同升级。
- 侧别、手持／口袋类型和完整位置错误分别统计；双设备都错不能直接计为镜像错。
- 新旧协议混用必须拒绝或显式迁移；按所有八类、尤其同侧组合验证映射。
- 保持旧 pocket checkpoint 的同输入预测、四类标签及历史指标不变。
- 新建数据和实验版本后再训练，不续接旧二分类手机头的优化器状态。

## 本次变更范围

以下记录契约确立时的范围；后续实现与验收见 [ADR 0004](0004-eight-class-network.md)。

本次统一文档、开发规则与机器可读协议登记，并增加登记一致性校验。
没有扩展模型或加载器、没有修改原始数据、没有重训，也没有生成八类评测成绩。
