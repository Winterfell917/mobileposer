# 八组合位置分类的 Transformer 对照

已实现模型与四折配置。真实数据训练待执行。

[Transformer](../../mobileposer_research/position/models/pos_transformer.py) 把每帧作为一个 token。
输入依次为手表加速度与旋转矩阵、手机加速度与旋转矩阵、UWB 米制距离，共 25 维。
使用与 BiLSTM 相同的预处理和完整窗口。线性投影、ReLU、dropout 后加固定正弦位置编码，
经过两层全窗口自注意力编码器、LayerNorm 和时间均值池化。每层 4 头、宽度 128，
前馈宽度 1024，GELU，dropout 0.3。选择前馈宽度时考虑了参数量可比性，
Transformer 有 664,070 个参数，128 hidden 双向 LSTM 有 664,326 个，计算量和延迟仍需实测。

沿用双头交叉熵。模型按手表、手机顺序返回 logits。对每个头分别取 argmax，
手表索引 0、1 对应左腕、右腕，手机索引 0 至 3 对应左袋、右袋、左手持、右手持。
联合编号为 4 × 手表索引 + 手机索引。未指定 architecture 的原配置继续使用 BiLSTM。

[模型配置](../../configs/position/eight_transformer_s42_v1/model.yaml) 是模型覆盖项，
由[四折入口](../../tools/eight_transformer_cv.py)合并到原 same_actions 各阶段配置。
先在仓库根目录执行以下命令，dry-run 只检查冻结划分和模型构建。

```bash
python -m tools.eight_transformer_cv dry-run
python -m tools.eight_transformer_cv prepare
python -m tools.eight_transformer_cv run --device cuda:3
```

prepare 需要原清洗片段及登记清单，输出使用独立目录，已存在时拒绝覆盖。
遵循[原跨人协议](../eight_p1235_generalization_2026-12-07.md)，seed42，30 Hz，90 帧，
步长 15 帧，仅共同 yaw 增强。p01、p02、p03、p05 轮换留出，
内层两人训练、一人验证选择轮数，再用三人从头重训，p04 单列。
主指标为四名测试人员等权联合准确率。该对照固定原训练策略，未分别优化两个架构的超参数。
