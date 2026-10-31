# 测试与质量保证

## 检查层级

### L0：静态与结构检查

```bash
python tools/validate_project_layout.py
python tools/validate_docs.py
git diff --check
find -L . -type l -print
```

### L1：导入与 CLI 冒烟

```bash
python -m mobileposer_research.position.train --help
python -m mobileposer_research.position.evaluate_real --help
python -m mobileposer_research.position.evaluate_p02 --help
```

### L2：数据 dry-run

```bash
python -m mobileposer_research.position.data.build_real_uwb \
  --config configs/position/real_uwb.yaml --dry-run
```

核对片段、窗口、标签分布和 normalization 维度。

### L3：checkpoint/单 batch 测试

加载配置、索引、stats、checkpoint，对固定窗口推理，验证 logits 形状和旧/新入口预测
一致。模型重构时应保存固定输入和预期输出，使用严格或明确容差比较。

### L4：完整评估回归

对冻结 p01 验证或 p02 外部测试重新生成指标，比较窗口身份、混淆矩阵和逐窗预测。不能
只看总体准确率“差不多”。

## 当前不可破坏不变量

- p01 默认折：231 clips、4,975 train windows、2,535 val windows。
- p02：88 clips、2,959 个完整 IMU+UWB 窗口。
- 特征顺序和四类联合编码保持不变。
- p02 不进入 p01 train/val/normalization。
- 新入口不自动覆盖或续训已有 run。
- 旧兼容入口和配置软链接不失效。

## 数值测试注意事项

- `model.eval()` 并将 dropout 设为评估状态。
- CPU/GPU 可能存在微小浮点差异，应为连续值设置容差；类别预测应逐窗一致。
- 固定随机种子不保证不同硬件和 CUDA 版本逐位一致。
- 多 worker 数据加载和 GPU 算子可能引入非确定性；需要时显式启用确定性设置并记录。

## 建议后续补充的自动测试

- `tests/test_feature_layout.py`
- `tests/test_label_mapping.py`
- `tests/test_split_manifest.py`
- `tests/test_checkpoint_compatibility.py`
- `tests/test_paired_metrics.py`
- CI 中运行 L0/L1，不在 CI 下载大型数据或训练模型。
