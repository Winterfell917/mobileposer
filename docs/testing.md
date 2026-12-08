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

## 旧口袋协议不可破坏不变量

- p01 默认折：231 clips、4,975 train windows、2,535 val windows。
- p02：88 clips、2,959 个完整 IMU+UWB 窗口。
- 特征顺序和四类联合编码保持不变。
- p02 不进入 p01 train/val/normalization。
- 新入口不自动覆盖或续训已有 run。
- 旧兼容入口和配置软链接不失效。

## 八组合实现的验收要求

位置契约见 [接口说明](interfaces.md#标签与槽位)。`tests/test_eight_placement.py` 验证
2×4 八种组合完整、同侧合法、手持不映射为口袋／腕部槽位；检查
`4*y_watch+y_phone` 编解码、[B,2]/[B,4] 输出、8×8 混淆矩阵及完整镜像子集定义。
新旧协议错配要明确拒绝，旧 pocket checkpoint 的预测和指标保持可复现。

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m unittest discover -s tests -v
```

八类测试在临时目录生成全部八种佩戴的模型坐标导出，运行缓存构建、1 epoch CPU
训练、验证集评测；另检查反向传播、默认二分类模型严格权重兼容、旧权重拒绝加载到
新协议、split 重复／泄漏及越界路径。临时数据验收不代表真实训练或泛化结果。

## 数值测试注意事项

口袋翻转增强的几何与统计验收见`tests/test_phone_augmentation.py`：右乘旋转的SO(3)性质、
`R F (F.T a_S)=R a_S`、与共同yaw组合、手持排除、窗口内固定、标签/UWB不变，
以及解析归一化与四yaw×四翻转显式枚举的一致性。`test_eight_placement`还覆盖带该增强的
临时八类构建→训练→评估链路。五折实测保存identity重新推理混淆矩阵一致、四视图手持预测不变的检查结果。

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

### Train-all重训和动作留出评测

`python -m unittest tests.test_selection_and_frozen_eval`验证：默认选模必须有验证样本；
全数据固定轮数重训必须声明选轮来源且无验证样本；评测白名单拒绝重复、路径越界和混入训练成员，
只加载指定动作。完整实验还核对清洗窗口数、训练/测试人员及动作隔离、来源和checkpoint哈希。
