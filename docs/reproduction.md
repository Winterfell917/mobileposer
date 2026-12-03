# 关键结果复现入口

在仓库根目录和 `mobileposer` Conda 环境中运行。

本页复现的是既有四组合口袋实验；项目八组合目标及接口见
[数据契约](interfaces.md#标签与槽位)。下面命令不声明支持手机手持类别。

仅审核冻结划分，不写缓存：

```bash
python -m mobileposer_research.position.data.build_real_uwb \
  --config configs/position/real_uwb.yaml --dry-run
```

新目录从头训练（若目录已有内容会拒绝覆盖）：

```bash
python -m mobileposer_research.position.train \
  --config configs/position/real_uwb_fresh_seed42.yaml --device cuda:3
```

明确续训时增加 `--resume`。评估原 seed 42：

```bash
python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb.yaml --split val --device cuda:3
```

旧命令仍由兼容包装器转发到同一实现。实验、checkpoint、指标和 split 的完整对应关系
见 `registry/experiments/position.yaml`。不要用文件名“更新”与否替代登记关系。

p02 外部测试的新默认输出为 `analyses/position-p02-external-test/`：

```bash
python -m mobileposer_research.position.evaluate_p02 --device cuda:3
```

若要复核历史报告而不覆盖原目录，显式指定一个新的 `--output-dir`。

共同朝向增强实验使用独立缓存与 run。先构建索引和训练窗口统计：

```bash
python -m mobileposer_research.position.data.build_real_uwb \
  --config configs/position/real_uwb_p01_g12_g3_yaw_s42_v1.yaml --dry-run
python -m mobileposer_research.position.data.build_real_uwb \
  --config configs/position/real_uwb_p01_g12_g3_yaw_s42_v1.yaml
```

随后从头训练并评估未增强的 group 3：

```bash
python -m mobileposer_research.position.train \
  --config configs/position/real_uwb_p01_g12_g3_yaw_s42_v1.yaml --device cuda:3
python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb_p01_g12_g3_yaw_s42_v1.yaml --split val --device cuda:3
```

独立 p02 测试与 seed 42 旧 UWB 模型的同窗口配对分析：

```bash
python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb_p01_g12_g3_yaw_s42_v1.yaml \
  --split live --live-dir data/raw/real_uwb/p02/test_p02 \
  --output-dir runs/position/position-real_uwb-yaw-p01-g12_g3-s42-v1/evaluations/p02-external \
  --device cuda:3
python -m mobileposer_research.position.analysis.evaluate_shared_yaw \
  --output-dir analyses/position-shared-yaw-s42-2026-11-23-v2 --device cuda:3
```

显式 `--output-dir` 的评估与分析脚本均拒绝覆盖已有输出；复跑时应指定新的目录。
正式结果及解释见
[本轮评测](shared_yaw_aug_evaluation_2026-11-23.md)。

额外的、与真实观察结果分开的均匀 yaw 评测视图：

```bash
python -m mobileposer_research.position.data.heading_eval_views \
  --config configs/position/real_uwb_uniform_yaw_eval_views_v1.yaml --dry-run
python -m mobileposer_research.position.data.heading_eval_views \
  --config configs/position/real_uwb_uniform_yaw_eval_views_v1.yaml
python -m mobileposer_research.position.analysis.evaluate_heading_eval_views \
  --config configs/position/real_uwb_uniform_yaw_eval_views_v1.yaml --device cpu
```

缓存位于 `data/processed/position/<dataset_id>/`；新模型逐视图指标位于该训练 run 的
`evaluations/<dataset_id>/`；与原 seed 42 UWB 模型对照位于
`analyses/position-uniform-yaw-eval-views-2026-11-23-v1/`。脚本拒绝覆盖已有缓存和结果；
复跑需在新配置中指定新的版本化 ID/目录。[附加评测报告](shared_yaw_augmented_heldout_eval_2026-11-23.md)。
