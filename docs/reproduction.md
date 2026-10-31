# 关键结果复现入口

在仓库根目录和 `mobileposer` Conda 环境中运行。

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
