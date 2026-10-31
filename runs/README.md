# Runs

新训练统一写入 `runs/position/<run_id>/`。每个 run 至少包含实际配置、
`manifest.json`、checkpoint、训练日志和评估结果。此目录中的生成产物默认不进入
Git；可复现实验身份登记在 `registry/experiments/`。

新入口发现已有 `last.pt` 时不会自动续训，必须显式增加 `--resume`。历史入口为了
兼容旧命令，仍保持原来的自动续训行为。
