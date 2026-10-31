# 快速开始

## 1. 进入仓库并激活环境

```bash
cd /home/caolindong/projects/mobileposer
conda activate mobileposer
```

确认解释器和 GPU：

```bash
which python
python --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
```

当前服务器实际使用过的解释器是 `miniconda3/envs/mobileposer`。原项目 README 推荐
Python 3.9，但现有研究代码也在 Python 3.10 环境运行；不要在没有回归测试时直接升级
Python、PyTorch 或 Lightning。

## 2. 安装本地包

```bash
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` 让 `mobileposer_research` 可以通过模块入口运行。若环境已经安装过，仍
建议在目录结构变化后重新执行一次。

## 3. 先做只读验证

```bash
python tools/validate_project_layout.py
python tools/validate_docs.py
python -m mobileposer_research.position.data.build_real_uwb \
  --config configs/position/real_uwb.yaml --dry-run
```

期望看到 p01 共 231 条片段，默认折为 4,975 个训练窗口、2,535 个验证窗口。

## 4. 评估已有模型

```bash
python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb.yaml \
  --split val --device cuda:3
```

只检查数据协议而不推理：

```bash
python -m mobileposer_research.position.evaluate_real \
  --config configs/position/real_uwb.yaml --split val --audit-only
```

## 5. 从头训练新 run

先复制新实验配置并修改唯一 `run_dir`、`ckpt_dir` 和 `log_dir`，然后运行：

```bash
python -m mobileposer_research.position.train \
  --config configs/position/real_uwb_fresh_seed42.yaml \
  --device cuda:3
```

新入口发现已有 `last.pt` 或非空输出目录时会拒绝混写。只有确认要续训时才能加
`--resume`。

## 6. 最小开发循环

```text
修改代码
→ 运行布局/文档检查
→ 对目标配置做 dry-run
→ 运行小范围评估
→ 检查 git diff 和大文件
→ 更新登记表与文档
→ 提交
```

不要用正式 run 目录做临时调试，也不要为了验证代码而覆盖历史指标文件。
