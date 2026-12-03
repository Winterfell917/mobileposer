# 编码规范

## Python

- 新代码使用 Python 3.10 可用的类型标注和 `from __future__ import annotations`。
- 公共函数、数据结构和模型类写 docstring；至少说明形状、单位和坐标语义。
- 文件名、模块名、配置键使用小写 ASCII；不要在包名中使用 `+`。
- 显式导入，避免新增 `from ... import *`；旧兼容包装器例外。
- 标签必须按位置协议集中定义，避免复制或混用旧四类与新八类顺序；机器契约见
  `registry/datasets/real_uwb.yaml`，语义见 [接口说明](interfaces.md#标签与槽位)。

## 路径

```python
from mobileposer_research.common.paths import resolve_path
path = resolve_path("configs/position/real_uwb.yaml")
```

不要通过修改 `sys.path`、硬编码个人绝对路径或 `Path(__file__).parents[N]` 获取项目根。

## PyTorch

- 模型输入输出在类 docstring 中写形状。
- `torch.load` 对可信 checkpoint 明确 `map_location`；读取外部不可信 pickle 格式需先做
  安全评估。
- 训练与评估分别设置 `model.train()`/`model.eval()`。
- normalization 和标签在 Dataset 层完成，模型不应偷偷改变特征协议。
- 保存 checkpoint 时包含完整配置和选择指标。

## 错误处理

协议不一致、路径缺失、维度不匹配和 split 泄漏应立即抛错，不要静默 fallback。只有在
协议明确允许时才能回退，例如 UWB 优先 phone、缺失时回退 watch。

## 日志与产物

终端日志用于观察，CSV/JSON/manifest 才是可复现实验记录。生成文件写入 config 指定的
run/analysis 目录，不写入源码包。

## 修改历史代码

先判断是修复当前主线还是复现历史结果。历史代码若必须改动，应记录协议影响并保留旧
结果，不要让旧 checkpoint 在无提示情况下加载不同实现。
