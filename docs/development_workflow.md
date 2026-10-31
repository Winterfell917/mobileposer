# 开发工作流

## 开始任务前

```bash
git status --short --branch
git log --oneline -5
python tools/validate_project_layout.py
```

确认工作树中已有修改的归属，不覆盖未提交的用户工作。

## 修改代码

- 当前主线写入 `mobileposer_research`，历史路径只放薄兼容层。
- 使用包内绝对导入，例如 `from mobileposer_research.position...`。
- 项目相对路径通过 `resolve_path`，不要新增 `parents[4]` 或依赖当前工作目录。
- 函数边界标注张量形状、坐标系和单位。
- 先保留行为，再做结构优化；模型和统计口径变化必须单独提交/实验。

## 常见任务流程

### 新模型结构

新类→单元形状测试→旧模型 baseline→新配置和新 run→同 split 多 seed→登记分析。

### 新数据特征

更新数据契约→新缓存版本→检查 normalization→新 `input_dim`→新模型/run→消融实验。

### 新受试者

按 [数据接入流程](data_onboarding.md) 完成审核和登记；不得只把文件夹加入扫描路径。

### 新分析

在 `analysis/` 写可重复脚本，读取 experiment registry 或显式清单；输出到独立
`analyses/<analysis_id>`，不要按模糊目录名猜 checkpoint。

## 完成任务前

```bash
python tools/validate_project_layout.py
python tools/validate_docs.py
git diff --check
git status --short
```

按风险补充 dry-run、checkpoint 加载、单 batch 推理或完整评估。最后更新文档、登记表和
复现命令。

## 提交拆分

推荐把“纯移动/兼容层”“行为变化”“数据/配置变化”“生成结果”“文档”拆成可审阅的
提交。若一次迁移必须同时发生，验收报告应明确哪些文件只是重命名，哪些改变了行为。
