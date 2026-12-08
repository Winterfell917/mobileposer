# 开发贡献指南

开始前先阅读 [开发文档索引](docs/README.md)。当前研究主线位于
`mobileposer_research/position`；`experiments/week*` 是历史实现和兼容入口。

基本规则：

项目统一位置范围为手表左/右腕、手机左/右手或左/右大腿口袋，共八组合。
开发前须区分八组合真实数据链路与旧四组合口袋实验；标签、文件命名及兼容边界见
[接口契约](docs/interfaces.md#标签与槽位)，变更依据见
[ADR 0003](docs/adr/0003-eight-placement-contract.md)。

1. 新代码、配置、数据和 run 按 [文件管理规范](docs/file_management.md) 放置。
2. 不覆盖历史 run，不把新受试者自动加入旧 split。
3. 改变特征、标签、坐标或指标时同步更新 [接口契约](docs/interfaces.md) 和 ADR。
4. checkpoint、数据缓存和大型输出不提交到 Git。
5. 提交前至少运行：

```bash
python tools/validate_project_layout.py
python tools/validate_docs.py
git diff --check
```

研究代码的首要要求是结果可追溯。任何图表或结论都应能定位到数据版本、split、run、
checkpoint、指标文件和代码 commit。
