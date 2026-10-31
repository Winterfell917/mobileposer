# 开发文档审计记录（2026-10-31）

## 覆盖范围

本轮在约 24 GB 项目上重新执行文件盘点；当前可见约 8,003 个普通文件、204 个 Python
文件、21 个 YAML、459 个 `.pt` 和 5,401 个 `.npz`。审计内容包括：

- Python 模块的定义、导入、命令行入口和路径依赖扫描；
- 当前位置分类训练、数据、评估、分析及模型代码的重点阅读；
- 原 MobilePoser 配置、数据、网络、训练、评估和实时入口阅读；
- Week1/Week2/Week3 历史实验模块与配置字段盘点；
- p01 真实片段的 `labels.pt/meta.json/quality.json` schema 抽样反序列化；
- 现有 checkpoint、固定索引和 normalization 的字段检查；
- registry、报告、软链接、Git 忽略规则和复现入口核对。

## 边界

“阅读整个项目”在这里指全量文件与源码结构盘点、关键协议核读和二进制格式检查，不表示
人工逐帧查看了 24 GB 数据，也不表示逐行审计了 `articulate/Aplus` 等所有第三方/历史
实现。大型 `.npz/.pt` 未全部展开，GUI、Apple/Noitom 硬件、Unity 和所有历史 checkpoint
未逐一实际运行。

## 产出

新增开发文档索引、当前状态、上手、环境、架构、模块参考、接口契约、配置、文件管理、
数据接入、实验管理、开发流程、测试、编码、Git、汇报、故障排查、数据治理、备份恢复、
术语和 ADR 模板；新增 `CONTRIBUTING.md`、`AGENTS.md` 和文档链接检查器。

审计还发现并修复 p02 新模块中的旧顶层导入，以及会把默认分析结果写进源码包的问题。

## 验证

- `tools/validate_docs.py`：维护范围内 Markdown 本地链接全部存在；
- `tools/validate_project_layout.py`：固定 split、p02 身份、配置和软链接通过；
- 当前主线 CLI help 和修改模块编译通过；
- `git diff --check` 通过。

后续若增加数据 schema、稳定 API、目录或实验协议，应同步更新相应文档和本记录日期，
而不是只修改 README 的单段说明。
