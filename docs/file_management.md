# 文件管理规范

## 放置规则

| 内容 | 目录 | 是否进 Git |
|---|---|---|
| 当前研究源码 | `mobileposer_research/` | 是 |
| 原 MobilePoser/第三方依赖 | `mobileposer/` | 已跟踪部分保持原位 |
| 可运行配置 | `configs/` | 是 |
| 原始下载/采集导出 | `data/raw/` | 通常否；已跟踪历史文件不擅自删历史 |
| 可重建处理缓存 | `data/processed/` | 否 |
| 数据、split、实验身份 | `registry/` | 是 |
| 单次训练产物 | `runs/<task>/<run_id>/` | 否 |
| 跨 run 分析 | `analyses/<analysis_id>/` | 汇总表/脚本可跟踪，大型中间文件否 |
| 汇报材料 | `reports/YYYY-MM-DD/` | PPT、脚本、引用图表进入 Git |
| 历史实现 | `experiments/` | 保留；不再增加 weekN |
| 审计和迁移工具 | `tools/` | 是 |
| 开发文档 | `docs/` | 是 |

## 禁止事项

- 不在 Python 包目录里放录制数据。
- 不把 checkpoint、窗口缓存、个人临时输出提交到 Git。
- 不用 `final2`、`new_new`、`latest` 表示版本。
- 不覆盖已有 run，也不把重训 seed42 与原 seed42 混为同一对象。
- 不移动单个 `labels.pt` 而遗漏同片段的 metadata/quality。
- 不扫描“所有受试者总目录”来重建旧 split。

## 命名规范

建议 run ID：

```text
<task>-<modality>-<train_subjects>-<split>-s<seed>-v<version>
position-real_uwb-p01-g12_g3-s42-v1
```

建议 analysis ID：

```text
position-multiseed-p01-g12_g3-20261031
position-p02-external-test-20261031
```

日期一律使用 `YYYY-MM-DD`；机器字段使用小写 ASCII、连字符或下划线，中文用于标题和
说明，不作为脚本解析键。

佩戴组合路径键统一为 `lw_lp/lw_rp/lw_lh/lw_rh/rw_lp/rw_rp/rw_lh/rw_rh`：
前一项是手表左/右腕，后一项是手机左/右大腿口袋或左/右手。`lh/rh` 不得写成手机
`lw/rw`。继续使用既有 `<Action>/<combo>/<clip>` 导出层级及数字片段名到 manifest 的
显式映射，不为新位置建立另一套目录。路径键相同也不代表旧新联合整数相同，
完整类序与协议 ID 见 [接口契约](interfaces.md#标签与槽位)。

八组合运行链路实现后，其配置、缓存及 run 必须使用新版本 ID 并声明位置协议；
不得把现有 pocket-only checkpoint 或缓存原地改名为支持八组合。

## 单次 run 的最低内容

```text
runs/position/<run_id>/
├── config.yaml
├── manifest.json
├── checkpoints/
├── logs/
└── evaluations/<dataset_id>/
```

## 删除与归档

删除前必须回答：是否已登记、能否由源码＋配置＋原始数据重建、是否被报告或其他 run
引用、是否有校验值。默认采用归档或移动到回收站；大型数据清理应单独列候选，不与代码
整理混在同一提交。

## 软链接

软链接只用于明确的兼容路径，必须使用仓库内相对目标。提交前运行：

```bash
find -L . -type l -print
```

无输出才表示没有断链。
