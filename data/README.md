# Data catalog

`raw/` 保存下载数据和采集端导出；`processed/` 保存可重建的预处理结果。数据身份、
片段清单和校验值由 `registry/datasets/` 管理，训练/验证划分由
`registry/splits/` 管理。

真实 UWB 数据：

- `raw/real_uwb/p01`：当前训练与同人验证数据，231 条片段。
- `raw/real_uwb/p02/test_p02`：独立受试者测试，88 条片段、2,959 个有效窗口。
- `raw/real_uwb/legacy_eval`：早期位置分类评估数据，作为历史协议保留。

每个当前录制片段以 `labels.pt`、`meta.json`、`quality.json` 为一组。`labels.pt`
保存的是采集端导出的模型坐标数据，不是完整原生传感器流。不要只移动其中一个文件。

禁止通过扫描整个 `raw/real_uwb` 来重建旧划分。p01 配置固定到 p01 根目录，并引用
冻结的片段清单；新增受试者不会自动进入旧实验。
