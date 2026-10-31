# 历史实验边界

`week1_pos_cls`、`week2_rot_ext`、`week3_pos_rsb` 不是简单的过期周报目录：它们分别
承载合成位置分类、外参估计以及级联协议，仍被部分脚本和结果引用。本轮不改模型结构、
统计口径或历史 checkpoint，也不把合成 UWB 结果与真实 UWB 结果合并。

历史 `pos_cls+uwb/outputs` 暂时原位保留。先通过实验登记表固定“配置—索引—归一化—
checkpoint—指标”，后续若物理迁入 `runs/`，必须逐项校验并保留兼容链接。
