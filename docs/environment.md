# 环境与依赖

## 环境基线

- 操作系统：Linux 服务器
- 当前常用环境：Conda `mobileposer`
- 主要框架：PyTorch、Lightning、NumPy、SciPy、Matplotlib
- GPU 选择：通过命令行 `--device cuda:N`，不要在源码中临时改全局设备
- 项目根目录：可通过环境变量 `MOBILEPOSER_ROOT` 覆盖；默认从包位置推导

## 依赖分层

| 类型 | 主要依赖 | 用途 |
|---|---|---|
| 当前分类主线 | torch, numpy, PyYAML, tqdm | 训练、数据与评估 |
| 分析绘图 | matplotlib, pandas/scipy（部分脚本） | 图表和统计 |
| 原 MobilePoser | lightning, articulate, SMPL 资源 | 动捕训练与推理 |
| 可视化 | pygame, OpenGL, open3d, pyrender/相关系统库 | 本地渲染与 Unity |
| 优化模块 | cvxopt, qpsolvers, osqp 等 | 物理/优化相关历史模块 |

## 重要资源

- SMPL 模型：`mobileposer/smpl/basicmodel_m.pkl`
- MobilePoser 权重：`checkpoints/weights.pth`
- 原始数据：`data/raw/`
- 处理数据：`data/processed/`

这些资源通常不应重复复制到每个 run。run 的 manifest 应记录引用路径和版本。

## 可复现环境建议

当前 `requirements.txt` 是上游项目依赖集合，不是严格锁文件。后续建议新增经过验证的
`environment.yml` 或锁文件，但应先在新环境完成：

1. 当前位置分类训练和评估冒烟测试；
2. 原 MobilePoser checkpoint 加载；
3. SMPL 前向运动学；
4. 关键绘图脚本；
5. CUDA 与 CPU 结果容差比较。

在完成这些验证前，不要直接替换现有环境或批量升级依赖。

## 路径和代理

代码路径统一通过 `mobileposer_research.common.paths.resolve_path` 解析。临时代理、CUDA
设备等属于运行环境，不应写入配置并提交。敏感信息、SSH 主机和个人绝对路径不得进入
公共文档或实验配置。
