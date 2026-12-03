# 模块参考

这是面向导航的模块目录，不替代源码 docstring。标记“历史”的模块仍可能被 checkpoint、
报告或级联引用。

项目位置目标为手表双腕、手机双手／双大腿口袋，共八组合；下面现有位置分类运行模块
仍实现旧四组合口袋任务。位置协议以 [接口契约](interfaces.md#标签与槽位) 为准，
不要从模型名称或 25 维输入推断已具备手持分类能力。

## 当前研究包

| 模块 | 职责 |
|---|---|
| `mobileposer_research.common.paths` | 项目根和相对路径解析 |
| `position.data` | 标签、旋转、特征和配置通用函数 |
| `position.data.live` | 真实片段读取、有效窗口、stats、DataLoader |
| `position.data.pos_dataset` | AMASS/IMUPoser 合成位置与级联数据集 |
| `position.data.uwb` | 基于 SMPL 顶点的合成 UWB 与噪声 |
| `position.models.pos_classifier` | 手表/手机双头 BiLSTM 分类器 |
| `position.models.rot_extrinsic_dual` | 双设备 `R_SB` 回归器（历史级联复用） |
| `position.train` | 训练、best/last checkpoint、run manifest |
| `position.evaluate_real` | 真实固定 split 的协议审核与评估 |
| `position.evaluate_p02` | p02 外部测试与同窗口转移 |
| `position.evaluate` | AMASS/IMUPoser/legacy live 综合评估 |
| `position.cascade_pose` | 位置→外参→MobilePoser 级联工具 |
| `position.analysis.*` | 多 seed、三折、回退重合和图表 |

## 原 MobilePoser

| 模块 | 职责/注意事项 |
|---|---|
| `config.py` | 上游路径、训练超参数、数据集和传感器常量 |
| `data_process_mocap.py` | AMASS、DIP、TotalCapture、IMUPoser 预处理 |
| `data_mocap.py` | `PoseDataset`、padding 和 Lightning DataModule |
| `models/net.py` | `MobilePoserNet`，组合姿态、关节、速度和足接触模块 |
| `models/{poser,joints,velocity,footcontact}.py` | 四个子网络 |
| `train_mocap.py` | 上游训练入口 |
| `eval_mocap.py` | 上游/改造的离线评估 |
| `combine_weights.py` | 合并子模块 checkpoint |
| `livedemo.py` | Noitom/Apple 实时动捕和 Unity viewer |
| `apple_sensor/` | UDP 接收和旧校准实现；含平台相关依赖 |
| `TicOperator*`, `model_tic.py`, `data_tic.py` | TIC 校准研究代码 |
| `articulate/` | SMPL、旋转数学、评估器与多种 viewer |
| `Aplus/` | 历史训练/工具框架 |
| `smpl/basicmodel_m.pkl` | 参数人体模型资源 |

## 历史实验

### `experiments/week1_pos_cls`

基于合成 AMASS/IMUPoser 的早期设备位置分类。特征协议是加速度＋由朝向导出的角速度
12 维，与当前 `a_M+R_MS(+UWB)` 不同，结果不能直接合并。

### `experiments/week2_rot_ext`

已知设备槽位条件下估计安装外参。包含单设备/双设备模型、Haar/欧拉偏移协议、下游
位置与姿态评估以及 Unity 可视化。

### `experiments/week3_pos_rsb`

三步级联：位置分类→双设备外参→MobilePoser。含合成协议、消融、Pyrender 可视化和历史
报告脚本。`pos_cls+uwb` 下当前只应保留兼容入口、历史 README 和输出。

## 工具、登记和材料

| 目录 | 职责 |
|---|---|
| `tools/` | 项目清单、split 冻结、布局与文档检查 |
| `registry/` | 数据/split/run/migration 的机器可读身份 |
| `configs/` | 当前可运行配置 |
| `reports/` | 日期化 PPT、生成脚本和最终素材 |
| `runs/` | 单次训练（生成内容默认忽略） |
| `analyses/` | 跨 run 汇总与外部测试输出 |

## 查找入口

```bash
rg -n 'def main\(|ArgumentParser\(' --glob '*.py'
rg -n '^class |^def ' mobileposer_research mobileposer experiments
rg --files -g '*.yaml' -g '*.json'
```
