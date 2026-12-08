# 系统架构

## 研究流水线

```text
Apple Watch / iPhone 录制导出
        │
        ▼
数据协议审核与有效窗口构建
        │
        ├── IMU-only: a_M + R_MS
        └── IMU+UWB: a_M + R_MS + distance_m
        │
        ▼
目标位置分类：手表左/右腕、手机左/右手或左/右大腿口袋
        │
        ▼
外参估计：R_SB（历史 Week2/Week3 级联）
        │
        ▼
校准后的 MobilePoser 输入
        │
        ▼
SMPL 姿态与平移
```

当前位置分类是主线；外参和动捕级联仍主要属于历史/实验性实现。
真实位置分类已支持图中的八组合；现有训练权重与历史级联仍属于四组合口袋协议。
八组合的标签、分类头和槽位适配边界见 [接口契约](interfaces.md#标签与槽位)。

## 当前代码分层

### `mobileposer_research.common`

提供稳定的项目根目录与相对路径解析。当前只包含路径层，后续通用标签、manifest 和指标
工具应优先放在这里，而不是复制到不同实验目录。

### `mobileposer_research.position.data`

- `live.py`：真实 Apple Watch/iPhone 导出的读取、有效窗口、归一化和 DataLoader。
- `pos_dataset.py`：AMASS、IMUPoser 合成协议与级联数据集。
- `uwb.py`：合成 UWB、SMPL 顶点距离和 UWB 噪声。
- `build_real_uwb.py`：从真实导出构建固定索引和归一化统计。
- `build_amass.py`、`build_imuposer.py`：历史合成协议缓存。

### `mobileposer_research.position.models`

- `PosClassifier`：输入投影、两层 BiLSTM、时间均值；手表二分类，手机按协议二或四分类。
  默认手机二分类保持旧权重兼容；八组合显式选择四分类，不能直接加载旧手机头。
- `RotExtrinsicDualNet`：历史级联使用的双设备外参回归器。

### 训练、评估与分析

- `train.py`：训练、checkpoint、日志和 run manifest。
- `evaluate_real.py`：固定真实划分审核与评估。
- `evaluate_p02.py`：独立 p02 多 seed 配对测试。
- `evaluate.py`：合成 AMASS/IMUPoser 及历史 live 协议评估。
- `analysis/`：多 seed、三折、错→对/对→错和曲线汇总。

## 原 MobilePoser

`mobileposer/` 保留上游模型、数据处理、Apple 设备接入、TIC、SMPL/articulate 和动捕
训练代码。其输入通常是稀疏 IMU 特征，输出 SMPL 姿态、关节、速度和足接触。部分模块
仍使用顶层 `from config import ...`，调用前要核对工作目录和 `PYTHONPATH`。

## 历史实验依赖关系

```text
week1_pos_cls          位置分类基线
       │
week2_rot_ext          已知/条件位置下的 R_SB
       │
week3_pos_rsb          位置 → R_SB → MobilePoser 级联
       │
pos_cls+uwb            后续真实 UWB 主线的历史落点（现已迁出源码）
```

历史 checkpoint 的参数名不能随意改变。若重构模型类，必须先做同一 checkpoint、同一输入
逐窗预测一致性测试。
