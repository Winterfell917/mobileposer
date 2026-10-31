# 原 MobilePoser 维护说明

根 README 的后半部分保留论文原项目说明，但当前仓库的文件名和路径已发生扩展。本文件
记录实际代码入口和维护注意事项，不保证所有历史硬件/GUI 路径在无设备服务器上可运行。

## 路径配置

`mobileposer/config.py` 以源码位置推导仓库根，主要路径包括 `data/raw`、
`data/processed`、`data/checkpoints`、SMPL 模型和 `checkpoints/weights.pth`。

## 历史运行方式

部分上游模块使用 `from config import ...` 和 `from models import ...`，因此更稳妥的历史
调用方式是：

```bash
cd /home/caolindong/projects/mobileposer/mobileposer
python data_process_mocap.py --dataset amass
python train_mocap.py --fast-dev-run
```

支持的预处理 dataset 参数包括 `amass`、`totalcapture`、`imuposer` 和 `dip`。正式训练
前需核对 `config.py` 的组合、数据路径和 GPU。

训练入口参数：

- `--module`：只训练 poser/joints/foot_contact/velocity 中一个模块；
- `--fast-dev-run`：Lightning 冒烟；
- `--finetune`：指定微调数据集；
- `--init-from`：初始化 checkpoint 路径或 scratch。

`combine_weights.py` 将四个子模块组合为一个模型权重。它的历史相对输出路径以
`mobileposer/` 为工作目录，使用前先 dry-run/检查目标目录，避免与仓库根的
`checkpoints/` 混淆。

## 动捕接口

`MobilePoserNet.forward` 接收批量稀疏 IMU 特征，组合输出 SMPL 姿态、关节、速度和足
接触；`forward_offline` 生成离线姿态和平移；`forward_online/forward_frame` 保存时序
状态，换序列前必须调用 `reset()`。

上游默认五个可能 IMU 槽位，每槽位 3 维加速度＋9 维旋转，总输入 60 维。当前位置研究
只使用手表和手机两设备的 24/25 维窗口，不能直接把分类特征送入 MobilePoser。

## 实时和可视化

`livedemo.py` 依赖 GPU、UDP 设备、pygame/Unity viewer 和可能的显示环境；
`apple_sensor/sensor.py` 还包含 `winsound` 等平台相关历史依赖。服务器上的成功 import
不代表硬件链路可用。进行实时测试前应单独记录端口、设备顺序、坐标校准和帧率。

## 修改原则

- 不为了当前分类任务大规模重构上游包。
- 修改输入顺序或模型结构前先保存固定输入/checkpoint 回归结果。
- 新的跨平台设备接入应放入独立模块，不继续扩大旧 `apple_sensor` 的隐式协议。
- 上游训练和当前研究 run 使用不同登记身份，不共用模糊的 `best.pt`。
