# 术语与符号

| 术语 | 含义 |
|---|---|
| IMU | 惯性测量单元；本项目使用加速度和朝向 |
| UWB | 超宽带测距；当前为手表—手机距离，单位米 |
| LW/RW | left/right wrist，左/右手腕 |
| LP/RP | left/right pocket，左/右大腿口袋 |
| LH/RH | left/right hand，手机在左/右手中；不是腕部佩戴 |
| placement protocol | 位置标签与类序版本；旧四组合口袋与新八组合不可混用 |
| `a_S` | 传感器坐标中的加速度 |
| `a_M` | 模型坐标中的加速度 |
| `R_IS` | 从传感器坐标到惯性坐标的旋转 |
| `R_MI` | 从惯性坐标到模型坐标的旋转 |
| `R_MS` | 从传感器坐标到模型坐标；真实 v3 导出直接保存 |
| `R_SB` | 设备安装外参/传感器到身体部位的旋转（按代码约定理解） |
| joint accuracy | 手表和手机两个头同时预测正确的窗口比例 |
| sequence vote | 同一录制片段所有窗口多数投票后的预测 |
| clip | 一条完整录制片段 |
| window | 从 clip 切出的固定长度时序样本 |
| group | p01 内一次录制/重新佩戴分组，不是受试者 ID |
| split | 明确的 train/val/test 片段集合 |
| run | 一次具体训练实例 |
| analysis | 一个或多个 run 的汇总比较 |
| paired comparison | IMU 与 UWB 在完全相同窗口上的逐窗比较 |
| mirror error | 两设备均左右翻转，手机位置类型不变（LP↔RP、LH↔RH）；八组合的双错状态不等于镜像错 |

旋转矩阵使用列向量语义时，`v_M = R_MI @ v_I`。具体数据版本的坐标约定必须以
`meta.json.convention` 和 [数据协议](data_protocol.md) 为准。
