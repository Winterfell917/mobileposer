# ADR 0005：口袋手机离散放置朝向增强

- 日期：2026-12-06
- 状态：implemented；训练/评测结果另登记
- 前置：[共同yaw增强](0001-real-uwb-shared-yaw-augmentation.md)、[八组合网络](0004-eight-class-network.md)

## 数据依据

当前清洗导出明确声明 `R_MS=R_MI@R_IS`、`a_M=R_MI@R_IS@user_acc_S`。
333条口袋片段声明screen_in、down；195条手持片段为另一握法，不适用口袋头朝向定义。
设备轴语义参考[Apple Core Motion说明](https://developer.apple.com/documentation/coremotion/cmmotionmanager)。
模型M坐标系Y向上，设备S坐标系不能与M的竖直轴混用。

## 变换

新增 `data.phone_orientation_aug: pocket_flip4`，默认none保持旧配置兼容。
仅手机位置标签0/1生效，2/3手持保持原放置。每次读取训练窗口等概率选择
`I, diag(1,-1,-1), diag(-1,1,-1), diag(-1,-1,1)`，即identity/x180/y180/z180。
四种变换均为SO(3)旋转，不是左右镜像反射；360度不是新姿态。

F定义为新设备轴到原设备轴的旋转，窗口内固定，手机 `R'_MS=R_MS F`；模型坐标加速度a_M不变。
等价的设备坐标加速度满足 `a'_S=F.T a_S`，因此 `R'_MS a'_S=R_MS a_S`。
结合已有整体yaw Q后：手机 `R''_MS=Q R_MS F`，手表 `R''_MS=Q R_MS`，两设备 `a''_M=Q a_M`。
UWB、真实位置标签、有效性、时间轴及窗口成员不变；不把增强后的矩阵写回原始RMI/RSB标定记录。

主评测仍使用未变换的原始验证/测试窗口；额外固定四视图只用于测试稳健性，不参与权重选择。
视图使用变换名，不把数学生成样本误标成真实采集数据或新增受试者。

## 归一化与存放

每折重新计算仅训练窗口的矩统计。均匀yaw使用四个正交角精确积分；翻转是列符号改变，
每个手机旋转元素的一阶矩为零、二阶矩不变。只在口袋窗口对手机朝向一阶矩置零，
其他通道和手持窗口不变，等价于按1/4概率枚举四种翻转，而不会将口袋样本权重放大四倍。
实现已通过显式枚举矩统计的单元测试。

缓存：`data/processed/position/eight_max3m_subject_cv_yaw_phoneflip4_s42_v1/<fold>/`。
新增强元数据写入窗口索引、norm_stats、augmentation_manifest及run config；不同配方缓存/权重禁止混用。
训练：原五折统一父目录的`yaw_phoneflip4_s42_v1/<fold>/`，全部五折重新训练，原结果不覆盖。
五折沿用已冻结split，不改变清洗窗口；第一折也不复用旧模型作为新增强模型。

## 假设与验证边界

该变换假设手机测量点运动不变，不能模拟翻转引起的天线位置/遮挡、口袋约束、杆臂或测距变化。
因此固定翻转视图提高仅支持理想姿态扰动稳健性，不能替代真实朝外/头朝上采集验证。
现有数据和旋转几何足以执行这一已授权方案，不从结果反推或改写物理标签。
