# 实验管理

## 四层身份

1. 数据版本：原始/导出数据是什么。
2. split：哪些片段用于 train、val、test。
3. run：一次具体训练，包含 seed、超参数和代码 commit。
4. analysis：引用多个 run 的比较，不产生新的模型身份。

四层不能只靠目录名隐式关联。

新八组合实验还需让四层身份中的位置协议和类序一致，参见
[接口契约](interfaces.md#标签与槽位)。旧四组合结果只表示手机口袋识别能力，
不能直接和八组合总准确率比较；如做共同子集比较，须显式统一真值和预测空间并报告覆盖率。

## 创建新 run

1. 从最接近的配置复制，修改唯一 experiment/run ID。
2. 核对数据版本、split、缓存和 normalization。
3. 使用全新的 `run_dir/ckpt_dir/log_dir`。
4. 运行布局检查和数据 dry-run。
5. 从头训练；完成后评估固定验证集。
6. 在 `registry/experiments/` 登记 checkpoint 和指标。

## 续训

只有以下条件全部成立才能使用 `--resume`：模型结构、输入维度、数据缓存、split、
normalization 和优化目标均与原 run 一致。续训属于同一 run；任何一项改变都应新建 run。

## 公平对照

IMU-only 与 IMU+UWB 对照至少固定：

- 同一 train/val 窗口身份和顺序；
- 相同 seed、epoch、优化器和模型容量（除输入维度）；
- 各自仅由训练集计算的 normalization；
- 相同 checkpoint 选择规则；
- 相同评估窗口分母。

多 seed 结论同时报告均值、离散程度和逐 seed 结果；三折实验不要把不同验证折的最佳
checkpoint 当作一个部署模型。

## 指标最低集合

- watch accuracy、phone accuracy、joint accuracy；
- 协议对应的联合混淆矩阵（旧口袋 4×4，新八组合 8×8）及完整类序；
- sequence majority-vote accuracy；
- 各佩戴组合、动作、朝向的样本数和准确率；
- paired 错→对、对→错、净收益；
- 训练/验证 loss 曲线；
- 外部测试协议审核与有效窗口覆盖率。

八组合还需手机 4×4、手表 2×2 混淆矩阵，以及左右侧／手持与口袋类型的分解。
双设备都错是统计状态，只有两侧同时镜像且手机类型不变时才计为完整镜像错误。

## 结果解释

先写理论预期，再看现象。例如 UWB 理论上更容易区分单设备位置错误，而完全镜像配置的
距离可能接近。应比较“条件修正率”，不能只比较错误数量。若现象与逻辑不符，依次检查
数据、窗口配对、归一化、checkpoint 对应和模型是否过拟合。

## 实验结束条件

一个 run 只有在配置快照、manifest、best/last checkpoint、完整日志、评估指标和登记表
都存在时才算完成。临时终端输出不是实验记录。
