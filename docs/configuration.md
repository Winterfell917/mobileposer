# 配置参考

配置路径均相对仓库根目录解析，也可使用绝对路径。当前真实位置分类配置分为
`experiment`、`data`、`model`、`train` 和 `eval` 五部分。

当前这些可运行配置均用于旧四组合口袋任务。项目目标已扩展为手表双腕、手机双手／
双大腿口袋的八组合，但不能仅向 YAML 增加手机类数就使现有代码支持新任务。
新八组合运行配置须在对应读取器、模型和评测实现后创建，并记录 `placement_protocol`
和有序类名；契约见 [接口说明](interfaces.md#标签与槽位)。现有配置继续复现旧实验。

## `experiment`

| 字段 | 含义 |
|---|---|
| `name` | 人类可读实验名；不能代替唯一 run ID |
| `seed` | Python、NumPy、PyTorch 随机种子 |

## `data`

| 字段 | 含义/约束 |
|---|---|
| `source` | `real_uwb` 或历史 `amass` |
| `subject_id` | 当前真实训练源为 `p01` |
| `raw_real_uwb_dir` | 必须指向单一受试者根目录，不能指向所有受试者总目录 |
| `split_manifest` | 冻结片段清单；旧实验重建时必须提供 |
| `out_dir` | 索引与归一化缓存目录，不等同于 run 输出 |
| `fps` | 当前真实协议为 30 |
| `window_len` | 帧数；当前 90，即 3 秒 |
| `train_stride/test_stride` | 滑窗步长；当前 15，即 0.5 秒 |
| `acc_scale` | 输入构建时的加速度缩放，当前 30.0 |
| `input_dim` | IMU-only 24，IMU+UWB 25 |
| `use_uwb` | 是否把 UWB 放入网络输入 |
| `heading_aug` | `none`（默认）或 `uniform_yaw`；后者仅增强真实训练窗口，共同旋转两台设备的模型坐标 IMU |
| `skip_trial` | 是否忽略 `_trial` 目录 |
| `train_groups/val_groups` | 人类可读分组约束；冻结清单是最终身份来源 |

`input_dim`、`use_uwb` 和 `norm_stats.pt` 维度必须一致。

## `model`

| 字段 | 含义 |
|---|---|
| `n_hidden` | 输入投影和单向 LSTM hidden size |
| `n_lstm_layers` | LSTM 层数 |
| `bidirectional` | 是否双向；改变会改变 head 输入维度 |
| `dropout` | 输入和多层 LSTM dropout；评估实例使用 0 |

## `train`

| 字段 | 含义 |
|---|---|
| `run_dir` | 新 run 根目录，保存配置快照与 manifest |
| `batch_size/num_workers` | DataLoader 参数 |
| `lr/weight_decay` | AdamW 参数 |
| `epochs` | 总 epoch 上限，续训不是额外 epoch 数 |
| `device` | 默认设备，可被 `--device` 覆盖 |
| `log_every` | 进度条更新步数 |
| `ckpt_dir/log_dir` | checkpoint 与训练日志目录；新实验必须唯一 |

## `eval`

| 字段 | 含义 |
|---|---|
| `checkpoint` | 明确的评估权重 |
| `batch_size` | 评估 batch size |
| `log_dir` | 指标和审核报告输出目录 |

## 配置类别

- `real_imu*.yaml`：p01 IMU-only 历史实验。
- `real_uwb*.yaml`：p01 IMU+UWB 历史实验。
- `*_cv_g1/g2.yaml`：group 1/2 验证折；无后缀配置是 group 3 验证折。
- `real_uwb_fresh_seed42.yaml`：新 run 目录示例。
- `real_uwb_p01_g12_g3_yaw_s42_v1.yaml`：p01 group 1/2 训练窗口共同随机 yaw，group 3 验证保持原样的独立实验。
- `real_uwb_uniform_yaw_eval_views_v1.yaml`：冻结 checkpoint 的 group 3/p02 共同 yaw 评测视图、缓存和结果目录；不属于训练配置。
- `split_uwb.yaml`：合成 AMASS/UWB 历史协议，不属于真实数据主结论。

## 修改配置的判断规则

- 只改 seed：新 run，同一数据版本和 split。
- 改训练超参数：新 run，不必重建索引。
- 改特征、窗口、stride、有效性或归一化：新处理缓存/数据版本。
- 改受试者或片段集合：新 split。
- 改标签/坐标/单位：新协议版本，并更新数据契约。
