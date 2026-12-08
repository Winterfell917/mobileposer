# 配置参考

配置路径均相对仓库根目录解析，也可使用绝对路径。当前真实位置分类配置分为
`experiment`、`data`、`model`、`train` 和 `eval` 五部分。

历史配置继续用于旧四组合口袋任务。新八组合配置从
`real_uwb_eight_class_template.yaml` 复制，补齐数据版本、冻结 split 和独立 run 路径后使用。
模板有 `template_only: true`，不能直接训练；详见 [接入流程](data_onboarding.md#八组合运行配置与元数据)。
协议与数据类序必须一致，不能只改模型类数而复用旧缓存。

## `experiment`

| 字段 | 含义 |
|---|---|
| `name` | 人类可读实验名；不能代替唯一 run ID |
| `seed` | Python、NumPy、PyTorch 随机种子 |

## `data`

| 字段 | 含义/约束 |
|---|---|
| `source` | `real_uwb` 或历史 `amass` |
| `placement_protocol` | 默认旧 `watch_wrist_phone_pocket_v1`；八组合显式为 `watch_wrist_phone_hand_pocket_v2` |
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
| `phone_orientation_aug` | `none`（默认）或 `pocket_flip4`；仅训练中的口袋手机按窗口等概率右乘 I/Rx180/Ry180/Rz180；模型坐标加速度和UWB不随该翻转变化 |
| `skip_trial` | 是否忽略 `_trial` 目录 |
| `train_groups/val_groups` | 人类可读分组约束；冻结清单是最终身份来源 |

`input_dim`、`use_uwb` 和 `norm_stats.pt` 维度必须一致。
增强配方必须同时匹配配置、窗口索引、归一化与checkpoint内配置，不能复用另一配方的缓存。
`pocket_flip4`可叠加`uniform_yaw`，两者分别作用于设备轴和模型轴，不能混成一次左乘。
见[ADR 0005](adr/0005-pocket-phone-orientation-augmentation.md)。

以上 p01 单人约束针对历史口袋配置。新八类受控朝向配置的 `subject_id` 是开发集
摘要 `p01_p02_p03_p04`；精确角色由冻结清单决定（p01–p03训练、p04验证），p05单独测试。
`raw_real_uwb_dir` 是沿用的字段名，也可指向服务器生成的 `data/processed/.../development`
标准片段；不能因为字段含 raw 就把生成数据写回交付包。

## `model`

| 字段 | 含义 |
|---|---|
| `n_hidden` | 输入投影和单向 LSTM hidden size |
| `n_phone_classes` | 旧协议 2，新协议 4；与位置协议不一致时拒绝运行 |
| `n_lstm_layers` | LSTM 层数 |
| `bidirectional` | 是否双向；改变会改变 head 输入维度 |
| `dropout` | 输入和多层 LSTM dropout；评估实例使用 0 |

## `train`

`selection`可选`best_joint_acc`（默认）或`fixed_epochs`。后者用于内层选模后使用所有允许
训练人员重训，必须提供`epoch_selection_source`、正整数`epochs`、空验证split；最终权重为
`final.pt`。带`template_only: true`的配置拒绝训练。详见
[p1235泛化实验](eight_p1235_generalization_2026-12-07.md)。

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
