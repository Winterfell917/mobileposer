# Position classification configs

- `real_imu*.yaml` / `real_uwb*.yaml`：已完成的 p01 历史实验配置。缓存、权重和日志仍引用旧输出目录，以保证结果身份不变。
- `*_cv_g1.yaml` / `*_cv_g2.yaml`：录制组交叉验证；默认配置即 group 3 验证折。
- `real_uwb_fresh_seed42.yaml`：新目录中的从头训练示例，不会续接旧 checkpoint。
- `split_uwb.yaml`：历史合成 UWB 协议，不等同于当前真实数据协议。

真实数据配置固定 `subject_id: p01`、`data/raw/real_uwb/p01` 和
`registry/splits/*.json`，因此新增 p02/p03 不会改变旧划分。
