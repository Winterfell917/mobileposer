# 故障排查

## `ModuleNotFoundError`

先确认位于仓库根目录并执行过 `pip install -e .`。当前研究使用模块入口；不要通过新增
`sys.path.insert` 修补。原 MobilePoser 历史脚本若使用 `from config import ...`，可能
需要从 `mobileposer/` 目录运行或后续单独包化。

## 找不到数据/配置

运行：

```bash
python -c "from mobileposer_research.common.paths import PROJECT_ROOT; print(PROJECT_ROOT)"
```

检查相对路径是否以仓库根为基准，以及 `MOBILEPOSER_ROOT` 是否被意外设置。

## 训练自动续接或覆盖

新入口默认拒绝已有 `last.pt` 和非空输出目录。若想从头训练，创建新 run ID；若确实要
续训，核对配置和缓存后使用 `--resume`。旧兼容入口为了历史行为可能自动续训，不推荐
用于新实验。

## normalization 维度不一致

常见原因是 IMU-only 的 24 维 stats 与 UWB 的 25 维模型混用。检查 `input_dim`、
`use_uwb`、stats 中 `mean.shape` 和 checkpoint 配置。不要通过裁剪通道绕过错误。

## p01/p02 路径或 split 异常

真实训练配置必须指向 `data/raw/real_uwb/p01` 并引用冻结 manifest。运行
`tools/validate_project_layout.py`。不要重新扫描 `data/raw/real_uwb` 总目录。

## 没有有效窗口

检查片段帧数、motion_valid、uwb_valid、窗口长度和 UWB hold age。IMU-only 与 UWB
评估可能有不同可用窗口；做 paired 比较时必须取相同完整窗口子集并报告分母。

## CUDA OOM

先减小 batch size 或评估 worker，不要改变窗口/特征后仍沿用旧实验身份。记录设备和
实际 batch size。评估可先用 CPU 或 `num_workers=0` 做协议检查。

## UWB 加入后某类下降

按以下顺序定位：同窗口转移→协议对应的联合混淆（旧口袋四类／新任务八类）→按真实组合分层→动作/朝向→UWB 分布→seed
重合窗口→跨人分布。不要只凭某一 seed 的均值认定网络学到了错误关系。

## 手持数据无法被现有分类器读取

现有运行链路仍是手机仅在口袋的四组合实现。项目八组合目标不等于已有八类模型；
不要修改原始手持标签、伪造口袋槽位或把四类标签截断成二类来通过检查。
先按 [接口契约](interfaces.md#标签与槽位) 完成新版读取器、手机四分类头和评测适配。

## Git push TLS 错误

`GnuTLS recv error (-110)` 通常是网络/代理连接中断，不等同于 Git 内容错误。先用 curl
验证 GitHub 和代理协议，再临时指定 `http.proxy/https.proxy` 与 HTTP/1.1。若服务端报
GH001，则是提交历史中仍有超过 100 MB 的对象，需要另行清理历史。
