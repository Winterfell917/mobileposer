# 备份与恢复

## 不同对象的备份方式

| 对象 | 主要备份 |
|---|---|
| 源码、配置、文档、registry | Git 远端 |
| 原始真实数据 | 受控服务器＋独立离线/机构存储 |
| 大型处理缓存 | 可重建时只保留关键版本；否则独立存储 |
| checkpoint | run 存储＋关键模型备份 |
| 报告 | Git 中的 PPT/脚本/素材＋必要的外部归档 |

Git 不是数据备份系统，`.gitignore` 中的文件不会因推送代码而得到保护。

## 备份检查

- Git 分支已推送且本地/远端 commit 哈希一致；
- 原始数据有第二份副本；
- 文件 manifest 和校验值与副本一起保存；
- 关键 run 的 config、manifest、checkpoint、stats、split 和指标成套备份；
- 软链接目标在恢复环境中仍可重建。

## 恢复顺序

1. 克隆代码并检出目标 commit。
2. 恢复 SMPL/权重等受许可资源。
3. 按 dataset registry 恢复原始数据并校验。
4. 恢复处理缓存或使用相同 commit/config/split 重建。
5. 恢复关键 run，运行 checkpoint 单 batch 回归。
6. 运行布局、文档和完整评估检查。

## 迁移服务器

不要把旧服务器绝对路径写进新配置。恢复到任意目录后，当前研究应依靠项目根解析；必要
时临时设置 `MOBILEPOSER_ROOT`。历史 checkpoint 内的配置可能包含旧路径，应通过外部
manifest 和兼容解析处理，不批量改写二进制 checkpoint。

## 恢复演练

至少对“源码＋一个关键 checkpoint＋p01 固定 split”做一次独立目录恢复演练。只有能在
新目录完成单 batch 推理和关键指标复算，备份才算有效。
