# Git 工作流

## 分支与提交

当前工作分支为 `test`。开始前确认与远端关系；提交信息建议使用：

```text
feat: ...
fix: ...
docs: ...
refactor: ...
chore: ...
```

一个提交应表达一个可验证目的。不要在功能提交中混入大型生成结果或无关格式化。

## 提交前检查

```bash
git status --short
git diff --check
python tools/validate_project_layout.py
python tools/validate_docs.py
```

检查即将提交的大文件：

```bash
git diff --cached --name-only -z | xargs -0 -r du -h | sort -h
```

GitHub 普通仓库拒绝超过 100 MB 的文件。checkpoint、数据缓存和训练输出应由 `.gitignore`
排除；如果大文件已经进入未推送历史，仅从当前提交删除并不能移除历史对象。

## 数据和结果

- 源码、配置、registry、文档和小型汇总表进入 Git。
- 原始数据、处理缓存、checkpoint、完整 run 输出默认不进入 Git。
- 报告引用的最终图表和 PPT 可以进入 Git，但必须能追溯到 analysis。
- 已被跟踪的历史数据不通过新增 ignore 规则假装消失；迁移需明确提交。

## 推送前

```bash
git log --oneline --decorate -5
git status --short --branch
git push origin test
```

网络代理问题与 Git 历史/大文件问题是两类故障，应分别诊断。推送成功后用
`git ls-remote origin refs/heads/test` 与 `git rev-parse HEAD` 核对哈希。

## 回滚原则

不要对共享或包含用户工作的目录使用 `git reset --hard`。优先创建保护分支、做精确
路径恢复或通过新提交撤销。重写远端历史必须单独获得确认。
