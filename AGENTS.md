# Agent 维护规则

## 仓库范围

- 所有 Skill 统一放在 `skills/` 的直接子目录中。
- 一个 Skill 使用一个独立目录，目录名必须与 `SKILL.md` frontmatter 的 `name` 相同。
- 不为每个 Skill 创建独立 Git 仓库。
- 不为尚未需要的业务分类、插件体系或安装平台预留抽象层。
- 新增能力前先搜索现有 Skill，避免重复建设。

## Skill 修改

- 修改前阅读完整的 `SKILL.md` 和 `CHANGELOG.md`（如果存在）。
- 保留已有调用者依赖的行为，除非用户明确要求改变。
- 修改执行行为时检查对应的测试材料，并在重要修改后重新执行评估场景。
- 根据变更影响更新语义化版本号。仅优化文字时由维护者判断是否需要升级。
- 更新版本号时在 Skill 的 `CHANGELOG.md` 增加对应的 `## [version]` 记录。
- 不虚构测试结果、质量分数、用户反馈或外部验证。

## Skill 内容

- `SKILL.md` 必须清楚说明适用场景、输入、工作流程、输出、约束和异常处理。
- frontmatter 至少包含 `name`、`description` 和 `version`。
- `name` 使用小写字母、数字和连字符，并与目录名一致。
- `description` 应具体说明能力、适用场景和触发条件，避免宽泛描述。
- 参考资料和确定性的辅助操作放入合适的子目录，避免把大段资料塞进主指令。
- Skill 之间的依赖必须在文档中显式说明，不依赖 Agent 猜测调用链。

## 质量和评估

- 新增 Skill 先通过 `python scripts/validate-skills.py`。
- 重要 Skill 应提供正常、边界、反例和输出质量测试场景。
- `scripts/evaluate-skills.py` 只检查评估材料并生成报告草稿，不能替代真实 Agent 行为测试。
- 评估报告必须记录实际测试结果和发现的问题。没有执行的场景标记为 `NOT RUN`。
- 总分不能掩盖触发准确性或执行完整性等严重缺陷。

## 自动化和提交

- 优先使用仓库已有脚本，脚本只使用 Python 标准库。
- 自动生成的索引只能由 `scripts/generate-index.py` 更新。
- 提交前运行：

```bash
python scripts/validate-skills.py
python scripts/generate-index.py --check
python scripts/check-versions.py
python scripts/evaluate-skills.py --all
```

- 删除 Skill 前检查文档、脚本和其他 Skill 的引用，并在仓库级 `CHANGELOG.md` 记录原因。
- 不引入没有实际用途的依赖或复杂平台功能。
