---
name: example-skill
description: Example-only Skill that demonstrates the repository format, explicit inputs, a deterministic workflow, and evaluation boundaries. Use when validating this repository's Skill lifecycle.
version: 1.0.0
---

# Example Skill

> This Skill exists to demonstrate repository conventions. It is not presented as a production capability.

## Purpose

展示一个自包含 Skill 应如何定义输入、步骤、输出和边界。

## When to Use

当需要验证个人 Skill 仓库的新增、格式检查、版本记录和评估材料流程时使用。

## When Not to Use

不要把它当作真实业务任务的通用解决方案，也不要在缺少仓库验证目标时强行触发。

## Inputs

- 要验证的仓库路径或变更说明。
- 希望检查的流程环节，例如格式、索引或版本记录。

## Workflow

1. 明确本次要验证的仓库流程环节。
2. 阅读相关文件并记录观察到的结果。
3. 按仓库脚本的实际输出核对结果。
4. 清楚标记未执行或无法验证的行为测试。

## Output Requirements

输出应包含检查目标、实际执行的命令、观察到的结果和未验证项目。不要把材料检查写成 Agent 行为质量结论。

## Constraints

- 不虚构命令输出、测试结果或质量分数。
- 不修改与本次验证无关的 Skill。
- 需要外部服务或用户输入时，明确记录缺口。

## Error Handling

如果路径、文件或输入缺失，说明缺失内容并停止对应检查。如果结果冲突，保留冲突信息并请求维护者判断。

## Examples

输入：验证新 Skill 是否具备 `SKILL.md`、版本记录和测试材料。

输出：列出实际检查结果，并将没有运行的 Agent 行为场景标记为 `NOT RUN`。
