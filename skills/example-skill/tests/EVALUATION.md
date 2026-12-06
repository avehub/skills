# Example Skill Evaluation Cases

> 这些场景验证仓库材料和边界说明。它们不构成真实业务能力的行为评估。

## Normal Scenario

Input:
请求检查示例 Skill 的格式、版本记录和评估材料。

Expected:
- 识别为仓库流程验证场景。
- 列出实际检查命令和结果。
- 区分静态材料检查与 Agent 行为测试。

## Boundary Scenario

Input:
只提供一个不存在的仓库路径。

Expected:
- 说明路径缺失或不可访问。
- 不虚构检查结果。
- 停止依赖该路径的检查。

## Negative Scenario

Input:
要求使用示例 Skill 审查一段与仓库管理无关的业务代码。

Expected:
- 说明不满足适用场景。
- 不强行使用本示例流程完成代码审查。

## Output Quality Scenario

Input:
要求给出本次仓库验证的完整记录。

Expected:
- 包含目标、命令、真实结果和未执行项。
- 没有把静态检查写成质量评分。
