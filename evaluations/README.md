# Evaluations

本目录定义 Skill 的质量评估方法，并保存评估报告。

- [`quality-standard.md`](quality-standard.md) 定义评分维度、权重和通过标准。
- [`reports/`](reports/) 保存按 Skill 和版本命名的评估报告。
- [`../templates/EVALUATION.template.md`](../templates/EVALUATION.template.md) 提供报告模板。

`scripts/evaluate-skills.py --all` 负责检查评估材料。增加 `--write-reports` 时才会为缺失版本生成报告草稿，并保留已有报告。它不执行大模型行为测试，也不会替测试场景填写分数。
