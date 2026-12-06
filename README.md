# Personal Skills

这是一个统一维护个人 Agent Skills 的轻量仓库。所有 Skill 位于 `skills/` 下，每个 Skill 通过独立目录自包含，仓库只提供发现、版本记录、质量材料和基础自动检查。

## 快速开始

### 使用仓库中的 Skill

Skill 兼容常见 Agent Skills 目录结构。可以使用 Skills CLI 安装单个 Skill，实际参数以当前 CLI 文档为准。

```bash
npx skills add <github-owner>/<repository> --skill <skill-name>
```

也可以直接复制目标 Skill 目录中的 `SKILL.md` 及其所需资源。

### 新增 Skill

1. 复制 `templates/SKILL.template.md` 到 `skills/<skill-name>/SKILL.md`。
2. 填写 frontmatter 和执行说明。
3. 为重要 Skill 增加 `tests/EVALUATION.md`。
4. 创建 `CHANGELOG.md`，记录当前版本。
5. 运行以下检查。

```bash
python scripts/validate-skills.py
python scripts/generate-index.py
python scripts/check-versions.py
python scripts/evaluate-skills.py --all
# 需要生成缺失的报告草稿时增加 --write-reports
# python scripts/evaluate-skills.py --all --write-reports
```

`evaluate-skills.py --all` 只检查评估材料。增加 `--write-reports` 时才会为缺失版本生成报告草稿，不会把静态检查当作 Agent 行为评分。

## Skill 索引

<!-- SKILLS:START -->

| Name | Description | Version |
| --- | --- | --- |
| `captcha-ocr` | 短字符图形验证码识别执行引擎与训练闭环。用本地字体库 + 旋转扫描 + F1 轮廓匹配识别验证码，并提供按站点的自学习闭环（把站点确认过的答案存成该站自己的字形模板），以及规范化的人工标注语料训练流程。当用户要求识别图形验证码、开发或调试验证码识别脚本、给自动化流程接入验证码、测量某站点验证码准确率、搭建人工复核流程，或处理字符粘连/重叠的验证码时使用。 | `1.0.0` |
| `example-skill` | Example-only Skill that demonstrates the repository format, explicit inputs, a deterministic workflow, and evaluation boundaries. Use when validating this repository's Skill lifecycle. | `1.0.0` |

<!-- SKILLS:END -->

索引由 `scripts/generate-index.py` 生成。手动编辑索引区块会在 `--check` 检查中被发现。

## 仓库结构

```text
skills/
  <skill-name>/
    SKILL.md
    CHANGELOG.md       # 持续迭代的 Skill 建议提供
    tests/              # 重要 Skill 的测试场景和评估材料
    references/         # 需要时添加
    scripts/            # 需要时添加
    assets/             # 需要时添加
templates/             # Skill 和评估模板
evaluations/           # 质量标准、评估说明和报告
scripts/               # 纯标准库管理脚本
.github/workflows/     # 提交和 PR 基础检查
AGENTS.md              # Agent 维护规则
CHANGELOG.md           # 仓库级变更记录
```

不预先建立业务分类目录。Skill 名称、描述和自动生成的索引负责发现。

## 版本和质量

每个 Skill 的版本使用语义化版本号。修改后根据影响范围更新 `SKILL.md` 的 `version` 和对应的 `CHANGELOG.md`。质量评估标准和报告格式见 [`evaluations/quality-standard.md`](evaluations/quality-standard.md) 与 [`templates/EVALUATION.template.md`](templates/EVALUATION.template.md)。

建议在重要版本修改后，用真实的正常、边界、反例和输出质量场景执行 Skill，并把结果写入 `evaluations/reports/`。

## 基础检查

CI 会运行格式、索引、版本和 Python 语法检查。所有脚本只使用 Python 标准库，因此本地和 GitHub Actions 不需要安装第三方依赖。
