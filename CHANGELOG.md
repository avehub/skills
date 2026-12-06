# Changelog

## [Unreleased]

### Added
- 建立统一的个人 Skill 仓库基础结构。
- 增加 Skill 格式、索引、版本和评估材料检查脚本。
- 增加示例 Skill 以验证新增和评估流程。
- 新增 `captcha-ocr` Skill：短字符图形验证码识别引擎（字体库 + 旋转扫描 + F1 轮廓匹配）、
  按站点的自学习闭环、监督式人工标注训练流程，以及 CLI、集成示例和 23 项单元测试。
  实测数据与已知边界记录在 Skill 的 `references/architecture.md` 与 `CHANGELOG.md`。
