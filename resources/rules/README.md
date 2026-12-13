# Cleaning Rule Sets（清洗规则集）

每个 `.json` 文件对应一个整词替换 / 屏蔽 / 正则清洗规则集，与工作台 **规则工具 → 清洗规则** 及 SQLite 索引实时双向同步。

## JSON 格式示例

```json
{
  "name": "Default Tag Cleanup",
  "description": "整词去重与安全屏蔽示例",
  "deduplicate": true,
  "normalize_commas": true,
  "expose_as_role": false,
  "rules": [
    {"find": "censored", "replace": "", "mode": "exclude_tag", "enabled": true}
  ]
}
```
