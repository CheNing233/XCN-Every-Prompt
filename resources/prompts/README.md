# Prompt Library（提示词库与预设）

每个 `.md`（YAML Frontmatter + 正文）、`.json` 或 `.txt` 文件对应提示词库中的一条预设，与工作台 **词库词典 → 提示词库** 及 SQLite FTS5 全文检索索引实时双向同步。

可按子目录分类存放（子目录名对应 `folder` 字段）。

## `.md` 文件格式示例

```markdown
---
title: "常用画师串"
kind: "artist"
folder: "Default"
tags: ["画风", "示例"]
notes: "柔和厚涂风格"
favorite: false
---

@artist_a, (@artist_b:0.7)
```
