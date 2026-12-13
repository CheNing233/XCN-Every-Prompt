# Skills（指令模板）

放置自定义或覆写内置的指令模板文件（推荐 `.md`，亦支持 `.json` 与 `.txt`）。

在对话或模板中使用 `{{ skill('<skill_id>') }}` 调用。

## `.md` 文件格式示例

```markdown
---
id: my_caption
label: 精简图说
description: 输出一句简洁英文画面描述
---

Write one concise English sentence describing the scene. Output ONLY the prompt.
```

内置模板在插件首次初始化时会自动生成到此目录，可直接在本地编辑器或工作台中修改，也可在工作台一键「恢复默认」。
