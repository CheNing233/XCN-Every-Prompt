# Custom Python Processors（自定义文本工具）

放置只读本地 Python 纯函数处理脚本（`*.py`，以 `_` 或 `.` 开头的文件将被忽略）。

脚本需导出 `PROCESSOR_SPEC` 与 `run(inp)`（或继承自 `BaseProcessor` 的 `Processor` 类）：

```python
from xcn_every_prompt.processors import ProcessInput, ProcessOutput

PROCESSOR_SPEC = {
    "id": "fn:my_cleaner",
    "display_name": "我的清洗脚本",
    "text_input": "required",
    "image_input": "none",
}


def run(inp: ProcessInput) -> ProcessOutput:
    return ProcessOutput(text=inp.rendered_text.strip())
```

放入脚本后，在工作台 **规则工具 → 文本工具** 点击「重新扫描」即可在会话中通过 `@` 调用（0 显存占用）。
