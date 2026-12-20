# XCN Every Prompt 系统技术设计文档

本文档记录 xcn-every-prompt 的工程架构、ComfyUI 动态端口契约、串行显存机制、存储结构、前端构建方案与 REST API 清单。

产品核心抽象、多路输出心智与交互边界请以 [ARCHITECTURE_PHILOSOPHY.md](./ARCHITECTURE_PHILOSOPHY.md) 为准。

## 1. 背景与痛点解法

基于日常 ComfyUI 生图环境（Classic LiteGraph 画布，16 GB 显存）与实际工作流分析，插件集中解决 5 类创作编排痛点：

| 序号 | 痛点 | 现有工作流问题 | 本插件解法 |
| :--- | :--- | :--- | :--- |
| 1 | 提示词与素材用完即丢 | 画布散落大量临时文本框与参考图，修改即覆盖 | SQLite 会话时间线 + 正式出图去重存档，支持一键收藏入库、工作流快照与交接包迁移 |
| 2 | 反推、润色与手写反复拆线 | 反推节点、大模型节点与文本框来回改线或切换 Bypass | 内置反推、大模型与懒加载 `image` 端口，在同一会话中随时切换处理器并按需映射输出 |
| 3 | 单一文本口无法满足多模态工作流 | 图生图、ControlNet、双编码器常需多段文本与多张控制图 | 收敛为 `STRING` 与单图 `IMAGE` 双原语动态原生端口，主节点直接按需导出多路输出 |
| 4 | 缺少本地大模型辅助且易爆显存 | 9B 量化模型无法与生图模型同时常驻 16 GB 显存 | 统一串行 L0/L1/L2 三层生命周期管理，常驻 GGUF 子进程支持连续对话热复用，并在空闲超时或 ComfyUI 出图前自动退出实现 0 MB 显存残留 |
| 5 | 忘词查表、随机抽词与清洗繁琐 | 标签词典未联动，大词表连线繁琐，普通替换易误伤子串 | SQLite 词典索引被动补全、O(1) 字节行偏移词表引擎、Render 统一按种子展开与整词清洗 |

## 2. 核心管线与 ComfyUI 节点接口

### 2.1 统一执行管线：`O(String, j) = F_j(S)` 与 `O(Image, k) = F_k(S)`

从外部看，节点完成「用户输入 → XCN Every Prompt 节点 → 多路原生输出」的转换；在节点内部，所有交互与输出映射收口为一条闭环管线：

```text
Q (原始请求) → Render (确定文本 R) → Process (直接输出 / 大语言模型 / 图片反推) → A (单轮结果)
  └────────────────── 多轮沉淀为会话资源池 S（文本 + 输入/产出图片） ──────────────────┘
                                       ↓
                       多路输出映射表 F = { F1, F2, ... }
                                       ↓
             O(String, j) = F_j(S)（胶囊序列） / O(Image, k) = F_k(S)（单图）
```

1. Render 阶段在 `xcn_every_prompt/template_engine.py` 中基于 Jinja2 沙箱单次求值，将快捷指令、随机词库、多选一、随机词表与引用全部展开为确定文本 `R`，并保留 `raw_template` 与 `rendered_text`。
2. Process 阶段在 `xcn_every_prompt/pipeline.py` 中统一接收确定文本 `R` 与图片附件，按「输入全部历史 / 仅输入本次」构造上下文，产出单轮结果 `A`（含文本与可选产出图片附件）并沉淀进聊天会话 `S`；纯文本大模型收到图片时直接忽略图片并返回提示，不静默调用反推模型。
3. 多路输出映射在 Process 之后执行：每路 `O(String, j)` 统一由单条胶囊序列计算（1 枚胶囊即单源直出，多枚胶囊即自由拼接；支持划词摘录复用 `text` 胶囊结构），每路 `O(Image, k)` 从会话图片池直选 1 张图片加载为 ComfyUI `IMAGE` 张量。

### 2.2 历史归档、工作流快照与会话交接包约定

聊天会话 `S` 内发送消息属于草稿探索，正式历史归档以点击 ComfyUI 运行工作流为分水岭（详见 [ARCHITECTURE_PHILOSOPHY.md](./ARCHITECTURE_PHILOSOPHY.md) 第 7 节）。

针对流转与跨机迁移，采用两类互补载体：

1. 工作流内嵌快照（随 JSON / PNG 流通）：默认保存完整三元组 `(S, F, O)` 文本结构（含多路输出映射表 `F`，图片仅留轻量化文件名占位）；可选切换为「仅最终结果 `O`」，在前端序列化与后端 `execute()` 双端清理元数据，彻底剥离 `S`、`F`、会话 ID、草稿与附件，保证零泄露。
2. 独立会话交接包（`.xcn-session.zip`）：面向节点会话的完整导入导出格式，打包 `manifest.json`、`session.json`（完整三元组 `(S, F, O)`）与 `attachments/`（涵盖会话输入图、轮次产出图与图片输出口引用的全部真实原图），新机器导入后可 100% 无损还原全部文本与图片输出端口。

### 2.3 `XCN_EveryPrompt` 节点端口与动态输出契约（已定稿目标规格）

> 说明：以下动态多路输出端口与划词胶囊规格为已定稿的下一阶段实现契约，用于替代旧版固定的 `prompt / negative / raw_prompt` 三文本端口。

| 分类 | 名称 | 类型 | 说明 |
| :--- | :--- | :--- | :--- |
| 必填参数 | `prompt` | `STRING` (`multiline=False`) | 当前输入文本；禁用原生多行覆盖层以防止 ComfyUI 1.43 阻塞节点下方画布拖拽 |
| 必填参数 | `engine` | `STRING` | 当前处理器标识：`template`、`llm:file:<name>`、`llm:<profile>`、`tagger:<model>`（向下兼容旧值） |
| 必填参数 | `llm_task` | `COMBO` | 隐藏兼容槽位（默认 `auto`），保留工作流 JSON 参数顺序兼容；任务指令已收归 Render 层快捷指令 |
| 必填参数 | `queue_mode` | `COMBO` (`frozen` / `live`) | 锁定模式直接复用当前会话多路输出；重跑模式每次队列运行按种子新增一轮气泡 |
| 必填参数 | `seed` | `INT` | 确定性随机种子，支持 ComfyUI `control_after_generate` |
| 必填参数 | `auto_archive` | `BOOLEAN` | 正式出图执行时是否自动去重写入历史存档表 |
| 必填参数 | `composer_state` | `STRING` (JSON) | 持久化当前会话 ID、附件引用、上下文开关、清洗开关、快照档位与输出快照 |
| 可选输入 | `image` | `IMAGE` (`lazy=True`) | 仅在 `live` 模式需要识图，或存在透传连线图的 `IMAGE` 输出口时拉取；未连线时由 `_UNWIRED` 哨兵跳过 |
| 可选输入 | `external_text` | `STRING` (`lazy=True`) | 仅在任意文本输出口含连线胶囊或模板引用 `{{ external }}` 时拉取；未连线时安全跳过 |
| 动态输出 | 槽位 0 默认 `prompt` + 槽位 1..N 动态生长 | `STRING` / `IMAGE` | 默认仅暴露 1 个 `STRING` 主口；用户在输出跳线台每增删一路 `O(String, j)` 或 `O(Image, k)`，画布节点实时同步原生端口 |

动态原生端口在 ComfyUI（含 1.43.0 前端与标准后端）上的工程约束如下：

1. 后端类型校验：由于不做 `ImageList`，节点不声明 `OUTPUT_IS_LIST`，ComfyUI 执行引擎自动按 `execute()` 返回元组长度生成 `[False] * N`；`RETURN_TYPES` 采用轻量 `tuple` 子类，对 `/object_info` 暴露默认单口 `("STRING",)`，对动态扩展槽位下标返回 `"*"` 放行静态校验。
2. 前端类型与槽位同步：前端为每个动态端口声明精确的 ComfyUI 原生类型（`STRING` 或 `IMAGE`），拖线期由画布原生拦截错类型连线；删除中间端口调用 LiteGraph 1.43 原生 `removeOutput`，自动前移后续连线的 `origin_slot` 防止串线。
3. 连线保护：删除已连线端口前弹出二次确认；切会话时保留多出的已连线槽位为「待绑定」占位态，绝不静默扯断用户画布连线；图片输出口未绑定或本地缺文件时返回清晰中文报错。

## 3. 串行模型生命周期与显存安全机制

所有本地重型模型（WD14 `.onnx` / `.safetensors`、本地 GGUF、本地 Transformers）均由 `xcn_every_prompt/lifecycle.py` 中的 `ModelLifecycleManager` 统一加锁串行调度。

```text
ComfyUI 队列执行或会话发送
  │
  ├─ 1. Render 阶段（纯 CPU 校验与展开；语法错误直接中止，不触碰 GPU）
  │
  ├─ 2. 若需本地模型推理（WD14 或 LLM）
  │     ├─ 获取串行执行锁 → 卸载其他已加载槽位 → 调用 ComfyUI unload_all_models()
  │     ├─ WD14：加载 .onnx 或 timm .safetensors 反推 → finally 删除对象并清空 CUDA 缓存
  │     ├─ LLM (llama_server，默认)：托管官方 C++ `llama-server` 子进程（本机 HTTP/SSE），支持 L1 运存预热 / L2 显存热驻留与端到端流式输出，空闲 TTL 到期或 ComfyUI 加载前退出回收全部显存
  │     ├─ LLM (transformers_local)：支持运存↔显存换入换出与流式输出，回收时清空 CUDA 缓存
  │     ├─ LLM (openai_api)：调用 LM Studio / Ollama / OpenAI 兼容端点，支持 SSE 流式与可选卸载钩子
  │     └─ 自动剥离思考标签（<think>...</think>）并独立折叠展示推理过程
  │
  ├─ 3. 写入 chat_turns（正式出图时写入 history），按 outputs 映射表计算多路 STRING / IMAGE 结果
  │
  └─ 4. 以干净满额显存交还 ComfyUI 执行下游生图节点
```

插件同时对 `comfy.model_management.unload_all_models` 与 `load_models_gpu` 挂载幂等清理钩子，确保 ComfyUI 顶部手动释放显存及队列加载生图模型前同步释放本插件 L2 显存缓存。

## 4. 前端架构与静态构建

### 4.1 技术栈、样式隔离与输出跳线台结构

前端源码位于 `frontend/`，采用 Vite + React 19 + TypeScript + Tailwind CSS v4，按需引入 `shadcn/ui` 基础组件与 `@assistant-ui/react` 会话运行时。

为避免影响 ComfyUI 1.43 原生界面，所有主题变量与样式重置严格限定在 `.xcn-scope` 作用域内：

1. 节点内嵌界面通过 ComfyUI DOMWidget 挂载，顶部呈现紧凑单行输出端口条与可折叠聚焦抽屉，下方时间线随节点拉高 1:1 自适应填充；浮层与划词悬浮栏统一挂载至 `.xcn-scope.xcn-portal-root` 并阻断键鼠事件冒泡至画布。
2. 独立工作台采用原生顶层 `<dialog>` 渲染，Tab 1 右侧输出栏宽 `320–380px`，采用「上段 1:1 端口清单 + 下段单口聚焦编辑预览」结构；内部浮层通过 `portalContainer` 挂载在 `<dialog>` 内避免遮挡。
3. 所有发送气泡内置「已渲染 / RAW」切换开关，聊天时间线支持在任意 `Q` / `A` 气泡文本上划词弹出悬浮栏一键创建文本胶囊，气泡与图片缩略图支持双向直达多路输出口。

### 4.2 构建产物与 Dev HMR 沙盒

执行 `cd frontend && npm run build` 后，静态产物直接输出至插件根目录下的 `web/`：

- `web/xcn_every_prompt.js`：单文件 ESM 入口（保留对 ComfyUI `../../scripts/app.js` 的外部导入）
- `web/css/studio.css`：作用域隔离样式表

开发期可通过 `dev/dev_server.py` 启动本地 Dev HMR 沙盒（默认端口 `8300`，数据隔离于 `dev/.dev_data/`），直接挂载 `comfyui_frontend_package==1.43.0`，默认启用真实节点/模型运行并支持一键切回 Mock。

## 5. 模型与数据目录自动发现策略

插件优先扫描自身目录，并向下兼容读取 ComfyUI 与 LM Studio 现有资产目录（可在工作台设置中增删）：

| 资源类型 | 自动扫描优先级 |
| :--- | :--- |
| 指令模板（Skills） | `xcn-every-prompt/resources/skills` → 额外配置目录（`extra_skill_dirs`） |
| 图片反推模型（WD14） | `xcn-every-prompt/resources/models/tagger` →（旧路径 `models/tagger` 兼容）→ `<ComfyUI>/custom_nodes/wd14_batch_tagger/models` → `<ComfyUI>/custom_nodes/comfyui-wd14-tagger/models` |
| 本地大语言模型 | `xcn-every-prompt/resources/models/llm` →（旧路径 `models/llm` 兼容）→ `<ComfyUI>/models/LLM` → `~/.lmstudio/models`（自动识别同目录 `mmproj` 识图权重并过滤 embedding 模型） |
| 词典 CSV（英 / 中）与自定义标签 | `xcn-every-prompt/resources/tags`（含 `repos/` 与 `custom_tags.csv`）→ `comfy-ex-tagcomplete/tags` → `weilin-comfyui-prompt-all-in-one` → `ComfyUI_Mira` / `wd14_batch_tagger` |
| 随机词表（Wildcards） | `xcn-every-prompt/resources/wildcards` → `<ComfyUI>/wildcards` → `comfyui-impact-pack/wildcards` → `comfyui_prompt_wildcards/wildcards` |
| 自定义文本工具（Python FN） | `xcn-every-prompt/resources/processors`（只读本地扫描加载） |
| 清洗规则集（Rules） | `xcn-every-prompt/resources/rules`（`*.json` 文件主存储，与 SQLite 实时双向同步） |
| 提示词库（Prompts） | `xcn-every-prompt/resources/prompts`（`*.md`/`*.json`/`*.txt` 文件主存储，SQLite FTS5 提供全文检索） |

## 6. 存储结构与核心模块

### 6.1 统一目录布局（`resources/` + `runtime/`）

插件加载时自动初始化全部 `resources/` 可配置资源目录与 `runtime/` 运行时目录，并自动无损迁移旧版 `data/` 资产：

| 路径 | 归属 | 用途 |
| :--- | :--- | :--- |
| `resources/skills/` | 可配置资源 | 指令模板（`*.md`/`*.json`/`*.txt`），首次初始化自动生成内置模板 |
| `resources/wildcards/` | 可配置资源 | 本地可写随机词表（`*.txt`） |
| `resources/tags/` | 可配置资源 | 标签词典 CSV、`custom_tags.csv`（自定义补充标签）与 `repos/` 上游词库仓 |
| `resources/models/llm/` | 可配置资源 | 本地大语言模型（GGUF / HF Transformers） |
| `resources/models/tagger/` | 可配置资源 | 本地 WD14 图片反推模型（`.onnx` / `.safetensors` + `.csv`） |
| `resources/processors/` | 可配置资源 | 自定义只读 Python 纯函数处理器（`*.py`） |
| `resources/rules/` | 可配置资源 | 清洗规则集（`*.json`），与 SQLite 双向同步 |
| `resources/prompts/` | 可配置资源 | 提示词库与预设（按文件夹组织的 `*.md`/`*.json`/`*.txt`），与 SQLite FTS5 双向同步 |
| `runtime/config.json` | 运行时状态 | 路径设置、模型配置档、显存策略与外部 MCP 凭证 |
| `runtime/db/every_prompt.db` | 运行时状态 | SQLite (WAL) 主库，持久化 `chat_sessions`、`chat_messages`、`history`、`run_snapshots` 以及 `prompts_fts`/`rule_sets` 查询镜像 |
| `runtime/attachments/` | 运行时状态 | 粘贴、上传、连线导入与轮次产出的图片附件 |
| `runtime/cache/tag_index.db` | 运行时缓存 | 可随时删除重建的多源标签词典 + `custom_tags.csv` FTS5 索引缓存 |
| `runtime/cache/wildcard_idx/` | 运行时缓存 | 可随时删除重建的超大词表 64 位字节行偏移索引缓存（`.lineidx`） |

多路输出升级对应的持久层约定：

1. `chat_sessions` 扩展多路输出映射字段 `outputs_json`（按顺序存储各路 `O(String, j)` 与 `O(Image, k)` 配置），向下兼容旧会话 `assembly_json` 自动映射为默认 0 号 `prompt` 输出。
2. `chat_turns` 结果侧支持存储产出附件列表（`response_meta.attachments` 或 `response_attachments_json`），使 API/处理引擎产出的图片自动汇入会话图片池。
3. 划词摘录胶囊复用现有 `text` 胶囊结构，附带可选来源元数据（`source_turn_id`、`source_seq`、`source_role`），无需引入新胶囊类型。

### 6.2 后端 Python 模块

| 模块 | 职责 |
| :--- | :--- |
| `xcn_every_prompt/template_engine.py` | 沙箱化 Render 渲染引擎、语法预校验、AST 级指令检测 |
| `xcn_every_prompt/pipeline.py` | `Q → Render → Process → A` 主链调度、多轮/单次上下文构造、多路文本与图片输出求值 |
| `xcn_every_prompt/nodes.py` | `XCN_EveryPrompt` 节点定义、动态输出返回元组、懒加载求值判断、PNG 元数据零泄露清理与 `IS_CHANGED` 签名 |
| `xcn_every_prompt/lifecycle.py` | 串行显存生命周期锁、卸载钩子与显存状态采集 |
| `xcn_every_prompt/database.py` | SQLite 持久层、会话与气泡 CRUD、多路输出映射与胶囊标准化算法 |
| `xcn_every_prompt/handoff.py` | 两档工作流快照构建/防覆盖还原与 `.xcn-session.zip` 会话交接包导出导入 |
| `xcn_every_prompt/config.py` | 配置读写、内置快捷指令目录、本地模型与量化标识自动发现 |
| `xcn_every_prompt/routes.py` | ComfyUI `PromptServer` REST API 路由注册 |
| `xcn_every_prompt/engines/` | `wd14_engine.py`、`llm_engine.py`（托管官方 `llama-server` HTTP/SSE、Transformers 与 OpenAI API 引擎） |
| `xcn_every_prompt/wildcards.py` / `tag_dict.py` / `prompt_ops.py` / `workflow_importer.py` | O(1) 词表引擎、词典索引、整词清洗规则、工作流 JSON 导入器 |

## 7. REST API 清单（`/xcn_every_prompt/...`）

| 分组 | 接口 | 说明 |
| :--- | :--- | :--- |
| 系统与显存 | `GET /status`、`POST /vram/unload` | 查询模型/显存/数据统计；立即卸载本地模型并回收显存 |
| 配置与目录 | `GET /config`、`POST /config`、`GET /skills`、`GET /models/llm`、`GET /models/tagger` | 读写配置、获取内置快捷指令与已发现的本地模型列表 |
| 图片附件 | `POST /attachments/upload`、`GET /attachments/{filename}`、`DELETE /attachments/{filename}`、`POST /attachments/from_comfy_input` | 上传、读取、删除附件，或从 ComfyUI 输入目录导入连线图 |
| 会话与输出 | `GET /sessions`、`POST /sessions`、`GET /sessions/{id}`、`PUT /sessions/{id}`、`DELETE /sessions/{id}`、`POST /sessions/{id}/assemble`、`POST /sessions/{id}/clear_pins`、`POST /sessions/{id}/reorder_pins` | 管理会话、持久化多路输出映射与胶囊序列、实时计算多路预览结果 |
| 快照与交接 | `GET /sessions/{id}/snapshot`、`POST /sessions/restore_snapshot`、`GET /sessions/{id}/export_handoff`、`POST /sessions/import_handoff` | 获取完整 `(S, F, O)` 文本快照、跨机无冲突还原、导出/导入含全部图片资产的 `.xcn-session.zip` 交接包 |
| 轮次与执行 | `POST /sessions/{id}/turns`、`PUT /turns/{turn_id}`、`POST /turns/{turn_id}/star`、`DELETE /turns/{turn_id}` | 执行一轮完整管线、编辑/拼入气泡、一键收藏入库或删除轮次 |
| 兼容接口 | `POST /composer/preview`、`POST /composer/run`、`POST /llm/test`、`POST /tagger/tag` | 兼容预览、单次运行、大模型连通性测试与面板独立反推 |
| 提示词库 | `GET /library`、`POST /library`、`PUT /library/{id}`、`DELETE /library/{id}`、`POST /library/roll`、`GET /library/export`、`POST /library/import`、`POST /library/import_workflow` | 词库增删改查、条件随机抽词、JSON 导入导出与工作流便签提取 |
| 历史存档 | `GET /history`、`POST /history/{id}/favorite`、`POST /history/{id}/promote`、`DELETE /history/{id}`、`POST /history/clear` | 历史检索、收藏、升格入库与清理 |
| 词典与规则 | `GET /tags/search`、`GET /tags/repos`、`POST /tags/sync`、`POST /tags/rebuild`、`GET /wildcards`、`POST /wildcards/roll`、`GET /rules`、`POST /rules`、`DELETE /rules/{id}` | 多源中英词典检索/上游原子同步与重建、随机词表浏览试抽、整词清洗规则管理 |
