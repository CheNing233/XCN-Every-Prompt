# XCN Every Prompt 外部 AI 接入协议与接口规范

本文档定义外部 AI 规划空间（如 Antigravity、Codex、Cursor 及自动化脚本）接入 xcn-every-prompt 会话室的对外接口规范，涵盖数据流定位、MCP Server 挂载、工具集契约、`llms.txt` 发现层、实时同步、远程触发执行与安全护栏。

本文档只负责对外接入层设计。节点内部的三层 `O = F(I)` 流水线、`BaseProcessor` 契约、原子消息结构与逐气泡锁定重放规范见 [UNIFIED_PIPELINE_AND_REPLAY.md](./UNIFIED_PIPELINE_AND_REPLAY.md)。

工作台角色配置中心与外部 MCP 角色管理界面见 [STUDIO_MANAGEMENT_AND_ROLES.md](./STUDIO_MANAGEMENT_AND_ROLES.md)。

## 1. 定位与数据流边界

在实际创作流程中，外部 AI 环境与 ComfyUI 承担明确的分工，数据呈现单向主重力流动：

1. 外部规划与创作空间（Antigravity、Codex、Cursor 等）：负责读取本地设定资料、拆解需求、多轮规划、生成参考图或控制图等上游设计资产。
2. ComfyUI 侧 XCN Every Prompt 会话室 `S`：作为离交付最近的执行中枢，汇集本地模型、在线 API 与外部 AI 的工作产出，经输出跳线台 `F` 驱动下游 ComfyUI 工作流生成成品。

```text
外部规划空间（Antigravity / Codex / Cursor / 脚本）
        │                                  ▲
        │  MCP Server + llms.txt (+ REST)  │  读取会话上下文 S / 成品反馈
        ▼                                  │
XCN Every Prompt 共享会话室 S（多角色群聊）
        │
        ▼
输出跳线台 F ──▶ ComfyUI 动态端口 O ──▶ 执行出图
```

为降低用户心智负担，系统将内部调用与外部接入彻底收口为两项独立概念：

| 维度 | 用户视角理解 | 底层协议与实现 | 交互入口 |
| :--- | :--- | :--- | :--- |
| 内部端点配置 | 在节点输入框里发消息，选择本轮由哪一个或多个角色回复我 | 本地引擎、纯函数 IO、OpenAI Chat Completions API、未来 ACP 端点 | 模型/端点配置与单行角色栏（主选下拉 + `@` / `+` 副选芯片） |
| 外部 AI 接入 | 把外部正在工作的 AI 拉进当前会话室，共享上下文并汇入产出 | MCP Server（Streamable HTTP + `stdio` 桥）与 `llms.txt` / REST | 节点顶部「外部接入」入口 |

## 2. 传输架构与零配置发现层

外部接入层直接挂载在 ComfyUI 现有的 `PromptServer`（`aiohttp`）服务上，不启动额外常驻守护进程。同进程挂载可直接复用 `PromptDatabase`、`AttachmentStore`、`ModelLifecycleManager` 串行显存锁与 ComfyUI 原生 WebSocket 通道。

| 接入形态 | 端点或启动方式 | 适用客户端 | 职责定位 |
| :--- | :--- | :--- | :--- |
| MCP Streamable HTTP | `POST /xcn_every_prompt/mcp` | Antigravity、Cursor、Codex 等支持 HTTP 的 MCP 客户端 | 主力结构化协议入口 |
| MCP `stdio` 轻桥 | `python -m xcn_every_prompt.mcp_stdio` | 仅支持 `stdio` 子进程配置的 MCP 客户端 | 零依赖薄代理，转发请求至本机 HTTP MCP 端点 |
| 精简自描述入口 | `GET /xcn_every_prompt/llms.txt` | CLI Agent、具备网络/终端能力的通用 AI | 返回极简架构说明、当前活跃会话列表与核心 REST 入口 |
| 完整规范文档 | `GET /xcn_every_prompt/llms-full.txt` | 需要完整 Schema 的自动化脚本与 Agent | 返回完整 JSON 契约、Render 语法、Skills 列表与调用示例 |
| 单会话上下文摘要 | `GET /xcn_every_prompt/sessions/{id}/context.md` | 轻量读取上下文，或网页端 Grok / DeepSeek 拷贝协作 | 输出低 Token 消耗的当前会话 Markdown 摘要（含发言者与端口） |

## 3. MCP 工具集契约

对外能力收敛为 Read、Post、Map、Run 四组核心原语，辅以可选的本机角色借用工具，保持工具面克制且闭环完整。

### 3.1 核心工具清单

| 分组 | 工具名称 | 关键入参 | 返回与副作用说明 |
| :--- | :--- | :--- | :--- |
| Read（读上下文） | `xcn_list_sessions` | `limit` | 列出所有会话，当前画布聚焦的活跃节点会话置顶，含节点名、别名、端口概要与最近消息预览 |
| Read（读上下文） | `xcn_get_session` | `session_id`（缺省取活跃会话）, `include_muted` | 返回带发言者标识的消息流 `S`、图片本地路径与 URL、多路输出映射 `F` 及当前预览 `O` |
| Read（按需读图） | `xcn_read_image` | `filename` | 返回单张会话图片的 MCP `ImageContent`；默认会话查询仅返回本地路径与尺寸，避免 base64 撑爆上下文 |
| Read（查本地资产） | `xcn_query_assets` | `kind`（`library` / `tags` / `wildcards` / `skills` / `render_preview`）, `query`, `template`, `seed` | 供外部 AI 复用用户本机词库、22w 词典、随机词表与 Render 试渲染能力 |
| Post（外部发言） | `xcn_post_message` | `session_id`, `actor_name`, `text`, `images`（本地路径或 base64）, `reply_to`, `muted_from_ctx` | 以明确角色身份向 `S` 写入锁定态原子消息 `A`，图片拷贝落盘入池，并立刻 WS 广播刷新画布 |
| Map（绑输出口） | `xcn_bind_output` | `session_id`, `port_name`, `kind`（`string` / `image`）, `items` / `image_filename`, `create_if_missing` | 更新输出映射或追加新命名端口；后端强拦截对已存在端口的删除与重排，守住画布防断线红线 |
| Run（闭环执行） | `xcn_run_workflow` | `session_id`, `wait_for_result`, `timeout_sec` | 校验权限开关后触发当前画布执行；可选等待完成并返回 ComfyUI 产出成品图路径与运行摘要 |
| 扩展（借用本机角色） | `xcn_invoke_role` | `session_id`, `role_id`, `text`, `images` | 借用本机已配置的活跃角色（如调用本机 WD14 反推画布图片）并将结果写入 `S`，受串行显存锁保护 |

### 3.2 多模态图片资产闭环规则

1. 外部读取图片：优先提供 `data/attachments/` 下的本机文件路径与 HTTP URL，便于本机 Coding Agent 直接读图；云端或沙盒 MCP 客户端按需调用 `xcn_read_image` 获取图像内容。
2. 外部写入图片：`xcn_post_message` 接收本机文件路径或 base64 数据，校验文件格式后统一经 `AttachmentStore` 拷贝落盘，并登记到该消息的 `attachments`。
3. 资产自动流通：外部写入的图片自动进入会话图片池，可一键绑定为蓝色 `IMAGE` 输出口，并在导出 `.xcn-session.zip` 交接包时自动打包迁移。

## 4. 实时同步、会话寻址与远程 Run 闭环

### 4.1 活跃会话寻址机制

由于 ComfyUI 画布可同时放置多个节点且默认会话 ID 为随机字符串，系统提供三项寻址辅助：

1. 画布焦点上报：前端节点获得焦点或切换会话时，向后端上报当前活跃会话与节点标题，供 `xcn_list_sessions` 置顶排序与缺省路由。
2. 人类可读别名：允许用户为会话设置简短别名（如 `hero-scene`），MCP 工具支持按会话 ID 或别名定位。
3. 一键复制接入信息：节点顶部「外部接入」弹窗提供一键复制当前会话 ID、MCP 端点地址与 `context.md` 地址。

### 4.2 WebSocket 实时同步与远程 Run 时序

ComfyUI 最新的可变画布连线与参数存在于浏览器前端（LiteGraph），后端不实时持有未提交的画布拓扑。因此，实时群聊更新与外部触发运行统一通过 `PromptServer.instance.send_sync` 协同前端完成：

```text
外部 AI（MCP）               XCN 后端（PromptServer）             ComfyUI 画布前端
     │                                │                                │
     │                                │◀─── 上报活跃会话 focus ────────│
     │── xcn_get_session() ──────────▶│                                │
     │◀─ 返回消息流 S + F + O ────────│                                │
     │                                │                                │
     │── xcn_post_message(A, imgs) ──▶│ 写库 + 附件落盘                 │
     │                                │─── WS: session_updated ───────▶│ 实时弹出新气泡与图片
     │                                │                                │
     │── xcn_bind_output(port, ...) ─▶│ 校验护栏 + 更新 outputs_json    │
     │                                │─── WS: session_updated ───────▶│ 实时同步动态原生端口
     │                                │                                │
     │── xcn_run_workflow(wait=true) ▶│ 校验远程运行权限                │
     │                                │─── WS: remote_run(run_id) ────▶│ 同步端口并调用 app.queuePrompt()
     │                                │◀── ComfyUI 执行完成 / 成品图 ──│
     │◀─ 返回状态 + 成品图路径 ───────│                                │
```

Dev HMR 沙盒环境下，若无真实 `PromptServer` WebSocket，则自动回退到同语义的 SSE 事件流。

### 4.3 结构化契约错误反馈

当外部 AI 触发运行或借用本机角色时，若触发重放步骤的上下游契约违约（如未产图或图片数量不符），接口必须返回结构化诊断结果，而非原始异常堆栈：

```json
{
  "ok": false,
  "failed_step": 3,
  "code": "IMAGE_CARDINALITY_MISMATCH",
  "expected": "1 image",
  "actual": 3,
  "available_images": ["front.png", "side.png", "back.png"],
  "hint": "请重新合成单图、在绑定中指定单张图片，或将 #3 的图片基数策略设为 merge_all"
}
```

上游外部 Agent 读取诊断结果后，可自主重新绑定单张图、调整策略或补发消息，形成完整的异常自愈闭环。

## 5. 安全护栏与分阶段落地顺序

### 5.1 默认内置安全护栏

| 护栏维度 | 默认策略 | 防护目标 |
| :--- | :--- | :--- |
| 网络边界 | 仅放行直连本机 `127.0.0.1` / `::1` 回环请求；携带反向代理转发头（`X-Forwarded-For`、`Forwarded`、`X-Real-IP` 等）的回环流量一律视为远程请求并强制校验白名单凭证 | 防止局域网、云主机或本机反向代理将外部流量误判为本机管理员，避免泄露本地配置、历史与 GPU 推理权限 |
| 外部响应脱敏 | 非本机客户端请求 `/config` 或 `/status` 时，自动掩码全部密钥/Token 并剥离本机绝对目录路径与内部服务地址；SSE 建议通过请求头认证并避免在反向代理访问日志中记录查询串 | 遵循最小权限原则，防止外部角色获取宿主机目录结构或凭据 |
| 按角色白名单凭证 | 在角色配置中心为每个外部 MCP 角色签发独立 `role_id` 与 `secret`，合成为单 Bearer Token（`xcn_<role_id>.<secret>`）；服务端按凭证绑定强制写入 `actor` 身份并校验该角色的独立权限位，支持单角色停用与密钥轮换 | 避免单一全局 Token 无法区分操作来源，防止外部客户端自报伪造发言者身份，并实现按角色最小权限控制 |
| 本机回环兼容开关 | 回环地址可选开启「未认证回环以默认匿名外部角色访问」的兼容开关，远程访问始终强制白名单凭证 | 兼顾本机快速调试与多 Agent 严格审计 |
| 能力分级开关 | 按角色独立控制三档权限：Read / Post（默认开）、Map（可配置）、Run（默认关闭，需显式开启） | 防止外部 Agent 幻觉连环触发队列或意外修改跳线台 |
| 端口防断线护栏 | 仅允许外部更新内容与追加新端口，强拦截对画布已有端口的删除与顺序重排 | 保护 ComfyUI 下游连线不错位、不静默断线 |
| 隐私快照保护 | 处于 `final_only` 纯净终稿模式的节点，拒绝外部读取会话历史与写入操作 | 维持零过程泄露承诺 |

### 5.2 分阶段落地顺序

1. 阶段 1（内部底座与实时通道）：落地 `BaseProcessor` 四轴契约、原子消息流与发言者归属、旧 `chat_turns` 兼容迁移，以及 `PromptServer` WebSocket 实时广播与活跃会话聚焦上报。
2. 阶段 2（对外 MCP 与 `llms.txt` 闭环）：同源挂载 `POST /xcn_every_prompt/mcp`、`stdio` 轻桥、`/llms.txt` 与 `/sessions/{id}/context.md`，交付 Read / Post / Map / Run 四组原语、结构化错误反馈与安全护栏。
3. 阶段 3（会话重放与上下游兜底）：落地逐气泡锁定重放调度器、图片基数适配、步后契约闸门、三档兜底策略与顶部重放状态总览，并按同一基类平滑扩展更多纯函数 IO 与未来 ACP 端点。
