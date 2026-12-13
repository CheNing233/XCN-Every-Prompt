# XCN Every Prompt

XCN Every Prompt 是面向 ComfyUI 的多模态需求转换与提示词工作台节点。

项目聚焦将自然语言、参考素材与多轮协作过程，转换为下游工作流可直接消费的多路确定性资源（`STRING` 与单图 `IMAGE`），内部统一收口为一条闭环管线：

```text
Q (原始请求) → Render (确定文本 R) → Process (统一处理) → A (单轮结果)
  └──────────── 多轮沉淀为会话资源池 S（文本 + 输入/产出图片） ────────────┘
                                   ↓
             多路输出映射 F → O(String, j) = F_j(S) / O(Image, k) = F_k(S)
```

详细设计理念请见 [docs/ARCHITECTURE_PHILOSOPHY.md](docs/ARCHITECTURE_PHILOSOPHY.md)，工程实现与接口规格请见 [docs/DESIGN.md](docs/DESIGN.md)。

## 界面预览

### 画布节点内联工作台
> 节点内置多路输出标签栏、会话气泡时间线、单步重放控制与统一输入区（支持直接「发送到拼接」匿名胶囊与 `LoadImage` 懒加载连线）。

![ComfyUI 画布节点内联工作台](docs/assets/preview-node-canvas.jpg)

### 独立提示词工作台 · 会话编排与多路输出
> 左栏多轮会话编排与角色接力，右栏多路输出端口管理、胶囊自由组合、清洗规则开关与实时预览，支持完整快照 / 仅存结果切换。

![独立提示词工作台 - 会话编排与多路输出](docs/assets/preview-studio-compose.jpg)

### 独立提示词工作台 · 多源中英标签词典
> 聚合约 35.1 万条 Danbooru / e621 词条与 9.3 万条中文译名，支持中文释义、Wiki 速查、Danbooru 直达与一键可回退的上游 Git 词库更新。

![独立提示词工作台 - 多源中英标签词典](docs/assets/preview-studio-tags.jpg)

## 1. 核心特性

### 1.1 会话气泡时间线、多角色派发与「已渲染 / RAW」切换

节点内嵌界面与全屏工作台共享同一套基于 shadcn/ui 与 assistant-ui 的会话界面。

单次发送支持向一个或多个处理器同时派发（`Q → A₁ / A₂ / ...`），所有发送气泡均支持在「已渲染」与「RAW」之间一键切换：

1. 已渲染视图展示变量展开后实际送入处理的确定文本。
2. RAW 视图展示发送前的原始输入内容，方便复现与排查。
3. 气泡级重放控制：每条气泡支持在「固定结果」与「每次重算」之间独立切换，并支持对单条 `Q` / `A` 气泡执行单步重跑。

### 1.2 清晰的输入区分工：`/` 插入引用与 `@` 点名角色

输入区把「插入指令与引用」与「点名调度角色」拆分为两条清晰入口：

| 入口 | 定位 | 可插入内容 |
| :--- | :--- | :--- |
| `/` 或「插入」按钮 | 指令、变量与引用 | 快捷指令模板、随机词库抽词、历史消息引用、我的提示词库、上游连线文本（兼容 Jinja2 语法与 `{{ ... }}` 补全） |
| `@` 或角色选择器 | 角色点名与多角色派发 | 语言模型、图片反推、0 显存文本工具（规则集 / 自定义 Python 处理器） |
| 普通打字输入 | 被动词条补全 | 多源中英 Danbooru / e621 标签补全与 Wiki 速查（默认以 Submodule 接入全 5 类中文词典与 Wiki 库，支持通过工作台「拉取上游更新」或 `scripts/sync_tags.py` 以 sparse `git pull` 同步 ~35 万条最新英文总表，完整索引约 35.1 万词条 / 9.3 万中文译名） |

### 1.3 统一处理器体系、上下文控制与显存安全

所有处理器均直接消费 Render 层展开后的确定文本与图片附件：

| 处理器 | 能力 | 显存行为 |
| :--- | :--- | :--- |
| 直接发言 | 展开动态变量与引用并直接输出结果 | 不加载模型，0 显存占用 |
| 语言模型 | 合并纯文本与识图模型，支持本地 GGUF / HF 与外部 OpenAI 兼容 API；支持「带上下文 / 单轮」与流式输出控制 | 本地模型采用 L0/L1 运存预热/L2 显存热驻留三层调度，支持空闲 TTL 回收与 ComfyUI 出图前自动换出（0 MB 残留）；远程 API 不占用显存锁 |
| 图片反推 | 本地 WD14（`.safetensors` / `.onnx`）单次识图反推标签 | 反推完成后立刻卸载，释放全部显存 |
| 文本工具（FN） | 整词清洗规则集与自定义 Python 处理器（支持试运行） | 纯 CPU 执行，0 显存占用 |

本地 GGUF 模型默认通过常驻 NDJSON 子进程执行：连续对话可 0 ms 复用显存热模型，支持实时流式输出与中断，空闲超时或 ComfyUI 加载生图模型前自动退出子进程由操作系统回收全部 CUDA 显存。

加载本地模型前自动释放 ComfyUI 缓存，并与 ComfyUI 顶部显存释放按钮保持联动清理。

### 1.4 多路输出跳线台与「划词创建胶囊」（已定稿架构）

输出映射严格后置于 Process，对外收敛为 `STRING` 与单图 `IMAGE` 两种原生 ComfyUI 端口，在主节点上按需动态增删：

1. 文本输出 `O(String, j)` 统一为单一胶囊序列：留 1 枚胶囊即单源直出，放多枚胶囊即自由拼接（支持历史气泡、最新结果、上游连线、固定文本以及独立「换行 / 英文逗号」分隔胶囊）。
2. 划词创建胶囊：在聊天时间线任意发送气泡（`Q`）或结果气泡（`A`）上划选一段文字，松开即弹出悬浮栏，一键加入当前文本口或新建独立文本端口（并自动固定源气泡）。
3. 图片输出 `O(Image, k)` 坚持一图一口：直接从会话图片池（用户上传图、画布连线图与轮次产出图）点选 1 张图绑定为蓝色 `IMAGE` 端口。
4. 确定性感知与重放控制：每条消息独立控制「固定结果 / 每次重算」，输出跳线台实时标识各端口为「固定输出 / 随连线变 / 每次重算」，并支持一键「全部固定」。

### 1.5 两档工作流快照与 `.xcn-session.zip` 会话交接包

聊天草稿不污染历史库，点击 ComfyUI 运行工作流时自动将定稿去重存档，并提供两类流转载体：

1. 工作流内嵌快照：默认保存完整 `(S, F, O)` 轻量文本快照（保留多路映射与溯源）；可选切换为「仅最终结果」，彻底剥离聊天记录、草稿与会话 ID，实现零过程泄露分享。
2. 独立会话交接包（`.xcn-session.zip`）：一键导出完整 `(S, F, O)` 与全部真实图片附件资产，在新机器导入即可 100% 还原会话时间线、参考图与图片输出端口。

### 1.6 五功能区独立工作台

工作台基于原生顶层 `<dialog>` 实现，按五大功能区组织：

1. **会话编排**：会话时间线、多路输出跳线台与会话交接包导入导出。
2. **词库词典**：提示词库（SQLite + FTS5 全文搜索与工作流一键导入）、本地随机词表管理、中英标签词典检索与自定义标签补丁。
3. **历史存档**：出图定稿历史与运行重放快照检索。
4. **规则工具**：整词清洗规则集、文本工具（FN 规则 / Python 处理器试运行）与快捷指令模板。
5. **角色设置**：语言模型 / WD14 反推 / 文本工具 / 外部 MCP 准入角色（按角色独立 Token 与权限矩阵）及路径/显存全局设置。

## 2. 安装与画布连线

将插件目录符号链接或复制到 ComfyUI 的 `custom_nodes` 目录，并在 ComfyUI 的 Python 环境中安装依赖即可（推荐带上 `--recursive` 拉取默认词表 Submodule）：

```powershell
git clone --recursive https://github.com/CheNing233/XCN-Every-Prompt.git "<ComfyUI>\custom_nodes\xcn-every-prompt"
pip install -r requirements.txt

# 可选：一键通过原生 git 同步全部上游词表（含 sparse 拉取 ~35 万条最新 Danbooru/e621 总表）
python scripts/sync_tags.py
```

重启 ComfyUI 后，在画布搜索 `XCN Every Prompt (All-in-One)` 添加节点并按需连线：

| 端口 | 方向 | 作用 |
| :--- | :--- | :--- |
| `prompt`（默认 0 号口） | 输出（`STRING`） | 主文本输出，开箱连接下游文本编码器 |
| 自定义动态输出口（按需新增） | 输出（`STRING` / `IMAGE`） | 在输出跳线台新增的任意命名文本口（如 `style`、`t5`）或单图口（如 `depth_map`、`ref_face`） |
| `image` | 可选输入（懒加载） | 常驻连接 `LoadImage`；仅在重跑识图或透传连线图输出时触发上游求值 |
| `external_text` | 可选输入（懒加载） | 接入上游文本节点；仅在输出含连线胶囊或模板引用 `{{ external }}` 时求值 |

## 3. 前端构建与自动化测试

静态构建产物已输出至 `web/`（`web/xcn_every_prompt.js` 与 `web/css/studio.css`），ComfyUI 可直接加载，无需常驻前端构建服务。

修改前端源码（`frontend/`）后重新构建：

```powershell
cd frontend
npm run typecheck
npm run build
```

运行全部后端与前后端差分回归测试（需安装 `pytest`）：

```powershell
python -m pytest tests -v
```

## 4. 独立前端 Dev HMR 调试沙盒

`dev/start_dev.ps1` 默认以**真实节点与真实模型运行模式**启动，自动探测本机 ComfyUI Python 环境（CUDA / `llama_cpp` / WD14）与 `ComfyUI` 根目录，使用隔离的 `dev/.dev_data/{resources,runtime}/` 数据目录（不污染正式 `resources/` 与 `runtime/`）：

1. 默认运行真实 `XCN_EveryPrompt` 节点与真实本地/API 模型；如需纯离线快速 Mock，可传 `-Mock` 或在左下角 Dev 栏实时切换。
2. 监听 `web/` 与 Python 后端文件变更自动热更新；支持传 `-CleanData` 或在左下角点击「清空测试库」重置 `dev/.dev_data`。

```powershell
# 默认真实模式启动（自动探测本机 ComfyUI Python，默认 http://127.0.0.1:8300）
.\dev\start_dev.ps1

# 清空 dev 测试库并启动
.\dev\start_dev.ps1 -CleanData

# 显式指定离线 Mock 模式（使用隔离 dev/.venv）
.\dev\start_dev.ps1 -Mock

# 或双击运行 dev\start_dev.bat
```

## 5. 文档目录

| 文档 | 职责 |
| :--- | :--- |
| [docs/ARCHITECTURE_PHILOSOPHY.md](docs/ARCHITECTURE_PHILOSOPHY.md) | 多路输出核心抽象、`STRING` / `IMAGE` 双原语边界、划词胶囊、输出跳线台布局与文案规范 |
| [docs/DESIGN.md](docs/DESIGN.md) | 系统痛点解法、ComfyUI 动态端口契约、显存生命周期、存储结构、前端构建与 REST API 规格 |
| [docs/UNIFIED_PIPELINE_AND_REPLAY.md](docs/UNIFIED_PIPELINE_AND_REPLAY.md) | 统一 `QAAAAAA` 管线、多角色扇出、逐气泡重放与单步重跑规格 |
| [docs/STUDIO_MANAGEMENT_AND_ROLES.md](docs/STUDIO_MANAGEMENT_AND_ROLES.md) | 五大工作台分区、角色配置中心、本地资产与文本工具扩展规格 |
| [docs/EXTERNAL_AI_INTERFACE.md](docs/EXTERNAL_AI_INTERFACE.md) | MCP 外部 AI 接入协议、按角色 Token 鉴权与权限矩阵说明 |
| [DESIGN.md](DESIGN.md) | 前端暗色界面设计基线、色彩令牌与交互契约规范 |

## 6. 开源许可与上游致谢

本项目采用 [MIT License](LICENSE) 开源。预构建前端包（`web/`）及上游原样词表仓库（`resources/tags/repos/`）的来源与完整许可声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [resources/tags/README.md](resources/tags/README.md)：

- **全 5 类中文译名、俗称别名与中文说明**：原样接入 [amenorira/danbooru-tags-data-zh](https://github.com/amenorira/danbooru-tags-data-zh)（MIT，Git Submodule）。
- **Danbooru Wiki 释义与多语别称**：原样接入 [CheNing233/datasets_danbooru_tag_wiki](https://github.com/CheNing233/datasets_danbooru_tag_wiki)（Git Submodule）。
- **~35 万条最新英文标签总表**：通过工作台一键「拉取上游更新」或 `scripts/sync_tags.py` 以 sparse `git pull` 原样同步 [DraconicDragon/dbr-e621-lists-archive](https://github.com/DraconicDragon/dbr-e621-lists-archive)（The Unlicense，当前合并表约 34.97 万条，与中文及 Wiki 仓聚合索引约 35.14 万条 / 9.34 万中文译名）。
