# XCN Every Prompt 界面设计基线

本插件前端基于 shadcn/ui New York · Dark Zinc 暗色设计体系构建，并结合 ComfyUI 节点画布与提示词工作台场景，将主题强调色定为克制钴蓝 `#4F8FF7`。

所有样式隔离在 `.xcn-scope` 作用域内，入口文件为 `frontend/src/styles/globals.css`。

## 1. 色彩令牌

界面严格遵循 60 / 30 / 10 克制比例，组件中禁止硬编码彩虹 Tailwind 色值（emerald / amber / cyan / sky / violet / teal / orange 等）与杂色十六进制背景。

| 令牌 | 暗色取值 | 用途 |
| --- | --- | --- |
| `--background` | `oklch(14.1% 0.005 285.823)` | 工作台底板、凹槽输入框、提示词预览与拼接托盘 |
| `--card` / `--popover` | `oklch(21% 0.006 285.885)` | 面板卡片、消息气泡、浮层菜单与弹窗表面 |
| `--secondary` / `--muted` / `--accent` | `oklch(27.4% 0.006 286.033)` | 次级底色、分段器槽底、悬停反馈与当前选中行 |
| `--border` / `--input` | `oklch(27.4% 0.006 286.033)` / `oklch(37% 0.013 285.805)` | 1px 区域分隔线与输入框、描边按钮边框 |
| `--foreground` / `--muted-foreground` | `oklch(98.5% 0 0)` / `oklch(70.5% 0.015 286.067)` | 正文标题与辅助说明、只读元数据 |
| `--primary` / `--primary-foreground` | `#4F8FF7` / `#09090B` | 每屏唯一的主操作按钮、开启态开关与键盘焦点环 |
| `--info` / `--success` / `--warning` / `--destructive` | 暗色 4 组语义 oklch | 仅用于 6px 状态圆点、图标提示、极淡卡片叠色或错误提示 |

## 2. 控件交互契约

用户通过外形即可直接分辨是否可点击：

| 类别 | 可点击 | 规范 |
| --- | --- | --- |
| 主操作按钮（Primary） | 是 | `Button variant="default"`，每视图至多 1 个；悬停混入 12% `--background`，禁用不透明度 `0.55` |
| 次要操作按钮（Outline / Ghost） | 是 | 中性 `border-input` 描边或透明底悬停显底，圆角 `6px–8px`，禁止给次要按钮套彩色边框 |
| 分段与筛选控件 | 是 | 统一 `bg-muted` 槽底，选中项使用 `bg-background text-foreground ring-1 ring-border`，禁用 `rounded-full` 蓝底筛选胶囊 |
| 状态标记与只读元数据 | 否 | 无边框、无悬停态；使用 6px 语义圆点配 `foreground` / `muted-foreground` 文字，或在 `card` 上叠少量语义色并保持文字为 `foreground` |
| 计数胶囊与开关 | 仅开关可点 | `rounded-full` 仅用于 `Switch` 开关与 `Badge variant="pill"` 纯计数徽标 |
| 拼接可拖拽芯片 | 是（拖拽/点击/移除） | 中性圆角矩形（`rounded-md border-input bg-secondary/80`），自带拖拽手柄、6px 来源圆点与移除 `×` |

## 3. 排印、圆角与间距

- 字体族：UI 使用 `"Geist", "Inter", "Noto Sans SC", "Microsoft YaHei UI", system-ui, sans-serif`；提示词与代码使用 `"Geist Mono", "JetBrains Mono", "Cascadia Code", Consolas, monospace`，数字统一开启 `tabular-nums`。
- 图标：统一使用 Lucide 线性图标，不在按钮或标签文案中混用 emoji。
- 圆角阶梯：列表项与分段项 `6px`、按钮与输入框 `8px`、弹窗 `12px`、工作台外框 `14px`。
- 间距步进：遵循 4px 网格（`4 / 8 / 12 / 16 / 20 px`），状态切换过渡统一 `150ms`。
