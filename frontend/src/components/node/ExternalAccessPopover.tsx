import * as React from "react";
import { Check, Copy, Link2, ShieldAlert, ShieldCheck, Terminal, X } from "lucide-react";
import { showToast, xcnApi, type ChatSession, type McpRoleConfig, type SnapshotMode, type XcnConfig } from "@/lib/api";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { cn } from "@/lib/utils";

export function getMcpRoleToken(role: McpRoleConfig): string {
  const prefix = `xcn_${role.id}.`;
  const tokenSecret = role.token?.startsWith(prefix) ? role.token.slice(prefix.length) : "";
  const secret = [tokenSecret, role.secret?.trim()].find((value) => value && /^[A-Za-z0-9_-]+$/.test(value));
  return secret ? prefix + secret : "";
}

export function buildMcpStdioConfig(token?: string): string {
  return JSON.stringify({
    mcpServers: {
      "xcn-every-prompt": {
        command: "python",
        args: ["-m", "xcn_every_prompt.mcp_stdio", "--url", xcnApi.getMcpHttpUrl()],
        ...(token ? { env: { XCN_MCP_TOKEN: token } } : {}),
      },
    },
  }, null, 2);
}

export async function copyExternalAccessText(text: string, label: string) {
  try {
    await navigator.clipboard.writeText(text);
    return { text: `已复制${label}`, failed: false };
  } catch {
    return { text: "无法写入剪贴板，请手动复制", failed: true };
  }
}

export interface ExternalAccessPopoverProps {
  session: ChatSession;
  snapshotMode: SnapshotMode;
  isPureFinalMode?: boolean;
  config?: XcnConfig | null;
  portalContainer?: HTMLElement | null;
  compact?: boolean;
  onSessionUpdated?: (session: ChatSession) => void;
  onOpenSecuritySettings?: () => void;
}

export const ExternalAccessPopover: React.FC<ExternalAccessPopoverProps> = ({
  session,
  snapshotMode,
  isPureFinalMode = false,
  config,
  portalContainer,
  compact = false,
  onSessionUpdated,
  onOpenSecuritySettings,
}) => {
  const [open, setOpen] = React.useState(false);
  const [aliasDraft, setAliasDraft] = React.useState(session.alias || "");
  const [savingAlias, setSavingAlias] = React.useState(false);
  const [selectedRoleId, setSelectedRoleId] = React.useState("");
  const [copyNotice, setCopyNotice] = React.useState<Awaited<ReturnType<typeof copyExternalAccessText>> | null>(null);
  const aliasId = React.useId();
  const roleSelectId = React.useId();

  React.useEffect(() => {
    if (open) {
      setAliasDraft(session.alias || "");
    }
  }, [open, session.alias]);

  const extCfg = config?.external_access;
  const roles = extCfg?.mcp_roles ?? [];
  const role = roles.find((item) => item.id === selectedRoleId) ?? roles.find((item) => item.enabled) ?? roles[0];
  const permissions = role ?? extCfg;
  const allowRemote = Boolean(permissions?.allow_remote);
  const allowReadPost = permissions?.allow_read_post !== false;
  const allowMap = permissions?.allow_map !== false;
  const allowRun = Boolean(permissions?.allow_run);
  const isFinalOnly = isPureFinalMode || snapshotMode === "final_only";

  const idOrAlias = (session.alias || "").trim() || session.id || "default";
  const mcpUrl = xcnApi.getMcpHttpUrl();
  const contextMdUrl = xcnApi.getSessionContextMdUrl(idOrAlias);
  const llmsTxtUrl = xcnApi.getLlmsTxtUrl();

  const roleToken = role ? getMcpRoleToken(role) : "";
  const previewToken = role
    ? `xcn_${role.id}.<role_secret>`
    : (extCfg?.allow_remote && extCfg.bearer_token) || extCfg?.allow_unauthenticated_loopback === false
      ? "<your_bearer_token>"
      : undefined;
  const stdioConfigSnippet = open ? buildMcpStdioConfig(previewToken) : "";

  function copyText(text: string, label: string) {
    void copyExternalAccessText(text, label).then(setCopyNotice);
  }

  const handleSaveAlias = async () => {
    if (isPureFinalMode || savingAlias) return;
    setSavingAlias(true);
    try {
      const res = await xcnApi.updateSession(session.id, { alias: aliasDraft.trim() });
      if (res.session) {
        onSessionUpdated?.(res.session);
      }
      showToast(aliasDraft.trim() ? `已保存别名：${aliasDraft.trim()}` : "已清空会话别名");
    } catch (err) {
      showToast(err instanceof Error ? err.message : String(err), true);
    } finally {
      setSavingAlias(false);
    }
  };

  return (
    <Popover open={open} onOpenChange={(next) => {
      if (next) setCopyNotice(null);
      setOpen(next);
    }}>
      <PopoverTrigger asChild>
        <Button
          size="xs"
          variant="outline"
          title="外部 AI 接入（MCP）"
          className={cn(
            compact ? "h-6.5 px-1.5 text-[10.5px]" : "h-7.5 px-2 text-xs"
          )}
        >
          <Link2 className="h-3 w-3 text-muted-foreground" />
          外部接入
        </Button>
      </PopoverTrigger>
      <PopoverContent
        container={portalContainer}
        align="end"
        side="bottom"
        sideOffset={6}
        onPointerDown={(e) => e.stopPropagation()}
        onKeyDown={(e) => e.stopPropagation()}
        onWheel={(e) => e.stopPropagation()}
        className="w-[min(390px,92vw)] max-h-[var(--radix-popover-content-available-height)] space-y-2.5 overflow-y-auto overflow-x-hidden p-3 text-xs [scrollbar-gutter:stable]"
      >
        <div className="flex items-center justify-between border-b border-border pb-1.5">
          <div className="flex items-center gap-1.5 font-semibold text-foreground">
            <Terminal className="h-3.5 w-3.5 text-muted-foreground" />
            <span>外部 AI 接入（MCP）</span>
          </div>
          <button
            type="button"
            onClick={() => setOpen(false)}
            className="rounded p-0.5 text-muted-foreground hover:bg-accent hover:text-foreground"
            aria-label="关闭外部接入弹窗"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>

        {isFinalOnly && (
          <div className="flex items-start gap-1.5 rounded-md border border-border bg-[color-mix(in_oklch,var(--card)_88%,var(--warning))] p-2 text-[11px] text-foreground">
            <ShieldAlert className="mt-0.5 h-3.5 w-3.5 shrink-0 text-warning" />
            <span>
              当前会话处于「仅存结果」隐私模式，外部助手无法读取历史或写入消息。
            </span>
          </div>
        )}

        {/* Session ID & Alias */}
        <div className="space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="text-muted-foreground">会话 ID：</span>
            <div className="flex items-center gap-1 min-w-0">
              <code className="truncate rounded bg-secondary px-1.5 py-0.5 font-mono text-[10.5px] text-foreground">
                {session.id}
              </code>
              <Button
                size="xs"
                variant="ghost"
                onClick={() => copyText(session.id, "会话 ID")}
                className="h-5 w-5 p-0"
                title="复制会话 ID"
              >
                <Copy className="h-3 w-3" />
              </Button>
            </div>
          </div>

          <div className="space-y-1">
            <label htmlFor={aliasId} className="text-[10.5px] text-muted-foreground">
              会话别名（便于外部助手按名称查找）
            </label>
            <div className="flex items-center gap-1">
              <Input
                id={aliasId}
                value={aliasDraft}
                disabled={isPureFinalMode || savingAlias}
                onChange={(e) => setAliasDraft(e.target.value)}
                onKeyDown={(e) => {
                  e.stopPropagation();
                  if (e.key === "Enter") {
                    e.preventDefault();
                    void handleSaveAlias();
                  }
                }}
                placeholder="例如：hero-scene"
                className="h-7 flex-1 font-mono text-[11px]"
              />
              <Button
                size="xs"
                variant="default"
                disabled={isPureFinalMode || savingAlias}
                onClick={() => void handleSaveAlias()}
                className="h-7 px-2 text-[11px]"
              >
                <Check className="h-3 w-3" />
                保存
              </Button>
              {session.alias && (
                <Button
                  size="xs"
                  variant="outline"
                  onClick={() => copyText(session.alias || "", "会话别名")}
                  title="复制会话别名"
                  className="h-7 w-7 p-0"
                >
                  <Copy className="h-3 w-3" />
                </Button>
              )}
            </div>
          </div>
        </div>

        {/* Endpoints */}
        <div className="space-y-1.5 rounded-lg border border-border bg-background p-2">
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="shrink-0 text-muted-foreground">HTTP MCP</span>
            <div className="flex min-w-0 items-center gap-1">
              <span className="truncate font-mono text-[10.5px] text-foreground">{mcpUrl}</span>
              <Button
                size="xs"
                variant="ghost"
                onClick={() => copyText(mcpUrl, "HTTP MCP 地址")}
                aria-label="复制 HTTP MCP 地址"
                className="h-5 w-5 shrink-0 p-0"
              >
                <Copy className="h-3 w-3" />
              </Button>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="shrink-0 text-muted-foreground">context.md</span>
            <div className="flex min-w-0 items-center gap-1">
              <span className="truncate font-mono text-[10.5px] text-foreground">
                {contextMdUrl}
              </span>
              <Button
                size="xs"
                variant="ghost"
                onClick={() => copyText(contextMdUrl, "context.md 地址")}
                aria-label="复制 context.md 地址"
                className="h-5 w-5 shrink-0 p-0"
              >
                <Copy className="h-3 w-3" />
              </Button>
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 text-[11px]">
            <span className="shrink-0 text-muted-foreground">llms.txt</span>
            <div className="flex min-w-0 items-center gap-1">
              <span className="truncate font-mono text-[10.5px] text-foreground/85">
                {llmsTxtUrl}
              </span>
              <Button
                size="xs"
                variant="ghost"
                onClick={() => copyText(llmsTxtUrl, "llms.txt 地址")}
                aria-label="复制 llms.txt 地址"
                className="h-5 w-5 shrink-0 p-0"
              >
                <Copy className="h-3 w-3" />
              </Button>
            </div>
          </div>
        </div>

        {/* mcp_stdio JSON Config */}
        <div className="space-y-1">
          {role ? (
            <div className="grid gap-1.5 pb-1">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <label htmlFor={roleSelectId} className="text-muted-foreground">MCP 角色</label>
                <div className="flex items-center gap-1.5">
                  <Badge variant="outline" className="tabular-nums">{roles.length} 个角色</Badge>
                  {onOpenSecuritySettings && (
                    <button
                      type="button"
                      onClick={() => {
                        setOpen(false);
                        onOpenSecuritySettings();
                      }}
                      className="text-[10.5px] text-primary hover:underline"
                    >
                      + 添加
                    </button>
                  )}
                </div>
              </div>
              <Select value={role.id} onValueChange={(id) => {
                setSelectedRoleId(id);
                setCopyNotice(null);
              }}>
                <SelectTrigger id={roleSelectId}><SelectValue /></SelectTrigger>
                <SelectContent container={portalContainer}>
                  {roles.map((item) => (
                    <SelectItem key={item.id} value={item.id}>
                      {item.name || item.id} · {item.id}{item.enabled === false ? " · 已停用" : ""}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          ) : (
            <div className="flex items-center justify-between gap-2 rounded-md border border-dashed border-border px-2 py-1.5 text-[11px]">
              <span className="text-muted-foreground">尚未添加 MCP 角色（支持多个独立凭证）</span>
              {onOpenSecuritySettings && (
                <button
                  type="button"
                  onClick={() => {
                    setOpen(false);
                    onOpenSecuritySettings();
                  }}
                  className="shrink-0 font-medium text-primary hover:underline"
                >
                  去添加
                </button>
              )}
            </div>
          )}
          <div className="flex items-center justify-between text-[10.5px] text-muted-foreground">
            <span>MCP stdio 配置</span>
            <button
              type="button"
              onClick={() => copyText(
                buildMcpStdioConfig(roleToken || previewToken),
                "MCP 配置 JSON",
              )}
              className="inline-flex items-center gap-1 text-primary hover:underline"
            >
              <Copy className="h-2.5 w-2.5" />
              复制 JSON
            </button>
          </div>
          <pre
            onWheel={(e) => e.stopPropagation()}
            className="max-h-28 overflow-y-auto overflow-x-hidden rounded-md border border-border bg-secondary p-2 font-mono text-[10px] leading-relaxed break-all whitespace-pre-wrap select-text [scrollbar-gutter:stable]"
          >
            {stdioConfigSnippet}
          </pre>
          {role && (
            <p className="text-[10.5px] text-muted-foreground">
              {roleToken ? "预览已隐藏 Token，复制时会自动填入。" : "请用完整 Token 替换配置中的占位符。"}
            </p>
          )}
        </div>
        {copyNotice && (
          <p role={copyNotice.failed ? "alert" : "status"} className={cn(
            "text-[10.5px]", copyNotice.failed ? "text-destructive" : "text-muted-foreground",
          )}>{copyNotice.text}</p>
        )}

        {/* Capability Switch Status */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 border-t border-border pt-2">
          <div className="flex flex-wrap items-center gap-1">
            <Badge
              variant={allowRemote ? "warning" : "secondary"}
              className="px-1.5 py-0 text-[9.5px]"
            >
              <ShieldCheck className="h-2.5 w-2.5" />
              {allowRemote ? "局域网开" : "仅本机"}
            </Badge>
            <Badge
              variant={allowReadPost ? "success" : "destructive"}
              className="px-1.5 py-0 text-[9.5px]"
            >
              读写 {allowReadPost ? "开" : "关"}
            </Badge>
            <Badge
              variant={allowMap ? "success" : "secondary"}
              className="px-1.5 py-0 text-[9.5px]"
            >
              输出 {allowMap ? "开" : "关"}
            </Badge>
            <Badge
              variant={allowRun ? "warning" : "secondary"}
              className="px-1.5 py-0 text-[9.5px]"
            >
              出图 {allowRun ? "开" : "关"}
            </Badge>
          </div>
          {onOpenSecuritySettings && (
            <button
              type="button"
              onClick={() => {
                setOpen(false);
                onOpenSecuritySettings();
              }}
              className="text-[10.5px] text-primary hover:underline"
            >
              权限设置
            </button>
          )}
        </div>
      </PopoverContent>
    </Popover>
  );
};
