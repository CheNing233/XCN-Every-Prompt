import { useEffect, useId, useRef, useState, type FormEvent } from "react";
import { Copy, Plus, RotateCcw, Save, Trash2 } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { xcnApi, type ConfigResponse, type SkillItem } from "@/lib/api";
import { buildSkillToken } from "@/lib/jinja-tokens";
import { cn } from "@/lib/utils";

export const XCN_CONFIG_SAVED_EVENT = "xcn-every-prompt:config-saved";
export type ConfigSavedEvent = CustomEvent<() => Promise<ConfigResponse>>;

export async function notifyConfigSaved(onConfigSaved: () => Promise<void> | void) {
  let request: Promise<ConfigResponse> | undefined;
  window.dispatchEvent(new CustomEvent(XCN_CONFIG_SAVED_EVENT, { detail: () => request ??= xcnApi.getConfig() }));
  await onConfigSaved();
}

export interface SkillsSubTabProps {
  active?: boolean;
  onConfigSaved: () => Promise<void> | void;
}

type SkillDraft = Pick<SkillItem, "id" | "label" | "description" | "instruction">;
type SkillAction = "save" | "reset" | "delete";

const EMPTY_SKILL: SkillDraft = { id: "", label: "", description: "", instruction: "" };
const SKILL_ID_PATTERN = "[a-zA-Z0-9][a-zA-Z0-9_\\-]{0,63}";
const FIELD_CLASS = "grid min-w-0 gap-1.5 text-xs text-muted-foreground";
const ACTION_CLASS = "";
const ACTION_MESSAGES = {
  save: "Skill 已保存",
  reset: "已恢复默认 Skill",
  delete: "Skill 已删除",
};

function SkillBadge({ item }: { item: SkillItem }) {
  return (
    <Badge variant={item.is_modified ? "warning" : item.builtin ? "outline" : "secondary"}>
      {item.builtin ? (item.is_modified ? "已修改" : "内置") : "自定义"}
    </Badge>
  );
}

export function SkillsSubTab({ active = true, onConfigSaved }: SkillsSubTabProps) {
  const [items, setItems] = useState<SkillItem[]>([]);
  const [skillsDir, setSkillsDir] = useState("resources/skills/");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [edits, setEdits] = useState<SkillDraft | null>(null);
  const [loading, setLoading] = useState(true);
  const [reload, setReload] = useState(0);
  const [loadError, setLoadError] = useState("");
  const [pending, setPending] = useState<SkillAction | null>(null);
  const [notice, setNotice] = useState<{ text: string; failed?: boolean } | null>(null);
  const loadVersion = useRef(0);
  const headingId = useId();
  const idHint = useId();

  useEffect(() => {
    if (!active) return;
    const version = ++loadVersion.current;
    setLoading(true);
    setLoadError("");
    void xcnApi.listSkills()
      .then((response) => {
        if (loadVersion.current === version) {
          setItems(response.items);
          if (response.skills_dir) setSkillsDir(response.skills_dir);
        }
      })
      .catch((error: unknown) => {
        if (loadVersion.current === version) setLoadError(error instanceof Error ? error.message : String(error));
      })
      .finally(() => {
        if (loadVersion.current === version) setLoading(false);
      });
    return () => { ++loadVersion.current; };
  }, [active, reload]);

  const isNew = selectedId === "";
  const selected = isNew ? undefined : items.find((item) => item.id === selectedId) ?? items[0];
  const draft = edits ?? (isNew ? EMPTY_SKILL : selected);
  const skillId = draft?.id.trim() || "";
  const invocation = skillId ? buildSkillToken(skillId) : "";
  const busy = loading || pending !== null;

  function select(id: string) {
    setSelectedId(id);
    setEdits(null);
    setNotice(null);
  }

  function edit(patch: Partial<SkillDraft>) {
    if (!draft) return;
    setEdits((current) => ({ ...(current ?? draft), ...patch }));
    setNotice(null);
  }

  async function mutate(action: SkillAction) {
    if (busy || !draft) return;
    if (action === "save") {
      if (isNew && items.some((item) => item.id.toLowerCase() === skillId.toLowerCase())) {
        setNotice({ text: "该 Skill ID 已存在", failed: true });
        return;
      }
      if (!draft.instruction?.trim()) {
        setNotice({ text: "请输入系统指令", failed: true });
        return;
      }
    }

    setPending(action);
    setNotice(null);
    let saved = false;
    try {
      if (action === "delete") {
        const response = await xcnApi.deleteSkill(skillId);
        setItems(response.items);
        setSelectedId(null);
      } else {
        const response = action === "reset"
          ? await xcnApi.resetSkill(skillId)
          : await xcnApi.saveSkill({ ...draft, id: skillId, instruction: draft.instruction ?? "" });
        setItems(response.items);
        setSelectedId(response.item.id);
      }
      saved = true;
      ++loadVersion.current;
      setLoading(false);
      setEdits(null);
      await notifyConfigSaved(onConfigSaved);
      setNotice({ text: ACTION_MESSAGES[action] });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setNotice({ text: saved ? `${ACTION_MESSAGES[action]}，刷新失败 · ${message}` : message, failed: true });
    } finally {
      setPending(null);
    }
  }

  function save(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void mutate("save");
  }

  async function copyInvocation() {
    try {
      await navigator.clipboard.writeText(invocation);
      setNotice({ text: "已复制调用语法" });
    } catch {
      setNotice({ text: "无法写入剪贴板，请手动复制", failed: true });
    }
  }

  return (
    <div className="grid min-w-0 gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-border bg-card px-3 py-2 text-xs text-muted-foreground">
        <p className="m-0 min-w-0">
          本地指令目录 <code className="break-all font-mono text-foreground">{skillsDir}</code>
        </p>
        <span>支持直接在目录内编辑 <code>.md</code> / <code>.json</code> / <code>.txt</code> 文件</span>
      </div>
      <div className="grid min-w-0 items-start gap-3 md:grid-cols-[248px_minmax(0,1fr)] lg:grid-cols-[288px_minmax(0,1fr)]">
      <aside className="flex min-w-0 flex-col rounded-xl border border-border bg-card" aria-label="指令模板列表">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border px-3 py-2.5">
          <h2 className="m-0 text-sm font-semibold">指令模板</h2>
          <Button size="sm" className={ACTION_CLASS} disabled={busy || Boolean(loadError)} onClick={() => select("")}>
            <Plus className="size-3.5" aria-hidden="true" /> 新建模板
          </Button>
        </div>
        <div className="max-h-[min(38vh,18rem)] space-y-1 overflow-y-auto overflow-x-hidden p-2 [scrollbar-gutter:stable] md:max-h-[clamp(14rem,58vh,36rem)]">
          {loading && !items.length && <p role="status" className="p-2 text-xs text-muted-foreground">正在加载指令模板…</p>}
          {loadError && (
            <div className="grid gap-2 p-2 text-xs">
              <p role="alert" className="break-words text-destructive">{loadError}</p>
              <Button size="sm" className="justify-self-start" onClick={() => setReload((count) => count + 1)}>重试</Button>
            </div>
          )}
          {isNew && (
            <div className="rounded-md border border-input bg-accent px-2.5 py-2 text-xs font-medium text-foreground">
              {draft?.label.trim() || "新建模板"}
            </div>
          )}
          {items.map((item) => (
            <button
              key={item.id}
              type="button"
              aria-pressed={item.id === selected?.id}
              disabled={pending !== null}
              onClick={() => select(item.id)}
              className={cn(
                "grid min-h-11 w-full min-w-0 grid-cols-[minmax(0,1fr)_auto] items-center gap-2 rounded-md border border-transparent px-2.5 py-1.5 text-left transition-colors duration-150 hover:bg-accent/60 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring",
                item.id === selected?.id && "border-input bg-accent",
              )}
            >
              <span className="grid min-w-0 gap-0.5">
                <span className="truncate text-xs font-medium" title={item.label}>{item.label || item.id}</span>
                <span className="truncate font-mono text-[10.5px] text-muted-foreground" title={item.id}>{item.id}</span>
              </span>
              <SkillBadge item={item} />
            </button>
          ))}
          {!busy && !loadError && !items.length && !isNew && (
            <p className="p-2 text-xs text-muted-foreground">暂无指令模板</p>
          )}
        </div>
      </aside>

      {draft && (
        <form
          aria-labelledby={headingId}
          aria-busy={pending !== null}
          onSubmit={save}
          className="grid min-w-0 gap-3 rounded-xl border border-border bg-card p-3 sm:p-4"
        >
          <div className="flex flex-wrap items-center gap-2 border-b border-border pb-3">
            <h2 id={headingId} className="m-0 min-w-0 text-sm font-semibold break-words">
              {isNew ? "新建模板" : selected?.label || selected?.id}
            </h2>
            {selected && <SkillBadge item={selected} />}
          </div>
          <fieldset disabled={busy} className="grid min-w-0 gap-3">
            <div className="grid min-w-0 gap-3 sm:grid-cols-2">
              <label className={FIELD_CLASS}>
                Skill ID
                <Input
                  name="id"
                  value={draft.id}
                  readOnly={!isNew}
                  required={isNew}
                  pattern={isNew ? SKILL_ID_PATTERN : undefined}
                  maxLength={isNew ? 64 : undefined}
                  aria-describedby={isNew ? idHint : undefined}
                  className="font-mono"
                  onChange={(event) => edit({ id: event.currentTarget.value })}
                />
                {isNew && <span id={idHint}>仅限字母、数字、下划线或连字符，最多 64 位。</span>}
              </label>
              <label className={FIELD_CLASS}>
                显示名称
                <Input name="label" value={draft.label} onChange={(event) => edit({ label: event.currentTarget.value })} />
              </label>
            </div>
            <label className={FIELD_CLASS}>
              简短描述
              <Input name="description" value={draft.description} onChange={(event) => edit({ description: event.currentTarget.value })} />
            </label>
            <div className="flex flex-wrap items-end gap-2">
              <label className={cn(FIELD_CLASS, "flex-1 basis-48")}>
                Jinja 调用语法
                <Input readOnly value={invocation} placeholder="填写 Skill ID 后生成" className="font-mono" />
              </label>
              <Button className={ACTION_CLASS} disabled={!invocation || busy} onClick={() => void copyInvocation()}>
                <Copy className="size-3.5" aria-hidden="true" /> 复制写法
              </Button>
            </div>
            <label className={FIELD_CLASS}>
              指令内容（必填）
              <Textarea
                name="instruction"
                value={draft.instruction ?? ""}
                required
                rows={9}
                className="resize-y font-mono leading-relaxed"
                onChange={(event) => edit({ instruction: event.currentTarget.value })}
              />
            </label>
          </fieldset>
          <div className="flex flex-wrap items-center gap-2 border-t border-border pt-3">
            <Button type="submit" variant="default" size="sm" disabled={busy}>
              <Save className="size-3.5" aria-hidden="true" /> {pending === "save" ? "保存中…" : "保存模板"}
            </Button>
            {selected?.builtin ? (
              <Button size="sm" disabled={busy} onClick={() => void mutate("reset")}>
                <RotateCcw className="size-3.5" aria-hidden="true" /> {pending === "reset" ? "恢复中…" : "恢复默认"}
              </Button>
            ) : selected ? (
              <Button size="sm" variant="destructive"
                disabled={busy} onClick={() => void mutate("delete")}>
                <Trash2 className="size-3.5" aria-hidden="true" /> {pending === "delete" ? "删除中…" : "删除模板"}
              </Button>
            ) : null}
          </div>
          {notice && <p role={notice.failed ? "alert" : "status"} className={cn("text-xs break-words", notice.failed ? "text-destructive" : "text-muted-foreground")}>{notice.text}</p>}
        </form>
      )}
      {!draft && notice && (
        <p role={notice.failed ? "alert" : "status"} className={cn("p-3 text-xs", notice.failed ? "text-destructive" : "text-muted-foreground")}>{notice.text}</p>
      )}
      </div>
    </div>
  );
}
