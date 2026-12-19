import * as React from "react";
import {
  AlertTriangle,
  Archive,
  ChevronDown,
  ChevronRight,
  Clock,
  Dices,
  FolderKanban,
  FolderPlus,
  GitFork,
  Link2,
  Loader2,
  Lock,
  MoreHorizontal,
  MoveRight,
  Pencil,
  Pin,
  PinOff,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Unlock,
  X,
} from "lucide-react";
import {
  showToast,
  xcnApi,
  type ChatSession,
  type PersistedComfyWorkflow,
  type RunSnapshotItem,
  type WorkflowProject,
} from "@/lib/api";
import type { CanvasTabInfo } from "@/lib/canvas-bridge";
import { cn } from "@/lib/utils";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

export interface SessionSnapshotsBucket {
  preview: RunSnapshotItem | null;
  items: RunSnapshotItem[];
  loading?: boolean;
  loaded?: boolean;
}

export interface ProjectSidebarProps {
  projects: WorkflowProject[];
  sessions: ChatSession[];
  activeProjectId: string;
  activeSessionId: string;
  activeSnapshotRef?: number | "preview" | null;
  activeSnapshotUnlockSeed?: boolean;
  snapshotsBySession?: Record<string, SessionSnapshotsBucket>;
  previewReplayBusySessionId?: string | null;
  liveCanvasTabs?: CanvasTabInfo[];
  portalContainer?: HTMLElement | null;
  loading?: boolean;
  onSelectSession: (session: ChatSession, project?: WorkflowProject | null) => void;
  onSelectSnapshot?: (
    session: ChatSession,
    snapRef: number | "preview" | null,
    project?: WorkflowProject | null
  ) => void;
  onLoadSessionSnapshots?: (sessionId: string) => Promise<void> | void;
  onRunPreviewReplay?: (session: ChatSession) => Promise<void> | void;
  onToggleSnapshotPin?: (snap: RunSnapshotItem) => Promise<void> | void;
  onDeleteSnapshot?: (snap: RunSnapshotItem) => Promise<void> | void;
  onClearPreviewSnapshot?: (sessionId: string) => Promise<void> | void;
  onPruneUnpinnedSnapshots?: (sessionId: string) => Promise<void> | void;
  onSelectProject: (project: WorkflowProject) => void;
  onRefreshAll: () => Promise<void> | void;
  onSessionCreated?: (session: ChatSession, project: WorkflowProject) => void;
  onSessionDeleted?: (deletedSid: string, nextSid: string) => void;
}

function formatSnapShortTime(ts?: number): string {
  if (!ts || !Number.isFinite(ts)) return "";
  try {
    const d = new Date(ts * 1000);
    const pad = (n: number) => String(n).padStart(2, "0");
    return `${pad(d.getHours())}:${pad(d.getMinutes())}`;
  } catch {
    return "";
  }
}

function extractSnapSummary(snap: RunSnapshotItem): string {
  for (const out of snap.outputs || []) {
    if (out && typeof out === "object" && String(out.kind || "string").toLowerCase() === "string") {
      const v = String(out.value || "").trim();
      if (v) return v;
    }
  }
  return "";
}

function normalizeMatchName(raw: string): string {
  return String(raw || "")
    .trim()
    .replace(/\\/g, "/")
    .replace(/^workflows\//i, "")
    .replace(/\.json$/i, "")
    .toLowerCase();
}

export function ProjectSidebar({
  projects,
  sessions,
  activeProjectId,
  activeSessionId,
  activeSnapshotRef = null,
  activeSnapshotUnlockSeed = false,
  snapshotsBySession = {},
  previewReplayBusySessionId = null,
  liveCanvasTabs = [],
  portalContainer,
  loading = false,
  onSelectSession,
  onSelectSnapshot,
  onLoadSessionSnapshots,
  onRunPreviewReplay,
  onToggleSnapshotPin,
  onDeleteSnapshot,
  onClearPreviewSnapshot,
  onPruneUnpinnedSnapshots,
  onSelectProject,
  onRefreshAll,
  onSessionCreated,
  onSessionDeleted,
}: ProjectSidebarProps) {
  const [search, setSearch] = React.useState("");
  const [collapsedProjects, setCollapsedProjects] = React.useState<Record<string, boolean>>({});
  const [showArchivedByProject, setShowArchivedByProject] = React.useState<Record<string, boolean>>({});
  const [expandedSessions, setExpandedSessions] = React.useState<Record<string, boolean>>({});
  const [showAllSnapsBySession, setShowAllSnapsBySession] = React.useState<Record<string, boolean>>({});

  // Auto-expand active session once it has snapshots or a preview snapshot (unless user explicitly collapsed it)
  React.useEffect(() => {
    if (!activeSessionId) return;
    const bucket = snapshotsBySession[activeSessionId];
    const hasAny = Boolean(bucket?.preview || (bucket?.items?.length || 0) > 0 || activeSnapshotRef !== null);
    if (!hasAny) return;
    setExpandedSessions((prev) => {
      if (activeSessionId in prev) return prev;
      return { ...prev, [activeSessionId]: true };
    });
  }, [activeSessionId, snapshotsBySession, activeSnapshotRef]);

  const toggleSessionExpand = (sess: ChatSession, e: React.MouseEvent) => {
    e.stopPropagation();
    const cur = Boolean(expandedSessions[sess.id]);
    const next = !cur;
    setExpandedSessions((prev) => ({ ...prev, [sess.id]: next }));
    if (next) {
      void onLoadSessionSnapshots?.(sess.id);
    }
  };

  // Bind persisted ComfyUI workflow dialog (create new project or rebind disconnected project)
  const [bindDialogMode, setBindDialogMode] = React.useState<
    null | { type: "create" } | { type: "rebind"; project: WorkflowProject }
  >(null);
  const [comfyWorkflows, setComfyWorkflows] = React.useState<PersistedComfyWorkflow[]>([]);
  const [workflowsLoading, setWorkflowsLoading] = React.useState(false);
  const [workflowsDir, setWorkflowsDir] = React.useState("");
  const [wfSearch, setWfSearch] = React.useState("");
  const [selectedWfKey, setSelectedWfKey] = React.useState("");
  const [customProjectName, setCustomProjectName] = React.useState("");
  const [busy, setBusy] = React.useState(false);

  // Rename project dialog
  const [renameProject, setRenameProject] = React.useState<WorkflowProject | null>(null);
  const [renameProjectDraft, setRenameProjectDraft] = React.useState("");

  // Delete project confirmation dialog
  const [deleteProjectTarget, setDeleteProjectTarget] = React.useState<WorkflowProject | null>(null);

  // Move session dialog
  const [moveSessionTarget, setMoveSessionTarget] = React.useState<ChatSession | null>(null);
  const [moveDestProjectId, setMoveDestProjectId] = React.useState("");

  // Clear all temporary projects confirmation
  const [clearTempOpen, setClearTempOpen] = React.useState(false);

  const onlineWorkflowNames = React.useMemo(() => {
    const set = new Set<string>();
    for (const tab of liveCanvasTabs) {
      if (tab.workflowName) {
        set.add(normalizeMatchName(tab.workflowName));
      }
    }
    return set;
  }, [liveCanvasTabs]);

  const persistentProjects = React.useMemo(
    () => projects.filter((p) => !p.is_temporary),
    [projects]
  );
  const tempProjects = React.useMemo(
    () => projects.filter((p) => p.is_temporary),
    [projects]
  );

  const sessionsByProject = React.useMemo(() => {
    const map = new Map<string, ChatSession[]>();
    const orphans: ChatSession[] = [];
    for (const s of sessions) {
      const pid = String(s.project_id || "").trim();
      if (!pid) {
        orphans.push(s);
      } else {
        const list = map.get(pid) || [];
        list.push(s);
        map.set(pid, list);
      }
    }
    return { map, orphans };
  }, [sessions]);

  const q = search.trim().toLowerCase();

  const filterProjectSessions = React.useCallback(
    (proj: WorkflowProject, list: ChatSession[]) => {
      if (!q) return { visible: true, items: list };
      const projHit =
        proj.name.toLowerCase().includes(q) ||
        (proj.workflow_key || "").toLowerCase().includes(q);
      if (projHit) return { visible: true, items: list };
      const matched = list.filter(
        (s) =>
          (s.title || "").toLowerCase().includes(q) ||
          (s.alias || "").toLowerCase().includes(q) ||
          s.id.toLowerCase().includes(q)
      );
      return { visible: matched.length > 0, items: matched };
    },
    [q]
  );

  const openBindWorkflowDialog = React.useCallback(
    async (mode: { type: "create" } | { type: "rebind"; project: WorkflowProject }) => {
      setBindDialogMode(mode);
      setWfSearch("");
      setSelectedWfKey("");
      setCustomProjectName(mode.type === "rebind" ? mode.project.name : "");
      setWorkflowsLoading(true);
      try {
        const res = await xcnApi.listComfyWorkflows();
        setComfyWorkflows(res.items || []);
        setWorkflowsDir(res.workflows_dir || "");
      } catch (err) {
        showToast(err instanceof Error ? err.message : "读取 ComfyUI 已保存工作流失败", true);
        setComfyWorkflows([]);
      } finally {
        setWorkflowsLoading(false);
      }
    },
    []
  );

  const handleConfirmBindWorkflow = async () => {
    if (!bindDialogMode || !selectedWfKey) return;
    setBusy(true);
    try {
      if (bindDialogMode.type === "create") {
        const res = await xcnApi.createProject({
          workflow_key: selectedWfKey,
          name: customProjectName.trim() || undefined,
          create_initial_session: true,
        });
        showToast(`已创建项目「${res.project.name}」`);
        setBindDialogMode(null);
        await onRefreshAll();
        if (res.session) {
          onSessionCreated?.(res.session, res.project);
          onSelectSession(res.session, res.project);
        } else {
          onSelectProject(res.project);
        }
      } else {
        const res = await xcnApi.updateProject(bindDialogMode.project.id, {
          workflow_key: selectedWfKey,
          name: customProjectName.trim() || bindDialogMode.project.name,
        });
        showToast(`已重绑工作流到「${res.project.workflow_key}」`);
        setBindDialogMode(null);
        await onRefreshAll();
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "绑定工作流失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleCreateSessionInProject = async (proj: WorkflowProject, e?: React.MouseEvent) => {
    e?.stopPropagation();
    if (proj.disconnected) {
      showToast("该项目的工作流文件已失联，请先重绑工作流", true);
      return;
    }
    setBusy(true);
    try {
      const res = await xcnApi.createSession("", { project_id: proj.id });
      setCollapsedProjects((prev) => ({ ...prev, [proj.id]: false }));
      await onRefreshAll();
      onSessionCreated?.(res.session, proj);
      onSelectSession(res.session, proj);
      showToast(`已在「${proj.name}」中新建会话`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "新建会话失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmRenameProject = async () => {
    if (!renameProject || !renameProjectDraft.trim()) return;
    setBusy(true);
    try {
      await xcnApi.updateProject(renameProject.id, { name: renameProjectDraft.trim() });
      showToast("已更新项目名称");
      setRenameProject(null);
      await onRefreshAll();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "重命名失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleToggleProjectPin = async (proj: WorkflowProject) => {
    try {
      await xcnApi.updateProject(proj.id, { pinned: !proj.pinned });
      await onRefreshAll();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "更新置顶状态失败", true);
    }
  };

  const handleConfirmDeleteProject = async () => {
    if (!deleteProjectTarget) return;
    setBusy(true);
    try {
      await xcnApi.deleteProject(deleteProjectTarget.id);
      showToast(`已删除项目「${deleteProjectTarget.name}」`);
      setDeleteProjectTarget(null);
      await onRefreshAll();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "删除项目失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleClearTempProjects = async () => {
    setBusy(true);
    try {
      await xcnApi.clearTempProjects();
      showToast("已清空全部临时项目");
      setClearTempOpen(false);
      await onRefreshAll();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "清空临时项目失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleForkSession = async (sess: ChatSession, proj?: WorkflowProject | null) => {
    setBusy(true);
    try {
      const res = await xcnApi.forkSession(sess.id);
      await onRefreshAll();
      onSelectSession(res.session, proj);
      showToast(`已分叉会话「${res.session.title}」`);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "分叉会话失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleToggleSessionPin = async (sess: ChatSession) => {
    try {
      await xcnApi.updateSession(sess.id, { pinned: !sess.pinned });
      await onRefreshAll();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "操作失败", true);
    }
  };

  const handleToggleSessionArchive = async (sess: ChatSession) => {
    try {
      await xcnApi.updateSession(sess.id, { archived: !sess.archived });
      await onRefreshAll();
    } catch (err) {
      showToast(err instanceof Error ? err.message : "操作失败", true);
    }
  };

  const handleDeleteSession = async (sess: ChatSession) => {
    setBusy(true);
    try {
      const res = await xcnApi.deleteSession(sess.id);
      showToast(`已删除会话「${sess.title || sess.id}」`);
      await onRefreshAll();
      onSessionDeleted?.(sess.id, res.next_session_id || "");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "删除会话失败", true);
    } finally {
      setBusy(false);
    }
  };

  const handleConfirmMoveSession = async () => {
    if (!moveSessionTarget || !moveDestProjectId) return;
    setBusy(true);
    try {
      const res = await xcnApi.moveSessionToProject(moveSessionTarget.id, moveDestProjectId);
      const destProj = persistentProjects.find((p) => p.id === moveDestProjectId) || null;
      showToast(`已移入项目「${destProj?.name || moveDestProjectId}」`);
      setMoveSessionTarget(null);
      await onRefreshAll();
      onSelectSession(res.session, destProj);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "迁移会话失败", true);
    } finally {
      setBusy(false);
    }
  };

  const filteredWorkflows = React.useMemo(() => {
    const k = wfSearch.trim().toLowerCase();
    return comfyWorkflows.filter((w) => {
      if (!k) return true;
      return w.workflow_key.toLowerCase().includes(k) || w.name.toLowerCase().includes(k);
    });
  }, [comfyWorkflows, wfSearch]);

  const renderSessionRow = (
    sess: ChatSession,
    proj?: WorkflowProject | null,
    opts?: { isOrphan?: boolean }
  ) => {
    const isActive = sess.id === activeSessionId;
    const isLiveSelected = isActive && activeSnapshotRef === null;
    const bucket = snapshotsBySession[sess.id];
    const snapItems = bucket?.items || [];
    const previewSnap = bucket?.preview || null;
    const snapCnt = bucket?.loaded ? snapItems.length : sess.snapshot_count || 0;
    const hasPreview = bucket?.loaded ? Boolean(previewSnap) : Boolean(sess.has_preview_snapshot);
    const totalSnapBadge = snapCnt + (hasPreview ? 1 : 0);
    const runningCnt = bucket?.loaded
      ? snapItems.filter((s) => s.status === "running").length
      : sess.running_snapshot_count || 0;
    const isExpanded = Boolean(expandedSessions[sess.id]);
    const showAllSnaps = Boolean(showAllSnapsBySession[sess.id]);
    const previewBusy = previewReplayBusySessionId === sess.id;

    // Show all pinned + newest unpinned up to 5 by default
    const DEFAULT_VISIBLE_SNAPS = 5;
    const visibleSnaps = showAllSnaps
      ? snapItems
      : snapItems.filter((s, idx) => s.pinned || s.status === "running" || idx < DEFAULT_VISIBLE_SNAPS);
    const hiddenSnapCount = Math.max(0, snapItems.length - visibleSnaps.length);
    const unpinnedFinishedCount = snapItems.filter(
      (s) => !s.pinned && s.status !== "running"
    ).length;

    return (
      <div key={sess.id} className="min-w-0">
        <div
          role="button"
          tabIndex={0}
          onClick={() => {
            if (onSelectSnapshot) {
              onSelectSnapshot(sess, null, proj);
            } else {
              onSelectSession(sess, proj);
            }
          }}
          onKeyDown={(e) => {
            if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              if (onSelectSnapshot) {
                onSelectSnapshot(sess, null, proj);
              } else {
                onSelectSession(sess, proj);
              }
            }
          }}
          className={cn(
            "group flex min-w-0 cursor-pointer items-center justify-between gap-1 rounded-lg px-1.5 py-1.5 text-xs transition-colors",
            isLiveSelected
              ? "bg-primary/12 text-foreground ring-1 ring-primary/35"
              : isActive
              ? "bg-accent/55 text-foreground"
              : "text-muted-foreground hover:bg-accent/70 hover:text-foreground"
          )}
        >
          <div className="flex min-w-0 flex-1 items-center gap-1">
            <button
              type="button"
              aria-label={isExpanded ? "收起运行快照" : "展开运行快照"}
              title={isExpanded ? "收起此会话的运行快照" : "展开查看运行快照"}
              onClick={(e) => toggleSessionExpand(sess, e)}
              className="flex h-4 w-4 shrink-0 items-center justify-center rounded text-muted-foreground/80 hover:bg-background/70 hover:text-foreground"
            >
              {isExpanded ? (
                <ChevronDown className="h-3 w-3" />
              ) : (
                <ChevronRight className="h-3 w-3" />
              )}
            </button>
            {runningCnt > 0 ? (
              <span
                className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-primary"
                title="有运行中的快照"
              />
            ) : sess.pinned ? (
              <Pin className="h-3 w-3 shrink-0 text-primary" />
            ) : (
              <span className="h-1.5 w-1.5 shrink-0 rounded-full bg-muted-foreground/40" />
            )}
            <span className="truncate font-medium" title={sess.title || sess.id}>
              {sess.title || sess.id}
            </span>
          </div>

          <div className="flex shrink-0 items-center gap-0.5">
            {totalSnapBadge > 0 && (
              <button
                type="button"
                onClick={(e) => toggleSessionExpand(sess, e)}
                className={cn(
                  "rounded px-1 py-0.5 font-mono text-[10px] tabular-nums transition-colors",
                  hasPreview
                    ? "bg-warning/18 text-warning hover:bg-warning/25"
                    : "bg-muted text-muted-foreground hover:text-foreground"
                )}
                title={`${snapCnt} 条运行快照${hasPreview ? " + 1 条临时试抽" : ""}`}
              >
                {totalSnapBadge}
              </button>
            )}
            {onRunPreviewReplay && (
              <button
                type="button"
                disabled={previewBusy}
                aria-label="试抽重放"
                title="脱离队列直接试抽一次（生成唯一临时试抽，不改写静态会话）"
                onClick={(e) => {
                  e.stopPropagation();
                  setExpandedSessions((prev) => ({ ...prev, [sess.id]: true }));
                  void onRunPreviewReplay(sess);
                }}
                className="flex h-5 w-5 items-center justify-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-background hover:text-warning group-hover:opacity-100 focus:opacity-100"
              >
                {previewBusy ? (
                  <Loader2 className="h-3 w-3 motion-safe:animate-spin" />
                ) : (
                  <Dices className="h-3 w-3" />
                )}
              </button>
            )}
            <Popover>
              <PopoverTrigger asChild>
                <button
                  type="button"
                  aria-label={`会话 ${sess.title || sess.id} 操作`}
                  onClick={(e) => e.stopPropagation()}
                  className="flex h-5 w-5 items-center justify-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-background hover:text-foreground group-hover:opacity-100 focus:opacity-100"
                >
                  <MoreHorizontal className="h-3.5 w-3.5" />
                </button>
              </PopoverTrigger>
              <PopoverContent
                container={portalContainer}
                align="end"
                className="w-40 p-1"
                onClick={(e) => e.stopPropagation()}
              >
                {onRunPreviewReplay && (
                  <button
                    type="button"
                    disabled={previewBusy}
                    onClick={() => {
                      setExpandedSessions((prev) => ({ ...prev, [sess.id]: true }));
                      void onRunPreviewReplay(sess);
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                  >
                    <Dices className="h-3.5 w-3.5 text-warning" />
                    试抽重放
                  </button>
                )}
                {!opts?.isOrphan && (
                  <button
                    type="button"
                    onClick={() => void handleForkSession(sess, proj)}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                  >
                    <GitFork className="h-3.5 w-3.5 text-muted-foreground" />
                    分叉为新会话
                  </button>
                )}
                {!opts?.isOrphan && (
                  <button
                    type="button"
                    onClick={() => void handleToggleSessionPin(sess)}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                  >
                    <Pin className="h-3.5 w-3.5 text-muted-foreground" />
                    {sess.pinned ? "取消置顶" : "置顶会话"}
                  </button>
                )}
                {!opts?.isOrphan && (
                  <button
                    type="button"
                    onClick={() => void handleToggleSessionArchive(sess)}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                  >
                    <Archive className="h-3.5 w-3.5 text-muted-foreground" />
                    {sess.archived ? "取消归档" : "归档折叠"}
                  </button>
                )}
                {!sess.is_temporary && persistentProjects.length > 0 && (
                  <button
                    type="button"
                    onClick={() => {
                      setMoveSessionTarget(sess);
                      const firstAvail = persistentProjects.find((p) => p.id !== sess.project_id);
                      setMoveDestProjectId(firstAvail?.id || persistentProjects[0]?.id || "");
                    }}
                    className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                  >
                    <MoveRight className="h-3.5 w-3.5 text-muted-foreground" />
                    移入项目
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => void handleDeleteSession(sess)}
                  className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-destructive hover:bg-destructive/10"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  删除会话
                </button>
              </PopoverContent>
            </Popover>
          </div>
        </div>

        {/* 3rd-Tier Nested Run Snapshots under this Session */}
        {isExpanded && (
          <div className="mb-1 ml-3 mt-0.5 space-y-0.5 border-l border-border/70 pl-2">
            {/* Compact snapshot micro-toolbar */}
            <div className="flex items-center justify-between gap-1 px-1 py-0.5 text-[10.5px] text-muted-foreground">
              <div className="flex items-center gap-1">
                {onRunPreviewReplay && (
                  <button
                    type="button"
                    disabled={previewBusy}
                    onClick={(e) => {
                      e.stopPropagation();
                      void onRunPreviewReplay(sess);
                    }}
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] text-muted-foreground transition-colors hover:bg-accent hover:text-foreground disabled:opacity-50"
                    title="试抽一次（覆盖唯一临时试抽槽位，不改写静态会话）"
                  >
                    {previewBusy ? (
                      <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />
                    ) : (
                      <Dices className="h-2.5 w-2.5 text-warning" />
                    )}
                    试抽
                  </button>
                )}
                {onPruneUnpinnedSnapshots && unpinnedFinishedCount > 0 && (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      void onPruneUnpinnedSnapshots(sess.id);
                    }}
                    className="inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10.5px] text-muted-foreground transition-colors hover:bg-destructive/12 hover:text-destructive"
                    title={`清理本会话 ${unpinnedFinishedCount} 条未固定快照`}
                  >
                    清理({unpinnedFinishedCount})
                  </button>
                )}
              </div>
              {bucket?.loading && <Loader2 className="h-2.5 w-2.5 motion-safe:animate-spin" />}
            </div>

            {/* Ephemeral single-slot Preview Snapshot */}
            {previewSnap && (() => {
              const isSelectedPreview = isActive && activeSnapshotRef === "preview";
              const previewPrompt = extractSnapSummary(previewSnap);
              return (
                <div
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelectSnapshot?.(sess, "preview", proj)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectSnapshot?.(sess, "preview", proj);
                    }
                  }}
                  title={previewPrompt ? `临时试抽 · seed ${previewSnap.seed}\n${previewPrompt.slice(0, 140)}` : `临时试抽 · seed ${previewSnap.seed}`}
                  className={cn(
                    "group/snap flex min-w-0 cursor-pointer items-center justify-between gap-1 rounded-md border border-dashed px-1.5 py-1 text-[11px] transition-colors",
                    isSelectedPreview
                      ? "border-warning/70 bg-warning/15 text-foreground"
                      : "border-warning/35 bg-warning/5 text-muted-foreground hover:bg-warning/12 hover:text-foreground"
                  )}
                >
                  <div className="flex min-w-0 flex-1 items-center gap-1.5">
                    {isSelectedPreview ? (
                      activeSnapshotUnlockSeed ? (
                        <Unlock className="h-3 w-3 shrink-0 text-warning" />
                      ) : (
                        <Lock className="h-3 w-3 shrink-0 text-warning" />
                      )
                    ) : (
                      <Dices className="h-3 w-3 shrink-0 text-warning" />
                    )}
                    <span className="truncate font-medium text-warning">临时试抽</span>
                    <span className="shrink-0 font-mono text-[10px] opacity-80 tabular-nums">
                      #{previewSnap.seed}
                    </span>
                  </div>
                  {onClearPreviewSnapshot && (
                    <button
                      type="button"
                      aria-label="清除临时试抽"
                      title="清除临时试抽"
                      onClick={(e) => {
                        e.stopPropagation();
                        void onClearPreviewSnapshot(sess.id);
                      }}
                      className="flex h-4 w-4 shrink-0 items-center justify-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-background hover:text-destructive group-hover/snap:opacity-100"
                    >
                      <X className="h-2.5 w-2.5" />
                    </button>
                  )}
                </div>
              );
            })()}

            {/* Formal ComfyUI Run Snapshots */}
            {visibleSnaps.map((snap) => {
              const isSelectedSnap = isActive && activeSnapshotRef === snap.id;
              const status = String(snap.status || "completed").toLowerCase();
              const firstImg = (snap.echo_media || []).find(
                (m) => m.media_type !== "video" && !/\.(mp4|webm|mov|mkv)$/i.test(m.filename || "")
              );
              const summaryText = extractSnapSummary(snap);
              const tipParts = [
                `快照 #${snap.id} · seed ${snap.seed}`,
                snap.source_snapshot_id
                  ? `复现自 ${snap.source_snapshot_id === "preview" ? "临时试抽" : `#${snap.source_snapshot_id}`}${snap.seed_unlocked ? "（换种）" : ""}`
                  : "",
                summaryText ? summaryText.slice(0, 140) : "",
              ].filter(Boolean);

              return (
                <div
                  key={snap.id}
                  role="button"
                  tabIndex={0}
                  onClick={() => onSelectSnapshot?.(sess, snap.id, proj)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      onSelectSnapshot?.(sess, snap.id, proj);
                    }
                  }}
                  title={tipParts.join("\n")}
                  className={cn(
                    "group/snap flex min-w-0 cursor-pointer items-center justify-between gap-1 rounded-md px-1.5 py-1 text-[11px] transition-colors",
                    isSelectedSnap
                      ? "bg-primary/15 text-foreground ring-1 ring-primary/45"
                      : "text-muted-foreground hover:bg-accent/70 hover:text-foreground"
                  )}
                >
                  <div className="flex min-w-0 flex-1 items-center gap-1.5">
                    {isSelectedSnap ? (
                      activeSnapshotUnlockSeed ? (
                        <Unlock className="h-3 w-3 shrink-0 text-warning" />
                      ) : (
                        <Lock className="h-3 w-3 shrink-0 text-primary" />
                      )
                    ) : status === "running" ? (
                      <Loader2 className="h-3 w-3 shrink-0 text-primary motion-safe:animate-spin" />
                    ) : (
                      <span
                        className={cn(
                          "h-1.5 w-1.5 shrink-0 rounded-full",
                          status === "error"
                            ? "bg-destructive"
                            : status === "interrupted"
                            ? "bg-warning"
                            : "bg-success"
                        )}
                      />
                    )}
                    <span className="shrink-0 font-mono text-[10.5px] font-medium tabular-nums">
                      #{snap.id}
                    </span>
                    <span className="truncate font-mono text-[10px] opacity-80 tabular-nums">
                      {snap.source_snapshot_id
                        ? `↳${snap.source_snapshot_id === "preview" ? "试" : snap.source_snapshot_id} · `
                        : ""}
                      {formatSnapShortTime(snap.finished_at || snap.created_at) || `s:${snap.seed}`}
                    </span>
                    {snap.pinned && (
                      <Pin className="h-2.5 w-2.5 shrink-0 text-primary" />
                    )}
                  </div>

                  <div className="flex shrink-0 items-center gap-0.5">
                    {firstImg && (
                      <img
                        src={firstImg.url}
                        alt=""
                        className="h-4 w-4 shrink-0 rounded-[3px] border border-border/70 object-cover"
                      />
                    )}
                    {onToggleSnapshotPin && (
                      <button
                        type="button"
                        aria-label={snap.pinned ? "取消固定" : "固定快照"}
                        title={snap.pinned ? "取消固定" : "固定留存"}
                        onClick={(e) => {
                          e.stopPropagation();
                          void onToggleSnapshotPin(snap);
                        }}
                        className="hidden h-4 w-4 items-center justify-center rounded text-muted-foreground hover:bg-background hover:text-foreground group-hover/snap:flex"
                      >
                        {snap.pinned ? (
                          <PinOff className="h-2.5 w-2.5" />
                        ) : (
                          <Pin className="h-2.5 w-2.5" />
                        )}
                      </button>
                    )}
                    {onDeleteSnapshot && (
                      <button
                        type="button"
                        aria-label="删除快照"
                        title="删除快照"
                        onClick={(e) => {
                          e.stopPropagation();
                          void onDeleteSnapshot(snap);
                        }}
                        className="hidden h-4 w-4 items-center justify-center rounded text-muted-foreground hover:bg-background hover:text-destructive group-hover/snap:flex"
                      >
                        <Trash2 className="h-2.5 w-2.5" />
                      </button>
                    )}
                  </div>
                </div>
              );
            })}

            {hiddenSnapCount > 0 && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setShowAllSnapsBySession((prev) => ({ ...prev, [sess.id]: true }));
                }}
                className="w-full rounded px-1.5 py-0.5 text-left text-[10.5px] text-muted-foreground hover:bg-accent/60 hover:text-foreground"
              >
                展开其余 {hiddenSnapCount} 条快照
              </button>
            )}
            {showAllSnaps && snapItems.length > DEFAULT_VISIBLE_SNAPS && (
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  setShowAllSnapsBySession((prev) => ({ ...prev, [sess.id]: false }));
                }}
                className="w-full rounded px-1.5 py-0.5 text-left text-[10.5px] text-muted-foreground hover:bg-accent/60 hover:text-foreground"
              >
                收起历史快照
              </button>
            )}

            {!bucket?.loading && !previewSnap && snapItems.length === 0 && (
              <div className="px-1.5 py-1 text-[10.5px] text-muted-foreground/75">
                暂无快照，运行或点「试抽」生成
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  const renderProjectGroup = (proj: WorkflowProject) => {
    const rawList = sessionsByProject.map.get(proj.id) || [];
    const { visible, items } = filterProjectSessions(proj, rawList);
    if (!visible) return null;

    const isCollapsed = Boolean(collapsedProjects[proj.id]) && !q;
    const activeItems = items.filter((s) => !s.archived);
    const archivedItems = items.filter((s) => s.archived);
    const showArch = Boolean(showArchivedByProject[proj.id]) || Boolean(q);
    const isOnline =
      !proj.is_temporary &&
      !proj.disconnected &&
      (onlineWorkflowNames.has(normalizeMatchName(proj.workflow_key)) ||
        onlineWorkflowNames.has(normalizeMatchName(proj.name)));
    const isActiveProj = proj.id === activeProjectId;

    return (
      <div
        key={proj.id}
        className={cn(
          "rounded-xl border transition-colors",
          isActiveProj
            ? "border-primary/30 bg-card/90"
            : "border-transparent bg-transparent hover:border-border/70"
        )}
      >
        <div
          className="group flex items-center justify-between gap-1 px-2 py-1.5"
          onClick={() => onSelectProject(proj)}
        >
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              setCollapsedProjects((prev) => ({ ...prev, [proj.id]: !isCollapsed }));
            }}
            className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
          >
            {isCollapsed ? (
              <ChevronRight className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
            ) : (
              <ChevronDown className="h-3.5 w-3.5 shrink-0 text-muted-foreground" />
            )}
            {proj.disconnected ? (
              <AlertTriangle
                className="h-3.5 w-3.5 shrink-0 text-destructive"
                aria-label="工作流文件已失联"
              />
            ) : proj.is_temporary ? (
              <Clock className="h-3.5 w-3.5 shrink-0 text-warning" />
            ) : (
              <span
                className={cn(
                  "h-2 w-2 shrink-0 rounded-full",
                  isOnline ? "bg-success" : "bg-muted-foreground/35"
                )}
                title={isOnline ? "ComfyUI 画布在线" : `工作流：${proj.workflow_key}`}
              />
            )}
            <span
              className="truncate text-xs font-semibold text-foreground"
              title={proj.is_temporary ? `${proj.name}（临时，重启丢失）` : `${proj.name} (${proj.workflow_key})`}
            >
              {proj.name}
            </span>
          </button>

          <div className="flex shrink-0 items-center gap-0.5">
            {proj.disconnected && (
              <Badge variant="destructive" className="px-1 py-0 text-[10px]">
                失联
              </Badge>
            )}
            {!proj.disconnected && (
              <button
                type="button"
                title={`在「${proj.name}」中新建会话`}
                onClick={(e) => void handleCreateSessionInProject(proj, e)}
                className="flex h-5 w-5 items-center justify-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-accent hover:text-foreground group-hover:opacity-100 focus:opacity-100"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            )}
            <Popover>
              <PopoverTrigger asChild>
                <button
                  type="button"
                  aria-label={`项目 ${proj.name} 菜单`}
                  onClick={(e) => e.stopPropagation()}
                  className="flex h-5 w-5 items-center justify-center rounded text-muted-foreground opacity-0 transition-opacity hover:bg-accent hover:text-foreground group-hover:opacity-100 focus:opacity-100"
                >
                  <MoreHorizontal className="h-3.5 w-3.5" />
                </button>
              </PopoverTrigger>
              <PopoverContent
                container={portalContainer}
                align="end"
                className="w-44 p-1"
                onClick={(e) => e.stopPropagation()}
              >
                {!proj.is_temporary && (
                  <>
                    <button
                      type="button"
                      onClick={() => {
                        setRenameProject(proj);
                        setRenameProjectDraft(proj.name);
                      }}
                      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                    >
                      <Pencil className="h-3.5 w-3.5 text-muted-foreground" />
                      重命名项目
                    </button>
                    <button
                      type="button"
                      onClick={() => void handleToggleProjectPin(proj)}
                      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                    >
                      <Pin className="h-3.5 w-3.5 text-muted-foreground" />
                      {proj.pinned ? "取消置顶" : "置顶项目"}
                    </button>
                    <button
                      type="button"
                      onClick={() => void openBindWorkflowDialog({ type: "rebind", project: proj })}
                      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-foreground hover:bg-accent"
                    >
                      <Link2 className="h-3.5 w-3.5 text-muted-foreground" />
                      重绑工作流
                    </button>
                  </>
                )}
                {proj.is_temporary && (
                  <div className="px-2 py-1.5 text-[11px] leading-relaxed text-muted-foreground">
                    临时项目仅存内存，重启 ComfyUI 后丢失。在 ComfyUI 中保存该工作流后将自动持久化。
                  </div>
                )}
                <button
                  type="button"
                  onClick={() => setDeleteProjectTarget(proj)}
                  className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-xs text-destructive hover:bg-destructive/10"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  {proj.is_temporary ? "删除临时项目" : "删除项目"}
                </button>
              </PopoverContent>
            </Popover>
          </div>
        </div>

        {!isCollapsed && (
          <div className="space-y-0.5 px-1.5 pb-1.5 pl-4">
            {activeItems.length === 0 && archivedItems.length === 0 ? (
              <div className="flex items-center justify-between px-2 py-1 text-[11px] text-muted-foreground">
                <span>暂无会话</span>
                {!proj.disconnected && (
                  <button
                    type="button"
                    onClick={(e) => void handleCreateSessionInProject(proj, e)}
                    className="text-primary hover:underline"
                  >
                    新建
                  </button>
                )}
              </div>
            ) : (
              <>
                {activeItems.map((s) => renderSessionRow(s, proj))}
                {archivedItems.length > 0 && (
                  <div className="pt-1">
                    <button
                      type="button"
                      onClick={() =>
                        setShowArchivedByProject((prev) => ({ ...prev, [proj.id]: !showArch }))
                      }
                      className="flex w-full items-center gap-1 px-2 py-1 text-[11px] text-muted-foreground hover:text-foreground"
                    >
                      {showArch ? (
                        <ChevronDown className="h-3 w-3" />
                      ) : (
                        <ChevronRight className="h-3 w-3" />
                      )}
                      已归档 ({archivedItems.length})
                    </button>
                    {showArch && (
                      <div className="space-y-0.5 opacity-75">
                        {archivedItems.map((s) => renderSessionRow(s, proj))}
                      </div>
                    )}
                  </div>
                )}
              </>
            )}
          </div>
        )}
      </div>
    );
  };

  const filteredOrphans = React.useMemo(() => {
    if (!q) return sessionsByProject.orphans;
    return sessionsByProject.orphans.filter(
      (s) =>
        (s.title || "").toLowerCase().includes(q) ||
        s.id.toLowerCase().includes(q)
    );
  }, [sessionsByProject.orphans, q]);

  return (
    <aside className="flex h-full min-h-0 flex-col bg-card/50">
      {/* Top bar: Search + Bind Persisted Workflow */}
      <div className="flex shrink-0 flex-col gap-2 border-b border-border p-2.5">
        <div className="flex min-w-0 items-center justify-between gap-1.5">
          <div className="flex min-w-0 items-center gap-1.5 text-xs font-semibold text-foreground">
            <FolderKanban className="h-3.5 w-3.5 shrink-0 text-primary" />
            <span className="truncate whitespace-nowrap">工作流项目</span>
          </div>
          <div className="flex shrink-0 items-center gap-1">
            <Button
              size="icon"
              variant="ghost"
              title="刷新项目与会话"
              disabled={loading}
              onClick={() => void onRefreshAll()}
              className="h-6.5 w-6.5 shrink-0"
            >
              <RefreshCw className={cn("h-3.5 w-3.5", loading && "animate-spin")} />
            </Button>
            <Button
              size="xs"
              variant="outline"
              title="从 ComfyUI 已保存工作流创建 XCN 项目"
              onClick={() => void openBindWorkflowDialog({ type: "create" })}
              className="shrink-0 whitespace-nowrap"
            >
              <FolderPlus className="h-3.5 w-3.5" />
              绑定工作流
            </Button>
          </div>
        </div>
        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
          <Input
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="搜索项目或会话"
            className="h-7 pl-7 text-xs"
          />
        </div>
      </div>

      {/* Scrollable tree */}
      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto p-2">
        {/* Persistent Projects */}
        <div className="space-y-1">
          {persistentProjects.length === 0 ? (
            <div className="rounded-xl border border-dashed border-border px-3 py-4 text-center text-xs text-muted-foreground">
              <p className="m-0">暂无已绑定工作流的项目</p>
              <p className="mt-1 mb-2.5 text-[11px] opacity-80">
                在 ComfyUI 中保存工作流，或点击上方「绑定工作流」登记项目。
              </p>
              <Button
                size="xs"
                variant="secondary"
                onClick={() => void openBindWorkflowDialog({ type: "create" })}
              >
                <FolderPlus className="h-3.5 w-3.5" />
                绑定已保存工作流
              </Button>
            </div>
          ) : (
            persistentProjects.map((p) => renderProjectGroup(p))
          )}
        </div>

        {/* Ephemeral Temporary Projects (Memory-only, lost on restart) */}
        {tempProjects.length > 0 && (
          <div className="space-y-1 border-t border-border pt-2.5">
            <div className="flex items-center justify-between px-1.5">
              <span
                className="flex items-center gap-1 text-[11px] font-medium text-warning"
                title="未保存工作流与拖入图片归为临时项目，重启 ComfyUI 后自动清除"
              >
                <Clock className="h-3 w-3" />
                临时项目 ({tempProjects.length})
              </span>
              <Popover open={clearTempOpen} onOpenChange={setClearTempOpen}>
                <PopoverTrigger asChild>
                  <button
                    type="button"
                    className="text-[11px] text-muted-foreground hover:text-destructive"
                  >
                    清空临时
                  </button>
                </PopoverTrigger>
                <PopoverContent container={portalContainer} align="end" className="w-56 space-y-2 p-2.5">
                  <div className="text-xs font-medium text-foreground">清空全部临时项目</div>
                  <p className="m-0 text-[11px] text-muted-foreground">
                    将清除内存中所有临时项目、临时会话与临时快照，不影响正式项目。
                  </p>
                  <div className="flex justify-end gap-1.5">
                    <Button size="xs" variant="ghost" onClick={() => setClearTempOpen(false)}>
                      取消
                    </Button>
                    <Button
                      size="xs"
                      variant="destructive"
                      disabled={busy}
                      onClick={() => void handleClearTempProjects()}
                    >
                      确认清空
                    </Button>
                  </div>
                </PopoverContent>
              </Popover>
            </div>
            {tempProjects.map((p) => renderProjectGroup(p))}
          </div>
        )}

        {/* Legacy Orphan Sessions (Read-only staging area until moved or deleted) */}
        {filteredOrphans.length > 0 && (
          <div className="space-y-1 border-t border-border pt-2.5">
            <div className="px-1.5">
              <div className="text-[11px] font-medium text-muted-foreground">
                待归属历史会话 ({filteredOrphans.length})
              </div>
              <p className="mt-0.5 mb-1 text-[10px] text-muted-foreground/80">
                移入已绑定工作流的项目，或删除不再需要的旧会话。
              </p>
            </div>
            <div className="space-y-0.5">
              {filteredOrphans.map((s) => renderSessionRow(s, null, { isOrphan: true }))}
            </div>
          </div>
        )}
      </div>

      {/* Bind / Rebind Persisted ComfyUI Workflow Dialog */}
      <Dialog open={bindDialogMode !== null} onOpenChange={(open) => !open && setBindDialogMode(null)}>
        <DialogContent container={portalContainer} className="max-w-lg">
          <DialogHeader>
            <DialogTitle>
              {bindDialogMode?.type === "rebind"
                ? `重绑工作流 · ${bindDialogMode.project.name}`
                : "绑定 ComfyUI 已保存工作流"}
            </DialogTitle>
            <DialogDescription>
              持久项目必须强归属 ComfyUI 磁盘上已保存的工作流（isPersisted）。
              {workflowsDir ? ` 当前扫描目录：${workflowsDir}` : ""}
            </DialogDescription>
          </DialogHeader>

          <div className="space-y-2.5">
            <Input
              value={wfSearch}
              onChange={(e) => setWfSearch(e.target.value)}
              placeholder="筛选工作流文件名…"
              className="h-8 text-xs"
            />
            <div className="max-h-60 space-y-1 overflow-y-auto rounded-lg border border-border bg-muted/30 p-1.5">
              {workflowsLoading ? (
                <div className="py-6 text-center text-xs text-muted-foreground">正在扫描工作流目录…</div>
              ) : filteredWorkflows.length === 0 ? (
                <div className="py-6 text-center text-xs text-muted-foreground">
                  未发现已保存的 ComfyUI 工作流（.json）。请先在 ComfyUI 中保存一个工作流。
                </div>
              ) : (
                filteredWorkflows.map((wf) => {
                  const alreadyBound =
                    Boolean(wf.bound_project_id) &&
                    !(bindDialogMode?.type === "rebind" && wf.bound_project_id === bindDialogMode.project.id);
                  const selected = selectedWfKey === wf.workflow_key;
                  return (
                    <button
                      key={wf.workflow_key}
                      type="button"
                      disabled={alreadyBound}
                      onClick={() => {
                        setSelectedWfKey(wf.workflow_key);
                        if (!customProjectName.trim() || bindDialogMode?.type === "create") {
                          setCustomProjectName(wf.name);
                        }
                      }}
                      className={cn(
                        "flex w-full items-center justify-between gap-2 rounded-md px-2.5 py-2 text-left text-xs transition-colors",
                        alreadyBound
                          ? "cursor-not-allowed opacity-45"
                          : selected
                          ? "bg-primary/15 text-foreground ring-1 ring-primary"
                          : "hover:bg-accent"
                      )}
                    >
                      <div className="min-w-0 flex-1">
                        <div className="truncate font-medium text-foreground">{wf.name}</div>
                        <div className="truncate font-mono text-[10px] text-muted-foreground">
                          {wf.workflow_key}
                        </div>
                      </div>
                      {alreadyBound ? (
                        <Badge variant="outline" className="shrink-0 text-[10px]">
                          已绑定：{wf.bound_project_name}
                        </Badge>
                      ) : selected ? (
                        <Badge variant="default" className="shrink-0 text-[10px]">
                          已选
                        </Badge>
                      ) : null}
                    </button>
                  );
                })
              )}
            </div>

            {selectedWfKey && (
              <div className="space-y-1">
                <label className="text-[11px] text-muted-foreground">项目显示名称</label>
                <Input
                  value={customProjectName}
                  onChange={(e) => setCustomProjectName(e.target.value)}
                  placeholder="默认使用工作流文件名"
                  className="h-8 text-xs"
                />
              </div>
            )}
          </div>

          <DialogFooter>
            <Button size="sm" variant="ghost" onClick={() => setBindDialogMode(null)}>
              取消
            </Button>
            <Button
              size="sm"
              disabled={!selectedWfKey || busy}
              onClick={() => void handleConfirmBindWorkflow()}
            >
              {bindDialogMode?.type === "rebind" ? "确认重绑" : "创建项目"}
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Rename Project Dialog */}
      <Dialog open={renameProject !== null} onOpenChange={(open) => !open && setRenameProject(null)}>
        <DialogContent container={portalContainer} className="max-w-sm">
          <DialogHeader>
            <DialogTitle>重命名项目</DialogTitle>
            <DialogDescription>
              仅修改 XCN 显示名称，不会更改 ComfyUI 磁盘工作流文件名。
            </DialogDescription>
          </DialogHeader>
          <Input
            value={renameProjectDraft}
            onChange={(e) => setRenameProjectDraft(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") void handleConfirmRenameProject();
            }}
            placeholder="输入项目名称"
          />
          <DialogFooter>
            <Button size="sm" variant="ghost" onClick={() => setRenameProject(null)}>
              取消
            </Button>
            <Button
              size="sm"
              disabled={!renameProjectDraft.trim() || busy}
              onClick={() => void handleConfirmRenameProject()}
            >
              保存名称
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Delete Project Confirmation Dialog */}
      <Dialog
        open={deleteProjectTarget !== null}
        onOpenChange={(open) => !open && setDeleteProjectTarget(null)}
      >
        <DialogContent container={portalContainer} className="max-w-sm">
          <DialogHeader>
            <DialogTitle>
              删除{deleteProjectTarget?.is_temporary ? "临时项目" : "项目"}「{deleteProjectTarget?.name}」
            </DialogTitle>
            <DialogDescription>
              将一并删除该项目下全部会话与运行快照。
              {!deleteProjectTarget?.is_temporary
                ? "不会删除 ComfyUI 磁盘上的工作流 .json 文件。"
                : ""}
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <Button size="sm" variant="ghost" onClick={() => setDeleteProjectTarget(null)}>
              取消
            </Button>
            <Button
              size="sm"
              variant="destructive"
              disabled={busy}
              onClick={() => void handleConfirmDeleteProject()}
            >
              确认删除
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      {/* Move Session to Persistent Project Dialog */}
      <Dialog
        open={moveSessionTarget !== null}
        onOpenChange={(open) => !open && setMoveSessionTarget(null)}
      >
        <DialogContent container={portalContainer} className="max-w-sm">
          <DialogHeader>
            <DialogTitle>移入工作流项目</DialogTitle>
            <DialogDescription>
              将会话「{moveSessionTarget?.title || moveSessionTarget?.id}」及其运行快照归属到目标项目。
            </DialogDescription>
          </DialogHeader>
          <div className="max-h-52 space-y-1 overflow-y-auto rounded-lg border border-border p-1.5">
            {persistentProjects.map((p) => (
              <button
                key={p.id}
                type="button"
                onClick={() => setMoveDestProjectId(p.id)}
                className={cn(
                  "flex w-full items-center justify-between rounded-md px-2.5 py-2 text-left text-xs",
                  moveDestProjectId === p.id
                    ? "bg-primary/15 text-foreground ring-1 ring-primary"
                    : "hover:bg-accent"
                )}
              >
                <div className="min-w-0 flex-1">
                  <div className="truncate font-medium">{p.name}</div>
                  <div className="truncate font-mono text-[10px] text-muted-foreground">
                    {p.workflow_key}
                  </div>
                </div>
              </button>
            ))}
          </div>
          <DialogFooter>
            <Button size="sm" variant="ghost" onClick={() => setMoveSessionTarget(null)}>
              取消
            </Button>
            <Button
              size="sm"
              disabled={!moveDestProjectId || busy}
              onClick={() => void handleConfirmMoveSession()}
            >
              确认移入
            </Button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </aside>
  );
}
