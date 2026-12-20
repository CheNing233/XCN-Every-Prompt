import {
  xcnApi,
  type ChatMessage,
  type ChatStreamEvent,
  type LifecycleStatus,
} from "@/lib/api";

export function createStreamToken(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID().replace(/-/g, "");
  }
  return `st_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
}

export interface StreamStopController {
  token: string;
  signal: AbortSignal;
  markReady: () => void;
  stop: () => void;
  cleanup: () => void;
}

export function createStreamStopController(): StreamStopController {
  const token = createStreamToken();
  const abortController = new AbortController();
  let fallbackTimer: number | null = null;
  let stopped = false;
  let ready = false;
  let cancelAcked = false;

  const sendCancel = () => {
    void xcnApi
      .cancelStream(token)
      .then((res) => {
        if (res?.cancelled) {
          cancelAcked = true;
        }
      })
      .catch(() => {
        abortController.abort();
      });
  };

  const markReady = () => {
    ready = true;
    if (stopped && !cancelAcked) {
      sendCancel();
    }
  };

  const stop = () => {
    if (stopped) return;
    stopped = true;
    if (ready) {
      sendCancel();
    } else {
      // Attempt immediate cancel too; if stream hasn't registered yet, markReady() retries on `ready`.
      sendCancel();
    }
    if (typeof window !== "undefined") {
      fallbackTimer = window.setTimeout(() => {
        abortController.abort();
      }, 4500);
    }
  };

  const cleanup = () => {
    if (fallbackTimer !== null && typeof window !== "undefined") {
      window.clearTimeout(fallbackTimer);
      fallbackTimer = null;
    }
  };

  return {
    token,
    signal: abortController.signal,
    markReady,
    stop,
    cleanup,
  };
}

export function applyStreamEventToMessages(
  prev: ChatMessage[],
  ev: ChatStreamEvent,
  tempIdByStream: Map<string, number>,
  nextTempIdRef: { current: number },
  sessionId: string
): ChatMessage[] {
  if (ev.type === "user_message" && ev.message) {
    if (prev.some((m) => m.id === ev.message.id)) return prev;
    return [...prev, ev.message];
  }

  if (ev.type === "agent_start") {
    if (typeof ev.message_id === "number" && ev.message_id > 0) {
      tempIdByStream.set(ev.stream_id, ev.message_id);
      return prev.map((m) =>
        m.id === ev.message_id
          ? {
              ...m,
              text: "",
              meta: {
                ...m.meta,
                streaming: true,
                stream_stage: "preparing",
                stream_id: ev.stream_id,
                reasoning: "",
                status: "ok",
                error_code: undefined,
                error_message: undefined,
                stopped: undefined,
              },
            }
          : m
      );
    }
    const existingId = tempIdByStream.get(ev.stream_id);
    if (existingId !== undefined && prev.some((m) => m.id === existingId)) {
      return prev;
    }
    const tempId = --nextTempIdRef.current;
    tempIdByStream.set(ev.stream_id, tempId);
    const maxSeq = prev.reduce((acc, m) => Math.max(acc, Number(m.seq || 0)), 0);
    const nowSec = Math.floor(Date.now() / 1000);
    const placeholder: ChatMessage = {
      id: tempId,
      session_id: sessionId,
      seq: maxSeq + 1,
      kind: "agent",
      actor: ev.actor || { id: ev.engine, name: ev.engine, origin: "local", protocol: "LOCAL" },
      locked: true,
      reply_to: ev.reply_to ?? null,
      input_binding: null,
      raw_text: "",
      rendered_text: "",
      text: "",
      attachments: [],
      muted_from_ctx: false,
      starred: false,
      pinned_order: null,
      meta: {
        engine: ev.engine,
        streaming: true,
        stream_stage: "preparing",
        stream_id: ev.stream_id,
        reasoning: "",
      },
      created_at: nowSec,
      updated_at: nowSec,
    };
    return [...prev, placeholder];
  }

  if (ev.type === "agent_stage") {
    const targetId = tempIdByStream.get(ev.stream_id) ?? ev.message_id;
    if (targetId === undefined) return prev;
    return prev.map((m) =>
      m.id === targetId
        ? {
            ...m,
            meta: {
              ...m.meta,
              streaming: true,
              stream_stage: ev.stage,
              stream_stage_message: typeof ev.message === "string" && ev.message.trim() ? ev.message.trim() : undefined,
              ...(ev.cached_in_vram !== undefined ? { cached_in_vram: ev.cached_in_vram } : {}),
            },
          }
        : m
    );
  }

  if (ev.type === "agent_delta") {
    const targetId = tempIdByStream.get(ev.stream_id) ?? ev.message_id;
    if (targetId === undefined) return prev;
    if (!ev.content && !ev.reasoning) return prev;
    return prev.map((m) => {
      if (m.id !== targetId) return m;
      const prevReasoning = typeof m.meta?.reasoning === "string" ? m.meta.reasoning : "";
      const nextStage = ev.content
        ? "generating"
        : ev.reasoning
        ? "thinking"
        : m.meta?.stream_stage;
      return {
        ...m,
        text: ev.content ? `${m.text || ""}${ev.content}` : m.text,
        meta: {
          ...m.meta,
          streaming: true,
          stream_stage: nextStage,
          ...(ev.reasoning ? { reasoning: `${prevReasoning}${ev.reasoning}` } : {}),
        },
      };
    });
  }

  if ((ev.type === "agent_done" || ev.type === "agent_error") && ev.message) {
    const targetId = tempIdByStream.get(ev.stream_id) ?? ev.message_id;
    if (targetId !== undefined && prev.some((m) => m.id === targetId)) {
      return prev.map((m) => (m.id === targetId ? ev.message : m));
    }
    if (prev.some((m) => m.id === ev.message.id)) {
      return prev.map((m) => (m.id === ev.message.id ? ev.message : m));
    }
    return [...prev, ev.message];
  }

  if (ev.type === "agent_cancelled") {
    const targetId = tempIdByStream.get(ev.stream_id) ?? ev.message_id;
    if (targetId === undefined) return prev;
    if (!ev.has_partial && targetId < 0) {
      return prev.filter((m) => m.id !== targetId);
    }
    return prev.map((m) =>
      m.id === targetId
        ? { ...m, meta: { ...m.meta, streaming: false, stopped: true } }
        : m
    );
  }

  return prev;
}

export function formatStreamCompletionStatus(
  roleSummary: string,
  res: {
    used_vision?: boolean;
    lifecycle?: LifecycleStatus;
    notice?: string;
    cancelled?: boolean;
    errors?: Array<Record<string, unknown>>;
    agent_messages?: ChatMessage[];
  }
): { text: string; tone: "ok" | "error" } {
  const errCount = Array.isArray(res.errors) ? res.errors.length : 0;
  if (errCount > 0) {
    return { text: `部分角色失败（${errCount} 个），其余结果已保留`, tone: "error" };
  }
  const anyStopped = Array.isArray(res.agent_messages) && res.agent_messages.some((m) => m.meta?.stopped);
  const notice = typeof res.notice === "string" ? res.notice : "";
  if (anyStopped) {
    return { text: `已停止生成（${roleSummary}）· 已保留已输出内容`, tone: "ok" };
  }
  if (res.cancelled) {
    return { text: `已停止生成（${roleSummary}）`, tone: "ok" };
  }
  if (notice) {
    return { text: `已完成（${roleSummary}）· ${notice}`, tone: "ok" };
  }
  const vBadge = res.used_vision ? " · 已识图" : "";
  const tier = res.lifecycle?.tier;
  const memNote =
    tier === "vram_hot"
      ? " · 显存已加载"
      : tier === "ram_warm"
      ? " · 运存已预热"
      : " · 已释放显存";
  return { text: `已完成（${roleSummary}）${vBadge}${memNote}`, tone: "ok" };
}
