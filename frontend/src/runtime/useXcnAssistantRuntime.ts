import { useCallback, useEffect, useMemo, useRef } from "react";
import {
  AssistantRuntimeProvider,
  useExternalStoreRuntime,
  type AppendMessage,
  type AssistantRuntime,
  type ExternalStoreAdapter,
  type ThreadMessageLike,
} from "@assistant-ui/react";
import type { ChatMessage, ChatTurn } from "@/lib/api";

export interface UseXcnAssistantRuntimeOptions {
  messages: ChatMessage[];
  isRunning: boolean;
  prompt: string;
  onPromptChange: (nextPrompt: string) => void;
  onSend: (text: string) => Promise<void> | void;
  onDeleteMessage?: (messageId: number) => Promise<void> | void;
  onEditMessage?: (messageId: number, nextText: string) => Promise<void> | void;
}

export interface XcnMessageMetadata {
  message: ChatMessage;
}

export interface XcnTurnMessageMetadata {
  turn: ChatTurn;
}

/**
 * Convert an atomic SQLite `ChatMessage` (`QAAAAAA` timeline record)
 * into an `assistant-ui` `ThreadMessageLike` (`kind === "user"` -> `role: "user"`,
 * `kind === "agent"` -> `role: "assistant"`).
 */
export function convertChatMessageToThreadMessage(msg: ChatMessage): ThreadMessageLike {
  const isUser = msg.kind === "user";
  const body = isUser
    ? String(msg.rendered_text || msg.text || msg.raw_text || "")
    : String(msg.text || "");
  return {
    id: `msg_${msg.id}`,
    role: isUser ? "user" : "assistant",
    content: [
      {
        type: "text",
        text: body,
      },
    ],
    createdAt: msg.created_at ? new Date(msg.created_at * 1000) : undefined,
    status: !isUser
      ? msg.meta?.streaming
        ? { type: "running" }
        : msg.meta?.status === "error"
        ? { type: "incomplete", reason: "error", error: msg.meta.error_message }
        : msg.meta?.stopped
        ? { type: "incomplete", reason: "cancelled" }
        : { type: "complete", reason: "stop" }
      : undefined,
    metadata: {
      custom: {
        message: msg,
      } satisfies XcnMessageMetadata,
    },
  };
}

/**
 * Backwards-compatible converter for legacy `ChatTurn` records.
 */
export function convertChatTurnToMessage(turn: ChatTurn): ThreadMessageLike {
  return {
    id: `turn_${turn.id}`,
    role: "assistant",
    content: [
      {
        type: "text",
        text: turn.response_text || "",
      },
    ],
    createdAt: turn.created_at ? new Date(turn.created_at * 1000) : undefined,
    status: { type: "complete", reason: "stop" },
    metadata: {
      custom: {
        turn,
      } satisfies XcnTurnMessageMetadata,
    },
  };
}

function extractTextFromAppendMessage(message: AppendMessage): string {
  if (!Array.isArray(message.content)) return "";
  return message.content
    .filter(
      (part): part is { type: "text"; text: string } =>
        part.type === "text" && typeof part.text === "string"
    )
    .map((part) => part.text)
    .join("\n");
}

function parseMessageId(messageId: string): number | null {
  const match = String(messageId || "").match(/^(?:msg|turn)_(\d+)$/);
  if (!match) return null;
  const num = Number(match[1]);
  return Number.isFinite(num) ? num : null;
}

/**
 * Unified `assistant-ui` external store runtime bridging atomic `ChatMessage[]` (`QAAAAAA`),
 * `isRunning`, and the Composer `prompt` draft into `AssistantRuntimeProvider`.
 */
export function useXcnAssistantRuntime({
  messages,
  isRunning,
  prompt,
  onSend,
  onDeleteMessage,
  onEditMessage,
}: UseXcnAssistantRuntimeOptions): AssistantRuntime {
  const promptRef = useRef(prompt);
  promptRef.current = prompt;

  const onSendRef = useRef(onSend);
  onSendRef.current = onSend;

  const onDeleteRef = useRef(onDeleteMessage);
  onDeleteRef.current = onDeleteMessage;

  const onEditRef = useRef(onEditMessage);
  onEditRef.current = onEditMessage;

  const convertMessage = useCallback(
    (msg: ChatMessage): ThreadMessageLike => convertChatMessageToThreadMessage(msg),
    []
  );

  const handleNew = useCallback(async (message: AppendMessage) => {
    const text = extractTextFromAppendMessage(message);
    await onSendRef.current(text);
  }, []);

  const handleDelete = useCallback(async (messageId: string) => {
    const id = parseMessageId(messageId);
    if (id !== null && onDeleteRef.current) {
      await onDeleteRef.current(id);
    }
  }, []);

  const handleEdit = useCallback(async (message: AppendMessage) => {
    const sourceId = message.sourceId;
    if (!sourceId || !onEditRef.current) return;
    const id = parseMessageId(sourceId);
    if (id === null) return;
    const nextText = extractTextFromAppendMessage(message);
    await onEditRef.current(id, nextText);
  }, []);

  const adapter = useMemo<ExternalStoreAdapter<ChatMessage>>(
    () => ({
      messages,
      isRunning,
      convertMessage,
      onNew: handleNew,
      onDelete: onDeleteMessage ? handleDelete : undefined,
      onEdit: onEditMessage ? handleEdit : undefined,
    }),
    [
      messages,
      isRunning,
      convertMessage,
      handleNew,
      handleDelete,
      handleEdit,
      onDeleteMessage,
      onEditMessage,
    ]
  );

  const runtime = useExternalStoreRuntime<ChatMessage>(adapter);

  // Keep assistant-ui composer text synchronized with external `prompt` state
  useEffect(() => {
    try {
      const composer = runtime.thread.composer;
      if (composer.getState().text !== prompt) {
        composer.setText(prompt, { origin: "external" });
      }
    } catch {
      // Ignore if thread composer is not yet mounted
    }
  }, [runtime, prompt, isRunning]);

  return runtime;
}

export { AssistantRuntimeProvider };
