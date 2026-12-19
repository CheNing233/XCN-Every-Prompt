import * as React from "react";
import { createRoot, type Root } from "react-dom/client";
import type {
  AssembledOutput,
  AttachmentMeta,
  FinalOutputSnapshot,
  OutputSpec,
  SessionSnapshotPayload,
  SnapshotMode,
} from "@/lib/api";
import type { StudioTabId } from "@/components/composer/PromptComposer";
import type { SeedControlMode } from "@/lib/comfy-runtime";
import { StudioWorkspace, resolveStudioRoute } from "./StudioWorkspace";

export { resolveStudioRoute };

export interface ComposerStateData {
  project_id?: string;
  workflow_key?: string;
  session_id?: string;
  active_snapshot_id?: number | null;
  snapshot_unlock_seed?: boolean;
  snapshot_mode?: SnapshotMode;
  final_snapshot?: FinalOutputSnapshot | null;
  session_snapshot?: SessionSnapshotPayload | null;
  use_context?: boolean;
  custom_system_prompt?: string;
  context_turn_ids?: number[];
  context_message_ids?: number[];
  attachments?: AttachmentMeta[];
  rules_enabled?: boolean;
  use_wired_image?: boolean;
  llm_use_wired_image?: boolean;
  cached_output_snapshot?: {
    session_id: string;
    prompt: string;
    negative: string;
    raw_prompt: string;
    outputs?: FinalOutputSnapshot["outputs"];
  } | null;
  [key: string]: unknown;
}

export interface CanvasPortInfo {
  slotIndex: number;
  name: string;
  type: string;
  wired: boolean;
  linkCount: number;
}

export interface SyncOutputPortsOptions {
  sessionId?: string;
  removedIndex?: number;
  removedPortId?: string;
  preserveWiredExtras?: boolean;
}

export interface NodeStateSnapshot {
  prompt: string;
  engine: string;
  llm_task: string;
  queue_mode: "frozen" | "live";
  seed: number;
  control_after_generate?: SeedControlMode;
  auto_archive: boolean;
  composer_state: ComposerStateData;
  assembled?: AssembledOutput;
  wired_image_name?: string | null;
}

export interface NodeBinding {
  nodeId?: number | string;
  nodeTitle?: string;
  getState: () => NodeStateSnapshot;
  setState: (patch: Partial<NodeStateSnapshot>) => void;
  getCanvasPorts?: () => CanvasPortInfo[];
  syncOutputPorts?: (outputs: OutputSpec[], opts?: SyncOutputPortsOptions) => CanvasPortInfo[];
  syncUI?: () => Promise<void> | void;
  reloadSession?: (sessionId?: string | null) => Promise<void> | void;
  waitForRestore?: () => Promise<void>;
  subscribeState?: (listener: () => void) => () => void;
}

// --- Top-layer exit animation detection (modern-web-guidance: animate-to-from-top-layer) ---
let _supportsDisplayTransition: boolean | undefined;

function canTransitionDisplay(): boolean {
  if (_supportsDisplayTransition !== undefined) return _supportsDisplayTransition;
  if (
    typeof window === "undefined" ||
    !window.CSS?.supports?.("transition-behavior", "allow-discrete") ||
    !document.body
  ) {
    return false;
  }
  const probe = document.createElement("div");
  probe.style.cssText = "transition: display 1s allow-discrete; display: block;";
  document.body.appendChild(probe);
  getComputedStyle(probe).display;
  probe.style.display = "none";
  _supportsDisplayTransition = getComputedStyle(probe).display === "block";
  probe.remove();
  return _supportsDisplayTransition;
}

function supportsTopLayerExit(): boolean {
  if (typeof window === "undefined") return false;
  return Boolean(window.CSS?.supports?.("overlay", "auto") && canTransitionDisplay());
}

async function closeTopLayer(dialogEl: HTMLDialogElement | null): Promise<void> {
  if (!dialogEl || !dialogEl.open) return;
  if (!supportsTopLayerExit()) {
    dialogEl.setAttribute("data-closing", "");
    const animations = dialogEl.getAnimations({ subtree: true });
    if (animations.length > 0) {
      await Promise.race([
        Promise.allSettled(animations.map((a) => a.finished)),
        new Promise<void>((resolve) => window.setTimeout(resolve, 400)),
      ]);
    }
    if (!dialogEl.hasAttribute("data-closing")) return;
    dialogEl.removeAttribute("data-closing");
  }
  dialogEl.close();
}

interface StudioOpenState {
  openSeq: number;
  binding: NodeBinding | null;
  tab: StudioTabId;
}

interface StudioDialogProps {
  openState: StudioOpenState;
  onCloseComplete?: () => void;
}

export const StudioDialog: React.FC<StudioDialogProps> = ({ openState, onCloseComplete }) => {
  const [dialogEl, setDialogEl] = React.useState<HTMLDialogElement | null>(null);
  const dialogRef = React.useRef<HTMLDialogElement | null>(null);
  const [binding, setBinding] = React.useState<NodeBinding | null>(openState.binding);
  const [isOpen, setIsOpen] = React.useState(false);

  const pressedOutsideRef = React.useRef(false);
  const lastInnerOverlayEscRef = React.useRef(0);

  const setDialogRef = React.useCallback((el: HTMLDialogElement | null) => {
    dialogRef.current = el;
    setDialogEl(el);
  }, []);

  // Open dialog whenever `openState.openSeq` increments
  React.useEffect(() => {
    if (openState.openSeq === 0) return;
    const el = dialogRef.current;
    if (!el) return;

    if (openState.binding !== undefined) {
      setBinding(openState.binding);
    }
    if (!el.open) {
      el.removeAttribute("data-closing");
      el.showModal();
    }
    setIsOpen(true);
  }, [openState]);

  // Light-dismiss fallback for browsers without native `closedBy`
  React.useEffect(() => {
    const el = dialogEl;
    if (!el || "closedBy" in HTMLDialogElement.prototype) return;

    const isOutside = (e: PointerEvent) => {
      const r = el.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };

    const onDown = (e: PointerEvent) => {
      pressedOutsideRef.current = isOutside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutsideRef.current && isOutside(e)) {
        pressedOutsideRef.current = false;
        void closeTopLayer(el);
      }
    };

    el.addEventListener("pointerdown", onDown);
    el.addEventListener("pointerup", onUp);
    return () => {
      el.removeEventListener("pointerdown", onDown);
      el.removeEventListener("pointerup", onUp);
    };
  }, [dialogEl]);

  const handleClose = React.useCallback(() => {
    void closeTopLayer(dialogRef.current);
  }, []);

  return (
    <dialog
      ref={setDialogRef}
      className="xcn-studio-dialog xcn-scope"
      aria-labelledby="xcn-studio-title"
      {...({ closedby: "any" } as Record<string, unknown>)}
      onKeyDownCapture={(e) => {
        if (e.key === "Escape") {
          const el = dialogRef.current;
          const hasInnerOverlay = Boolean(
            el?.querySelector(
              '[data-state="open"][role="dialog"], [data-radix-popper-content-wrapper]'
            )
          );
          lastInnerOverlayEscRef.current = hasInnerOverlay ? performance.now() : 0;
        }
      }}
      onCancel={(e) => {
        e.preventDefault();
        const el = dialogRef.current;
        const hasInnerOverlay = Boolean(
          el?.querySelector(
            '[data-state="open"][role="dialog"], [data-radix-popper-content-wrapper]'
          )
        );
        const dismissedInnerJustNow =
          lastInnerOverlayEscRef.current > 0 &&
          performance.now() - lastInnerOverlayEscRef.current < 150;
        if (hasInnerOverlay || dismissedInnerJustNow) {
          return;
        }
        void closeTopLayer(el);
      }}
      onClose={() => {
        if (dialogRef.current) {
          dialogRef.current.returnValue = "";
        }
        setIsOpen(false);
        onCloseComplete?.();
      }}
      onKeyDown={(e) => e.stopPropagation()}
      onKeyUp={(e) => e.stopPropagation()}
      onKeyPress={(e) => e.stopPropagation()}
      onWheel={(e) => e.stopPropagation()}
    >
      <StudioWorkspace
        mode="dialog"
        isOpen={isOpen}
        openSeq={openState.openSeq}
        binding={binding}
        initialTab={openState.tab}
        portalContainer={dialogEl}
        onRequestClose={handleClose}
      />
    </dialog>
  );
};

// =========================================================================
// Singleton Controller for ComfyUI Canvas & NodeWorkbench
// =========================================================================

const STUDIO_HOST_ID = "xcn-every-prompt-studio-host";
let studioRoot: Root | null = null;
let studioHostEl: HTMLElement | null = null;
let currentOpenSeq = 0;
let lastState: StudioOpenState = {
  openSeq: 0,
  binding: null,
  tab: "compose",
};

function ensureStudioHost(): Root {
  if (!studioHostEl || !document.body.contains(studioHostEl)) {
    studioHostEl = document.getElementById(STUDIO_HOST_ID);
    if (!studioHostEl) {
      studioHostEl = document.createElement("div");
      studioHostEl.id = STUDIO_HOST_ID;
      document.body.appendChild(studioHostEl);
    }
    studioRoot = createRoot(studioHostEl);
  } else if (!studioRoot) {
    studioRoot = createRoot(studioHostEl);
  }
  return studioRoot;
}

export function openStudio(
  binding: NodeBinding | null = null,
  tab: StudioTabId = "compose"
): void {
  if (typeof document === "undefined") return;
  const root = ensureStudioHost();
  currentOpenSeq += 1;
  lastState = {
    openSeq: currentOpenSeq,
    binding: binding ?? lastState.binding,
    tab,
  };
  root.render(<StudioDialog openState={lastState} />);
}

export function closeStudio(): void {
  if (typeof document === "undefined") return;
  const dialog = studioHostEl?.querySelector("dialog.xcn-studio-dialog");
  if (dialog instanceof HTMLDialogElement) {
    void closeTopLayer(dialog);
  }
}
