import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

const PORTAL_ROOT_ID = "xcn-every-prompt-portal-root";

/**
 * Shared portal root on `document.body` scoped with `.xcn-scope.xcn-portal-root`.
 * Stops key/pointer/wheel propagation so floating popovers opened from ComfyUI
 * node inline UI never trigger ComfyUI canvas shortcuts, drags, or zoom.
 */
export function getSharedPortalRoot(): HTMLElement | undefined {
  if (typeof document === "undefined") return undefined;
  let el = document.getElementById(PORTAL_ROOT_ID);
  if (!el) {
    el = document.createElement("div");
    el.id = PORTAL_ROOT_ID;
    el.className = "xcn-scope xcn-portal-root";
    const stop = (e: Event) => e.stopPropagation();
    el.addEventListener("keydown", stop);
    el.addEventListener("keyup", stop);
    el.addEventListener("keypress", stop);
    el.addEventListener("pointerdown", stop);
    el.addEventListener("wheel", stop, { passive: true });
    document.body.appendChild(el);
  }
  return el;
}

/**
 * Resolve the portal mount target:
 * - Inside Studio `<dialog>`, callers pass `dialogRef.current` so popovers render
 *   inside the top-layer dialog rather than behind `::backdrop`.
 * - Outside `<dialog>`, falls back to the isolated `.xcn-scope.xcn-portal-root`.
 */
export function resolvePortalContainer(container?: HTMLElement | null): HTMLElement | undefined {
  if (container) return container;
  return getSharedPortalRoot();
}
