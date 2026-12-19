import * as React from "react";
import { createRoot } from "react-dom/client";
import "./styles/globals.css";
import { StudioWorkspace } from "@/components/studio/StudioWorkspace";
import type { StudioTabId } from "@/components/composer/PromptComposer";

function readInitialTabFromUrl(): StudioTabId {
  if (typeof window === "undefined") return "compose";
  const tab = new URLSearchParams(window.location.search).get("tab")?.trim();
  const valid: StudioTabId[] = [
    "compose",
    "runtime",
    "assets",
    "library",
    "wildcards",
    "tags",
    "random",
    "history",
    "extensions",
    "rules",
    "skills",
    "fn",
    "roles",
    "models",
  ];
  return tab && (valid as string[]).includes(tab) ? (tab as StudioTabId) : "compose";
}

const StandaloneWebApp: React.FC = () => {
  const [rootEl, setRootEl] = React.useState<HTMLDivElement | null>(null);
  const initialTab = React.useMemo(() => readInitialTabFromUrl(), []);
  const { initialSessionId, sourceTabId } = React.useMemo(() => {
    if (typeof window === "undefined") {
      return { initialSessionId: undefined, sourceTabId: undefined };
    }
    const params = new URLSearchParams(window.location.search);
    return {
      initialSessionId: params.get("session")?.trim() || undefined,
      sourceTabId: params.get("sourceTab")?.trim() || undefined,
    };
  }, []);

  return (
    <div
      ref={setRootEl}
      className="xcn-scope flex h-dvh w-screen flex-col overflow-hidden bg-background text-foreground"
    >
      <StudioWorkspace
        mode="standalone"
        isOpen={true}
        openSeq={1}
        binding={null}
        initialTab={initialTab}
        initialSessionId={initialSessionId}
        sourceTabId={sourceTabId}
        portalContainer={rootEl}
      />
    </div>
  );
};

const host =
  document.getElementById("xcn-webapp-root") ||
  (() => {
    const el = document.createElement("div");
    el.id = "xcn-webapp-root";
    document.body.appendChild(el);
    return el;
  })();

createRoot(host).render(<StandaloneWebApp />);
