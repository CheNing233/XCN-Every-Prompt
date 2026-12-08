import { useState } from "react";

import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import type { XcnConfig } from "@/lib/api";
import { cn } from "@/lib/utils";

import { LibraryTab } from "./LibraryTab";
import { TagsTab } from "./TagsTab";
import { WildcardsSubTab } from "./WildcardsSubTab";

type AssetSubTab = "presets" | "wildcards" | "tags";

export interface AssetsTabProps {
  active: boolean;
  subTab?: AssetSubTab;
  onSubTabChange?: (sub: AssetSubTab) => void;
  portalContainer?: HTMLElement | null;
  config?: XcnConfig | null;
  onConfigSaved?: () => Promise<void> | void;
  onInsertToComposer: (text: string, mode?: "append" | "replace") => void;
  onImportComplete?: () => void;
  counts?: { prompts?: number; wildcards?: number; tagsLabel?: string };
}

export function AssetsTab({
  active,
  subTab,
  onSubTabChange,
  portalContainer,
  config,
  onConfigSaved,
  onInsertToComposer,
  onImportComplete,
  counts,
}: AssetsTabProps) {
  const [localTab, setLocalTab] = useState<AssetSubTab>("presets");
  const currentTab = subTab ?? localTab;
  const tabs = [
    ["presets", "提示词库", counts?.prompts],
    ["wildcards", "随机词表", counts?.wildcards],
    ["tags", "标签词典", counts?.tagsLabel],
  ] as const;

  function changeTab(value: string) {
    if (value === "presets" || value === "wildcards" || value === "tags") {
      if (subTab === undefined) setLocalTab(value);
      onSubTabChange?.(value);
    }
  }

  return (
    <Tabs value={currentTab} onValueChange={changeTab} activationMode="manual" className="min-w-0">
      <div className="sticky -top-4 z-10 -mx-4 -mt-4 mb-3 border-b border-border bg-background/95 px-4 pt-3 pb-2.5 backdrop-blur-xs">
        <TabsList aria-label="提示词资产" className="w-fit max-w-full flex-wrap">
          {tabs.map(([value, label, count]) => (
            <TabsTrigger key={value} value={value} className="gap-1.5">
              {label}
              {count !== undefined && count !== "" && (
                <Badge variant="pill" className="px-1.5 py-0 text-[10px]">{count.toLocaleString()}</Badge>
              )}
            </TabsTrigger>
          ))}
        </TabsList>
      </div>
      <TabsContent value="presets" forceMount className={cn("mt-0 min-w-0", currentTab !== "presets" && "hidden")}>
        <LibraryTab
          active={active && currentTab === "presets"}
          portalContainer={portalContainer}
          onInsertToComposer={onInsertToComposer}
          onImportComplete={onImportComplete}
        />
      </TabsContent>
      <TabsContent value="wildcards" forceMount className={cn("mt-0 min-w-0", currentTab !== "wildcards" && "hidden")}>
        <WildcardsSubTab
          active={active && currentTab === "wildcards"}
          portalContainer={portalContainer}
          config={config}
          onConfigSaved={onConfigSaved}
          onInsertToComposer={(text) => onInsertToComposer(text, "append")}
        />
      </TabsContent>
      <TabsContent value="tags" forceMount className={cn("mt-0 min-w-0", currentTab !== "tags" && "hidden")}>
        <TagsTab
          active={active && currentTab === "tags"}
          portalContainer={portalContainer}
          config={config}
          onConfigSaved={onConfigSaved}
          onInsertTag={(text) => onInsertToComposer(text, "append")}
        />
      </TabsContent>
    </Tabs>
  );
}
