"""Import scattered text/prompt nodes from existing ComfyUI workflow JSON files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

PROMPT_NODE_TYPES = {
    "DF_Text_Box",
    "ttN text",
    "CLIPTextEncode",
    "PrimitiveNode",
    "String",
    "Text Multiline",
    "ShowText|pysssss",
    "ImpactWildcardProcessor",
    "easy positive",
    "easy negative",
}

NEGATIVE_HINTS = ("worst quality", "low quality", "lowres", "bad hands", "jpeg artifacts", "激进", "neg")
ARTIST_HINTS = ("artist", "画师", "@")


def _classify_kind(title: str, content: str) -> str:
    t_low = (title or "").lower()
    c_low = (content or "").lower()
    if any(h in t_low for h in ("neg", "负面", "激进")) or sum(1 for h in NEGATIVE_HINTS if h in c_low) >= 2:
        return "negative"
    if any(h in t_low for h in ARTIST_HINTS) or (c_low.count("@") >= 1 and len(c_low) < 260):
        return "artist"
    if any(h in t_low for h in ("style", "prefix", "前缀", "质量")):
        return "prefix"
    return "full"


def extract_prompts_from_workflow(workflow_data: Dict[str, Any], source_name: str = "Workflow") -> List[Dict[str, Any]]:
    """Extract unique prompt candidates from a ComfyUI workflow JSON dict."""
    items: List[Dict[str, Any]] = []
    seen = set()

    nodes = workflow_data.get("nodes")
    if not isinstance(nodes, list):
        return items

    for node in nodes:
        if not isinstance(node, dict):
            continue
        ntype = str(node.get("type", ""))
        if ntype not in PROMPT_NODE_TYPES:
            continue
        widgets = node.get("widgets_values")
        if not isinstance(widgets, list) or not widgets:
            continue

        # Take first substantial string widget value
        text = ""
        for w in widgets:
            if isinstance(w, str) and len(w.strip()) >= 8:
                # Skip tiny delimiters like "\n" or pure mode labels
                if w.strip() in ("populate", "fixed", "randomize", "increment", "decrement"):
                    continue
                text = w.strip()
                break
        if not text:
            continue

        if text in seen:
            continue
        seen.add(text)

        raw_title = str(node.get("title", "")).strip()
        node_id = node.get("id", "")
        kind = _classify_kind(raw_title, text)
        title = raw_title if raw_title and raw_title != "DEBUG INPUT" else f"{source_name} #{node_id}"
        if raw_title == "DEBUG INPUT":
            snippet = text.splitlines()[0][:28].strip().rstrip(",")
            title = f"{source_name} #{node_id} · {snippet}"

        items.append({
            "title": title,
            "content": text,
            "kind": kind,
            "folder": f"Import/{source_name}",
            "tags": [ntype],
            "notes": f"Imported from {source_name} (node #{node_id} {ntype})",
        })

    return items


def extract_prompts_from_workflow_file(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return extract_prompts_from_workflow(data, source_name=path.stem)
