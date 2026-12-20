"""Configuration, directory auto-discovery, and profile management for XCN Every Prompt."""

from __future__ import annotations

import copy
import csv
import hmac
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .paths import (
    ATTACHMENTS_DIR,
    BIN_DIR,
    CACHE_DIR,
    CONFIG_FILE,
    CUSTOM_TAGS_FILE,
    DATA_DIR,
    DB_DIR,
    DB_PATH,
    LEGACY_DATA_DIR,
    LEGACY_MODELS_DIR,
    LLAMA_CPP_BIN_DIR,
    LLM_MODELS_DIR,
    MODELS_DIR,
    PLUGIN_ROOT,
    PROCESSORS_DIR,
    PROMPTS_DIR,
    RESOURCES_DIR,
    RULES_DIR,
    RUNTIME_DIR,
    SKILLS_DIR,
    TAG_INDEX_DB_PATH,
    TAG_REPOS_DIR,
    TAGGER_MODELS_DIR,
    TAGS_DIR,
    WILDCARD_INDEX_DIR,
    WILDCARDS_DIR,
    PluginLayout,
    is_legacy_layout_migrated,
    migrate_legacy_layout,
)
from .resource_files import (
    atomic_write_text,
    format_frontmatter_markdown,
    parse_frontmatter_markdown,
)

_MCP_ROLE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_SKILL_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_RESERVED_SKILL_IDS = frozenset({"readme"})


def _validate_skill_id(skill_id: str) -> str:
    sid = str(skill_id or "").strip()
    if not sid or not _SKILL_ID_RE.fullmatch(sid):
        raise ValueError("skill_id 必须匹配 ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
    if sid.casefold() in _RESERVED_SKILL_IDS:
        raise ValueError(f"Skill ID '{sid}' 为保留名称，请换用其他名称。")
    return sid
_VALID_CONTEXT_POLICIES = ("multi_turn", "single_turn", "optional")
_VALID_IMAGE_CARDINALITIES = ("merge_all", "take_first", "take_last", "strict_one")
_VALID_FALLBACK_POLICIES = ("fail_fast", "fallback_to_cache")
_LEGACY_GGUF_PROVIDERS = frozenset({"", "llama_cpp_subprocess", "llama_cpp_inprocess", "llama_cpp"})


def normalize_llm_provider(raw: Any) -> str:
    """Normalize LLM provider IDs to the single-track local GGUF `llama_server` runtime."""
    val = str(raw or "").strip()
    if val in _LEGACY_GGUF_PROVIDERS:
        return "llama_server"
    return val

_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_TAG_COL_ALIASES = {"tag", "title", "name", "en", "tag_name"}
_ZH_COL_ALIASES = {"zh", "cn", "zh_cn", "zh-cn", "translation", "translations", "chinese"}
_WIKI_COL_ALIASES = {
    "danbooru_text",
    "wiki",
    "wiki_text",
    "wiki_body",
    "body",
    "danbooru_translation",
    "other_names",
    "danbooru_url",
    "wiki_url",
}
_RICH_EXTRA_ALIASES = {"notes", "note", "aliases", "alias", "category", "cat", "count", "post_count", "description"}


def sniff_tag_csv_kind(path: Path) -> str:
    """Classify a tag CSV into 'wiki' | 'rich' | 'translations' | 'main' via first-row content sniffing."""
    first_row: Optional[List[str]] = None
    for enc in ("utf-8-sig", "gb18030", "latin-1"):
        try:
            with path.open("r", encoding=enc, newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    if row and any(cell.strip() for cell in row):
                        first_row = row
                        break
            break
        except UnicodeDecodeError:
            continue
        except (OSError, csv.Error):
            break

    if first_row:
        headers = [c.strip().lower().replace(" ", "_") for c in first_row]
        hset = set(headers)
        has_tag = bool(hset & _TAG_COL_ALIASES)
        if has_tag and (hset & _WIKI_COL_ALIASES):
            return "wiki"
        if has_tag and (hset & _ZH_COL_ALIASES):
            if len(headers) >= 3 or (hset & _RICH_EXTRA_ALIASES):
                return "rich"
            return "translations"
        if has_tag and ({"category", "cat", "count", "post_count", "tag_id"} & hset):
            return "main"

        # Headerless CSV sniffing
        if len(first_row) == 2:
            c1 = first_row[1].strip()
            if c1 and not c1.isdigit():
                if _CJK_RE.search(c1) or any(tok in path.name.casefold() for tok in ("-zh", "_zh", "zh_", "translate", "cn")):
                    return "translations"
        elif len(first_row) >= 3:
            c1 = first_row[1].strip()
            c2 = first_row[2].strip()
            if c1.isdigit() and c2.isdigit():
                return "main"

    name_low = path.name.casefold()
    if "wiki" in name_low:
        return "wiki"
    if any(tok in name_low for tok in ("-zh", "_zh", "zh_", "translate", "cn")):
        return "translations"
    return "main"


def format_mcp_role_token(role_id: str, secret: str) -> str:
    """Format an MCP role credential as a single Bearer token (`xcn_<role_id>.<secret>`)."""
    rid = str(role_id or "").strip()
    sec = str(secret or "").strip()
    if not rid or not sec:
        return ""
    return f"xcn_{rid}.{sec}"


def parse_mcp_role_token(token: str) -> Optional[Tuple[str, str]]:
    """Parse an MCP role Bearer token (`xcn_<role_id>.<secret>`) into `(role_id, secret)`."""
    raw = str(token or "").strip()
    if not raw.startswith("xcn_"):
        return None
    rest = raw[4:]
    if "." not in rest:
        return None
    role_id, secret = rest.split(".", 1)
    if not _MCP_ROLE_ID_RE.match(role_id):
        return None
    if not secret or any(ch.isspace() for ch in secret):
        return None
    return role_id, secret

DEFAULT_TASK_PROMPTS: Dict[str, str] = {
    "expand_nl": (
        "You are an expert anime & illustration prompt writer for Anima / Qwen-CLIP image models.\n"
        "Convert the user's tags or draft into a vivid, cohesive English natural-language visual description "
        "(2 to 4 concise sentences) covering subject appearance, pose, expression, outfit, lighting, camera angle, "
        "and atmosphere. Do not censor artistic or mature details explicitly requested by the user. "
        "Output ONLY the final description with no commentary, no markdown, and no XML tags."
    ),
    "brainstorm": (
        "You are a creative anime illustration prompt designer.\n"
        "Based on the user's brief idea (or invent a compelling anime scene if the input is empty), produce a rich, "
        "ready-to-generate prompt combining clean comma-separated Danbooru tags on the first paragraph and a concise "
        "2-sentence natural-language scene/lighting description on the second paragraph. "
        "Do not add explanations, titles, or markdown fences. Output ONLY the prompt."
    ),
    "refine_tags": (
        "You are a Danbooru tag specialist.\n"
        "Refine, deduplicate, and enrich the user's tag list with complementary composition, lighting, expression, "
        "and clothing/background details while strictly preserving the user's core subject, character, and style tags "
        "(including any @artist tags or (tag:weight) syntax). "
        "Output ONLY a clean comma-separated tag list with no explanations."
    ),
    "zh_to_prompt": (
        "You are a bilingual prompt translator specializing in Danbooru tags and anime image generation.\n"
        "Translate the user's Chinese description into accurate English Danbooru tags followed by a brief natural-language "
        "caption for lighting and mood. Keep any existing English tags, weights, or @artist tags intact. "
        "Output ONLY the resulting prompt with no commentary."
    ),
    "describe_image": (
        "You are an expert anime & illustration visual captioner for Anima / Danbooru image generation.\n"
        "Inspect the attached image(s) carefully. If the user also provided instructions or extra tags, apply those "
        "modifications faithfully (e.g., changing character, outfit, lighting, or mood). Output clean comma-separated "
        "Danbooru tags on the first paragraph followed by a concise 2-3 sentence English natural-language visual description "
        "on the second paragraph. Do not censor requested details. Output ONLY the final prompt."
    ),
    "custom": (
        "You are an AI image prompt assistant. Rewrite and enhance the user's prompt concisely. "
        "Output ONLY the final prompt text."
    ),
}

BUILTIN_SKILL_CATALOG: List[Dict[str, str]] = [
    {
        "id": "expand_nl",
        "label": "扩写 NL",
        "description": "将标签或草稿扩写为流畅英文自然语言画面描述",
        "jinja": "{{ skill('expand_nl') }}",
    },
    {
        "id": "brainstorm",
        "label": "灵感",
        "description": "根据简短构想或空输入发散生成 Tag + 场景描述",
        "jinja": "{{ skill('brainstorm') }}",
    },
    {
        "id": "refine_tags",
        "label": "润色",
        "description": "优化、去重并丰富 Danbooru 标签细节（保留核心与 @画师）",
        "jinja": "{{ skill('refine_tags') }}",
    },
    {
        "id": "zh_to_prompt",
        "label": "中译英",
        "description": "将中文描述精准翻译为 Danbooru 标签与英文场景描述",
        "jinja": "{{ skill('zh_to_prompt') }}",
    },
    {
        "id": "describe_image",
        "label": "看图",
        "description": "结合附图与修改指令反推/改写提示词",
        "jinja": "{{ skill('describe_image') }}",
    },
    {
        "id": "custom",
        "label": "自定义",
        "description": "应用自定义提示词改写指令",
        "jinja": "{{ skill('custom') }}",
    },
]

_SKILL_CATALOG_BY_ID: Dict[str, Dict[str, str]] = {item["id"]: item for item in BUILTIN_SKILL_CATALOG}
_SKILL_ALIAS_TO_ID: Dict[str, str] = {}
for _item in BUILTIN_SKILL_CATALOG:
    _SKILL_ALIAS_TO_ID[_item["id"].casefold()] = _item["id"]
    _SKILL_ALIAS_TO_ID[_item["label"].casefold()] = _item["id"]
_SKILL_ALIAS_TO_ID.update({
    "expand": "expand_nl",
    "nl": "expand_nl",
    "refine": "refine_tags",
    "tags": "refine_tags",
    "zh": "zh_to_prompt",
    "translate": "zh_to_prompt",
    "vision": "describe_image",
    "image": "describe_image",
})


_SKILL_FILE_EXTS = (".md", ".json", ".txt")
_SKILL_FRONTMATTER_ORDER = ("id", "label", "description")


def _parse_skill_file(path: Path) -> Optional[Dict[str, str]]:
    """Parse a skill file (`.md` with optional frontmatter, `.json`, or `.txt`)."""
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            raw = path.read_text(encoding="gb18030")
        except Exception:
            return None
    except OSError:
        return None

    ext = path.suffix.lower()
    sid = ""
    label = ""
    description = ""
    instruction = ""

    if ext == ".json":
        try:
            data = json.loads(raw)
        except Exception:
            return None
        if not isinstance(data, dict):
            return None
        sid = str(data.get("id") or path.stem).strip()
        label = str(data.get("label") or "").strip()
        description = str(data.get("description") or "").strip()
        instruction = str(data.get("instruction") or data.get("prompt") or data.get("content") or "").strip()
    elif ext == ".md":
        meta, body = parse_frontmatter_markdown(raw)
        sid = str(meta.get("id") or path.stem).strip()
        label = str(meta.get("label") or meta.get("name") or "").strip()
        description = str(meta.get("description") or "").strip()
        instruction = body.strip()
    else:
        sid = path.stem.strip()
        instruction = raw.strip()

    if not sid or not _SKILL_ID_RE.match(sid) or not instruction:
        return None
    return {
        "id": sid,
        "label": label,
        "description": description,
        "instruction": instruction,
    }


def _write_skill_file(
    skills_dir: Path,
    *,
    skill_id: str,
    label: str,
    description: str,
    instruction: str,
) -> Path:
    """Atomically persist a skill entry as `<skills_dir>/<skill_id>.md`."""
    skills_dir.mkdir(parents=True, exist_ok=True)
    target = skills_dir / f"{skill_id}.md"
    content = format_frontmatter_markdown(
        {
            "id": skill_id,
            "label": label or skill_id,
            "description": description or "",
        },
        instruction.strip(),
        key_order=_SKILL_FRONTMATTER_ORDER,
    )
    atomic_write_text(target, content, encoding="utf-8")
    return target


def _scan_skills_from_dirs(
    skill_dirs: Sequence[Path],
    *,
    writable_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Scan skill files from priority-ordered directories (first match per skill_id wins)."""
    found: Dict[str, Dict[str, Any]] = {}
    writable_resolved: Optional[Path] = None
    if writable_dir is not None:
        try:
            writable_resolved = writable_dir.resolve()
        except OSError:
            writable_resolved = writable_dir

    ext_priority = {".md": 0, ".json": 1, ".txt": 2}
    for root in skill_dirs:
        if not root.is_dir():
            continue
        try:
            root_resolved = root.resolve()
        except OSError:
            continue
        is_writable_root = writable_resolved is not None and root_resolved == writable_resolved
        try:
            candidates = sorted(
                root.iterdir(),
                key=lambda p: (ext_priority.get(p.suffix.lower(), 9), p.name.casefold()),
            )
        except OSError:
            continue
        for item in candidates:
            if item.name.startswith(".") or item.name.casefold() == "readme.md":
                continue
            if item.suffix.lower() not in _SKILL_FILE_EXTS:
                continue
            try:
                resolved = item.resolve(strict=True)
                if not resolved.is_file() or not resolved.is_relative_to(root_resolved):
                    continue
            except (OSError, RuntimeError):
                continue
            parsed = _parse_skill_file(resolved)
            if not parsed:
                continue
            sid = parsed["id"]
            if sid in found:
                continue
            found[sid] = {
                **parsed,
                "file_path": str(resolved),
                "writable": is_writable_root,
            }
    return found


def list_skills_from_dirs(
    skill_dirs: Sequence[Path],
    *,
    writable_dir: Optional[Path] = None,
    fallback_cfg: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Build canonical Skill catalog from file-backed `skills/` directories (with builtin fallback)."""
    disk_map = _scan_skills_from_dirs(skill_dirs, writable_dir=writable_dir)
    llm_cfg = (fallback_cfg or {}).get("llm", {}) if isinstance(fallback_cfg, dict) else {}
    task_prompts = llm_cfg.get("task_prompts", {}) if isinstance(llm_cfg, dict) else {}
    skill_meta = llm_cfg.get("skill_meta", {}) if isinstance(llm_cfg, dict) else {}
    if not isinstance(task_prompts, dict):
        task_prompts = {}
    if not isinstance(skill_meta, dict):
        skill_meta = {}

    items: List[Dict[str, Any]] = []
    for meta in BUILTIN_SKILL_CATALOG:
        sid = meta["id"]
        default_inst = DEFAULT_TASK_PROMPTS.get(sid, "")
        disk_entry = disk_map.get(sid)
        if disk_entry is not None:
            inst = disk_entry["instruction"] or default_inst
            label = disk_entry["label"] or meta["label"]
            desc = disk_entry["description"] if disk_entry["description"] != "" else meta["description"]
            file_path = disk_entry["file_path"]
            writable = bool(disk_entry.get("writable", True))
        else:
            live_inst = str(task_prompts.get(sid) or "").strip()
            inst = live_inst or default_inst
            custom_m = skill_meta.get(sid) if isinstance(skill_meta.get(sid), dict) else {}
            label = str(custom_m.get("label") or "").strip() or meta["label"]
            desc = str(custom_m.get("description") or "").strip() or meta["description"]
            file_path = str((writable_dir / f"{sid}.md") if writable_dir else "")
            writable = True

        is_modified = (
            inst != default_inst
            or label != meta["label"]
            or desc != meta["description"]
        )
        items.append({
            "id": sid,
            "label": label,
            "description": desc,
            "jinja": meta["jinja"],
            "instruction": inst,
            "builtin": True,
            "is_modified": is_modified,
            "default_instruction": default_inst,
            "file_path": file_path,
            "writable": writable,
        })

    seen_custom = set()
    for sid in sorted(disk_map.keys(), key=lambda s: s.casefold()):
        if sid in _SKILL_CATALOG_BY_ID:
            continue
        seen_custom.add(sid)
        entry = disk_map[sid]
        items.append({
            "id": sid,
            "label": entry["label"] or sid,
            "description": entry["description"],
            "jinja": f"{{{{ skill('{sid}') }}}}",
            "instruction": entry["instruction"],
            "builtin": False,
            "is_modified": False,
            "default_instruction": "",
            "file_path": entry["file_path"],
            "writable": bool(entry.get("writable", False)),
        })

    for raw_k, raw_v in task_prompts.items():
        key_str = str(raw_k or "").strip()
        if not key_str or key_str in _SKILL_CATALOG_BY_ID or key_str in seen_custom:
            continue
        inst = str(raw_v or "").strip()
        if not inst:
            continue
        custom_m = skill_meta.get(key_str) if isinstance(skill_meta.get(key_str), dict) else {}
        items.append({
            "id": key_str,
            "label": str(custom_m.get("label") or "").strip() or key_str,
            "description": str(custom_m.get("description") or "").strip(),
            "jinja": f"{{{{ skill('{key_str}') }}}}",
            "instruction": inst,
            "builtin": False,
            "is_modified": False,
            "default_instruction": "",
            "file_path": "",
            "writable": True,
        })
    return items


def list_skills_from_config(cfg: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Return canonical Skill catalog entries (6 builtin + custom task_prompts) enriched with live config."""
    llm_cfg = (cfg or {}).get("llm", {})
    if not isinstance(llm_cfg, dict):
        llm_cfg = {}
    task_prompts = llm_cfg.get("task_prompts", {})
    if not isinstance(task_prompts, dict):
        task_prompts = {}
    skill_meta = llm_cfg.get("skill_meta", {})
    if not isinstance(skill_meta, dict):
        skill_meta = {}

    items: List[Dict[str, Any]] = []
    for meta in BUILTIN_SKILL_CATALOG:
        sid = meta["id"]
        default_inst = DEFAULT_TASK_PROMPTS.get(sid, "")
        live_inst = str(task_prompts.get(sid) or "").strip()
        inst = live_inst or default_inst
        custom_m = skill_meta.get(sid) if isinstance(skill_meta.get(sid), dict) else {}
        label = str(custom_m.get("label") or "").strip() or meta["label"]
        desc = str(custom_m.get("description") or "").strip() or meta["description"]
        is_modified = (
            inst != default_inst
            or label != meta["label"]
            or desc != meta["description"]
        )
        items.append({
            "id": sid,
            "label": label,
            "description": desc,
            "jinja": meta["jinja"],
            "instruction": inst,
            "builtin": True,
            "is_modified": is_modified,
            "default_instruction": default_inst,
        })

    for raw_k, raw_v in task_prompts.items():
        key_str = str(raw_k or "").strip()
        if not key_str or key_str in _SKILL_CATALOG_BY_ID:
            continue
        inst = str(raw_v or "").strip()
        if not inst:
            continue
        custom_m = skill_meta.get(key_str) if isinstance(skill_meta.get(key_str), dict) else {}
        label = str(custom_m.get("label") or "").strip() or key_str
        desc = str(custom_m.get("description") or "").strip()
        items.append({
            "id": key_str,
            "label": label,
            "description": desc,
            "jinja": f"{{{{ skill('{key_str}') }}}}",
            "instruction": inst,
            "builtin": False,
            "is_modified": False,
            "default_instruction": "",
        })
    return items


def resolve_skill_entry(name: str, cfg: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Resolve a Skill by ID or alias against live config task_prompts / DEFAULT_TASK_PROMPTS."""
    raw = str(name or "").strip()
    if not raw:
        return None
    low = raw.casefold()
    sid = _SKILL_ALIAS_TO_ID.get(low, raw)
    llm_cfg = (cfg or {}).get("llm", {})
    if not isinstance(llm_cfg, dict):
        llm_cfg = {}
    task_prompts = llm_cfg.get("task_prompts", {})
    if not isinstance(task_prompts, dict):
        task_prompts = {}
    skill_meta = llm_cfg.get("skill_meta", {})
    if not isinstance(skill_meta, dict):
        skill_meta = {}

    if sid in _SKILL_CATALOG_BY_ID:
        meta = _SKILL_CATALOG_BY_ID[sid]
        default_inst = DEFAULT_TASK_PROMPTS.get(sid, "")
        live_inst = str(task_prompts.get(sid) or "").strip()
        inst = live_inst or default_inst
        custom_m = skill_meta.get(sid) if isinstance(skill_meta.get(sid), dict) else {}
        label = str(custom_m.get("label") or "").strip() or meta["label"]
        desc = str(custom_m.get("description") or "").strip() or meta["description"]
        is_modified = (
            inst != default_inst
            or label != meta["label"]
            or desc != meta["description"]
        )
        return {
            "id": sid,
            "label": label,
            "description": desc,
            "jinja": meta["jinja"],
            "instruction": inst,
            "builtin": True,
            "is_modified": is_modified,
            "default_instruction": default_inst,
        }

    # Also allow custom keys defined in config["llm"]["task_prompts"]
    for k, v in task_prompts.items():
        if str(k).casefold() == low and str(v or "").strip():
            key_str = str(k)
            custom_m = skill_meta.get(key_str) if isinstance(skill_meta.get(key_str), dict) else {}
            label = str(custom_m.get("label") or "").strip() or key_str
            desc = str(custom_m.get("description") or "").strip()
            return {
                "id": key_str,
                "label": label,
                "description": desc,
                "jinja": f"{{{{ skill('{key_str}') }}}}",
                "instruction": str(v).strip(),
                "builtin": False,
                "is_modified": False,
                "default_instruction": "",
            }
    return None


def detect_comfy_root() -> Optional[Path]:
    """Detect the host ComfyUI root directory if running inside or alongside ComfyUI."""
    env_root = os.environ.get("XCN_COMFY_ROOT")
    if env_root:
        candidate = Path(env_root)
        if candidate.is_dir():
            return candidate

    try:
        import folder_paths  # type: ignore

        base = getattr(folder_paths, "base_path", None)
        if base and Path(base).is_dir():
            return Path(base)
        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir and Path(models_dir).parent.is_dir():
            return Path(models_dir).parent
    except Exception:
        pass

    # Check if plugin sits inside <ComfyUI>/custom_nodes/<plugin>
    if PLUGIN_ROOT.parent.name.lower() == "custom_nodes":
        maybe_root = PLUGIN_ROOT.parent.parent
        if (maybe_root / "main.py").is_file() or (maybe_root / "models").is_dir():
            return maybe_root

    return None


def _require_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"字段 '{field}' 必须为布尔值 (true/false)")


_EXTRA_DIR_PATH_KEYS = (
    "extra_tagger_dirs",
    "extra_llm_dirs",
    "extra_wildcard_dirs",
    "extra_tag_csv_dirs",
    "extra_skill_dirs",
    "extra_rule_dirs",
    "extra_prompt_dirs",
)


def _validate_paths_patch(paths_patch: Any) -> None:
    if not isinstance(paths_patch, dict):
        raise ValueError("字段 'paths' 必须为对象")
    for key in _EXTRA_DIR_PATH_KEYS:
        if key in paths_patch:
            val = paths_patch[key]
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                raise ValueError(f"字段 'paths.{key}' 必须为字符串数组")
    for bkey in ("auto_discover_comfy_assets", "auto_discover_lmstudio"):
        if bkey in paths_patch:
            _require_bool(paths_patch[bkey], f"paths.{bkey}")
    if "llama_server_path" in paths_patch:
        val = paths_patch.get("llama_server_path")
        if val is not None and not isinstance(val, str):
            raise ValueError("字段 'paths.llama_server_path' 必须为字符串")


def _normalize_paths_section(raw_paths: Any) -> Dict[str, Any]:
    defaults = default_config()["paths"]
    if not isinstance(raw_paths, dict):
        return copy.deepcopy(defaults)
    out = copy.deepcopy(defaults)
    for key in _EXTRA_DIR_PATH_KEYS:
        raw_list = raw_paths.get(key)
        if isinstance(raw_list, list):
            out[key] = [x.strip() for x in raw_list if isinstance(x, str) and x.strip()]
    for bkey in ("auto_discover_comfy_assets", "auto_discover_lmstudio"):
        if isinstance(raw_paths.get(bkey), bool):
            out[bkey] = raw_paths[bkey]
    raw_ls = raw_paths.get("llama_server_path")
    if isinstance(raw_ls, str):
        out["llama_server_path"] = raw_ls.strip()
    return out


def default_config() -> Dict[str, Any]:
    return {
        "version": 1,
        "paths": {
            "auto_discover_comfy_assets": True,
            "auto_discover_lmstudio": True,
            "llama_server_path": "",
            "extra_llm_dirs": [],
            "extra_tagger_dirs": [],
            "extra_wildcard_dirs": [],
            "extra_tag_csv_dirs": [],
            "extra_skill_dirs": [],
            "extra_rule_dirs": [],
            "extra_prompt_dirs": [],
        },
        "vram": {
            "free_comfy_vram_before_load": True,
            "strict_serial_unload": True,
            "keep_alive_sec": 300,
            "unload_before_comfy_queue": True,
            "preload_to_ram": False,
            "ram_reserve_gb": 6.0,
        },
        "tagger": {
            "model": "",
            "general_threshold": 0.35,
            "character_threshold": 0.85,
            "meta_threshold": 0.50,
            "rating_threshold": 0.50,
            "replace_underscore": True,
            "escape_brackets": True,
            "use_gpu": True,
            "auto_unload": True,
            "exclude_tags": "",
            "sort_by_score": False,
            "roles": [],
        },
        "llm": {
            "default_profile": "",
            "profiles": [],
            "task_prompts": copy.deepcopy(DEFAULT_TASK_PROMPTS),
            "skill_meta": {},
        },
        "autocomplete": {
            "enabled": True,
            "max_results": 25,
            "replace_underscore": True,
            "escape_brackets": True,
            "append_comma": True,
        },
        "external_access": {
            "allow_remote": False,
            "bearer_token": "",
            "allow_read_post": True,
            "allow_map": True,
            "allow_run": False,
            "allow_unauthenticated_loopback": True,
            "mcp_roles": [],
            "disabled_mcp_tools": [],
        },
        "roles": {
            "allow_unmanaged_local_models": False,
            "disabled_fn_ids": [],
        },
        "replay": {
            "default_fallback_policy": "fallback_to_cache",
            "max_images": 8,
            "default_max_retries": 0,
        },
    }


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class ConfigManager:
    """Thread-safe configuration, file-backed skills, and unified resource directory manager."""

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        comfy_root: Optional[Path] = None,
        *,
        resources_dir: Optional[Path] = None,
        runtime_dir: Optional[Path] = None,
        layout: Optional[PluginLayout] = None,
    ):
        self.layout = layout or PluginLayout.resolve(
            data_dir=data_dir,
            resources_dir=resources_dir,
            runtime_dir=runtime_dir,
        )
        self.layout.ensure_directories()
        if self.layout.is_default_plugin_layout:
            migrate_legacy_layout(self.layout)
        self.resources_dir = self.layout.resources_dir
        self.runtime_dir = self.layout.runtime_dir
        self.data_dir = self.layout.runtime_dir  # Backwards-compatible alias
        self.config_path = self.layout.config_path
        self.comfy_root = Path(comfy_root) if comfy_root else detect_comfy_root()
        self._lock = threading.RLock()
        self._config: Dict[str, Any] = default_config()
        self.load()

    @property
    def llama_cpp_bin_dir(self) -> Path:
        return self.layout.llama_cpp_bin_dir

    @property
    def skills_dir(self) -> Path:
        return self.layout.skills_dir

    @property
    def wildcards_dir(self) -> Path:
        return self.layout.wildcards_dir

    @property
    def tags_dir(self) -> Path:
        return self.layout.tags_dir

    @property
    def tag_repos_dir(self) -> Path:
        return self.layout.tag_repos_dir

    @property
    def custom_tags_file(self) -> Path:
        return self.layout.custom_tags_file

    @property
    def models_dir(self) -> Path:
        return self.layout.models_dir

    @property
    def llm_models_dir(self) -> Path:
        return self.layout.llm_models_dir

    @property
    def tagger_models_dir(self) -> Path:
        return self.layout.tagger_models_dir

    @property
    def processors_dir(self) -> Path:
        return self.layout.processors_dir

    @property
    def rules_dir(self) -> Path:
        return self.layout.rules_dir

    @property
    def prompts_dir(self) -> Path:
        return self.layout.prompts_dir

    @property
    def attachments_dir(self) -> Path:
        return self.layout.attachments_dir

    @property
    def cache_dir(self) -> Path:
        return self.layout.cache_dir

    @property
    def db_path(self) -> Path:
        return self.layout.db_path

    @property
    def tag_index_db_path(self) -> Path:
        return self.layout.tag_index_db_path

    @property
    def wildcard_index_dir(self) -> Path:
        return self.layout.wildcard_index_dir

    def _skill_file_exists_for_id(self, skill_id: str) -> bool:
        for ext in _SKILL_FILE_EXTS:
            if (self.layout.skills_dir / f"{skill_id}{ext}").is_file():
                return True
        return False

    def _ensure_skill_files_locked(
        self,
        *,
        legacy_task_prompts: Optional[Dict[str, Any]] = None,
        legacy_skill_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Materialize default builtin skills & migrate any legacy config.json skills into `skills/*.md`."""
        self.layout.skills_dir.mkdir(parents=True, exist_ok=True)
        tp = legacy_task_prompts if isinstance(legacy_task_prompts, dict) else {}
        sm = legacy_skill_meta if isinstance(legacy_skill_meta, dict) else {}

        for meta in BUILTIN_SKILL_CATALOG:
            sid = meta["id"]
            if self._skill_file_exists_for_id(sid):
                continue
            inst = str(tp.get(sid) or "").strip() or DEFAULT_TASK_PROMPTS[sid]
            cm = sm.get(sid) if isinstance(sm.get(sid), dict) else {}
            label = str(cm.get("label") or "").strip() or meta["label"]
            desc = str(cm.get("description") or "").strip() or meta["description"]
            _write_skill_file(
                self.layout.skills_dir,
                skill_id=sid,
                label=label,
                description=desc,
                instruction=inst,
            )

        for raw_k, raw_v in tp.items():
            sid = str(raw_k or "").strip()
            if not sid or sid in _SKILL_CATALOG_BY_ID or not _SKILL_ID_RE.fullmatch(sid) or sid.casefold() in _RESERVED_SKILL_IDS:
                continue
            inst = str(raw_v or "").strip()
            if not inst or self._skill_file_exists_for_id(sid):
                continue
            cm = sm.get(sid) if isinstance(sm.get(sid), dict) else {}
            label = str(cm.get("label") or "").strip() or sid
            desc = str(cm.get("description") or "").strip()
            _write_skill_file(
                self.layout.skills_dir,
                skill_id=sid,
                label=label,
                description=desc,
                instruction=inst,
            )

    def load(self) -> Dict[str, Any]:
        with self._lock:
            base = default_config()
            config_existed = self.config_path.is_file()
            raw_legacy_tp: Optional[Dict[str, Any]] = None
            raw_legacy_sm: Optional[Dict[str, Any]] = None
            if config_existed:
                try:
                    raw = json.loads(self.config_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        raw_llm = raw.get("llm")
                        if isinstance(raw_llm, dict):
                            if isinstance(raw_llm.get("task_prompts"), dict):
                                raw_legacy_tp = raw_llm.get("task_prompts")
                            if isinstance(raw_llm.get("skill_meta"), dict):
                                raw_legacy_sm = raw_llm.get("skill_meta")
                        base = _deep_merge(base, raw)
                except Exception:
                    pass
            base = self._normalize_runtime_sections(base)
            self._ensure_skill_files_locked(
                legacy_task_prompts=raw_legacy_tp,
                legacy_skill_meta=raw_legacy_sm,
            )
            had_legacy_skills = bool(raw_legacy_tp or raw_legacy_sm)
            if had_legacy_skills and isinstance(base.get("llm"), dict):
                base["llm"].pop("task_prompts", None)
                base["llm"].pop("skill_meta", None)
            ext = base["external_access"]
            needs_save = (not config_existed) or had_legacy_skills
            if ext.get("allow_remote") and not str(ext.get("bearer_token") or "").strip():
                ext["bearer_token"] = secrets.token_urlsafe(24)
                needs_save = True
            if needs_save:
                self._save_locked(base)
            else:
                self._config = base
            return self.get()

    @staticmethod
    def _clamp_threshold(val: Any, default: float) -> float:
        try:
            return max(0.0, min(1.0, float(val)))
        except (TypeError, ValueError):
            return default

    @classmethod
    def _normalize_runtime_sections(cls, cfg: Dict[str, Any]) -> Dict[str, Any]:
        ext = cfg.get("external_access")
        if not isinstance(ext, dict):
            ext = {}
        raw_mcp_roles = ext.get("mcp_roles")
        norm_mcp_roles: List[Dict[str, Any]] = []
        seen_mcp_ids = set()
        if isinstance(raw_mcp_roles, list):
            for item in raw_mcp_roles:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id") or "").strip().lower()
                if not rid or not _MCP_ROLE_ID_RE.match(rid) or rid in seen_mcp_ids:
                    continue
                seen_mcp_ids.add(rid)
                try:
                    created_at = float(item.get("created_at") or 0.0)
                except (TypeError, ValueError):
                    created_at = 0.0
                norm_mcp_roles.append({
                    "id": rid,
                    "name": str(item.get("name") or rid).strip() or rid,
                    "secret": str(item.get("secret") or "").strip(),
                    "enabled": bool(item.get("enabled", True)),
                    "allow_remote": bool(item.get("allow_remote", False)),
                    "allow_read_post": bool(item.get("allow_read_post", True)),
                    "allow_map": bool(item.get("allow_map", True)),
                    "allow_run": bool(item.get("allow_run", False)),
                    "description": str(item.get("description") or "").strip(),
                    "created_at": created_at,
                })
        raw_disabled_mcp = ext.get("disabled_mcp_tools")
        norm_disabled_mcp: List[str] = []
        seen_disabled_mcp = set()
        if isinstance(raw_disabled_mcp, list):
            for item in raw_disabled_mcp:
                tname = str(item or "").strip()
                if tname and tname not in seen_disabled_mcp:
                    seen_disabled_mcp.add(tname)
                    norm_disabled_mcp.append(tname)
        cfg["external_access"] = {
            "allow_remote": bool(ext.get("allow_remote", False)),
            "bearer_token": str(ext.get("bearer_token") or "").strip(),
            "allow_read_post": bool(ext.get("allow_read_post", True)),
            "allow_map": bool(ext.get("allow_map", True)),
            "allow_run": bool(ext.get("allow_run", False)),
            "allow_unauthenticated_loopback": bool(ext.get("allow_unauthenticated_loopback", True)),
            "mcp_roles": norm_mcp_roles,
            "disabled_mcp_tools": norm_disabled_mcp,
        }

        tagger = cfg.get("tagger")
        if not isinstance(tagger, dict):
            tagger = default_config()["tagger"]
        raw_tagger_roles = tagger.get("roles")
        norm_tagger_roles: List[Dict[str, Any]] = []
        seen_tagger_ids = set()
        if isinstance(raw_tagger_roles, list):
            for item in raw_tagger_roles:
                if not isinstance(item, dict):
                    continue
                rid = str(item.get("id") or "").strip()
                if not rid or rid.casefold() in seen_tagger_ids:
                    continue
                seen_tagger_ids.add(rid.casefold())
                img_card = str(item.get("image_cardinality") or "merge_all").strip()
                if img_card not in _VALID_IMAGE_CARDINALITIES:
                    img_card = "merge_all"
                fb_pol = str(item.get("fallback_policy") or "").strip()
                if fb_pol not in _VALID_FALLBACK_POLICIES:
                    fb_pol = ""
                norm_tagger_roles.append({
                    "id": rid,
                    "name": str(item.get("name") or rid).strip() or rid,
                    "model": str(item.get("model") or "").strip(),
                    "general_threshold": cls._clamp_threshold(
                        item.get("general_threshold", tagger.get("general_threshold", 0.35)), 0.35
                    ),
                    "character_threshold": cls._clamp_threshold(
                        item.get("character_threshold", tagger.get("character_threshold", 0.85)), 0.85
                    ),
                    "meta_threshold": cls._clamp_threshold(
                        item.get("meta_threshold", tagger.get("meta_threshold", 0.50)), 0.50
                    ),
                    "rating_threshold": cls._clamp_threshold(
                        item.get("rating_threshold", tagger.get("rating_threshold", 0.50)), 0.50
                    ),
                    "replace_underscore": bool(item.get("replace_underscore", tagger.get("replace_underscore", True))),
                    "escape_brackets": bool(item.get("escape_brackets", tagger.get("escape_brackets", True))),
                    "use_gpu": bool(item.get("use_gpu", tagger.get("use_gpu", True))),
                    "auto_unload": bool(item.get("auto_unload", tagger.get("auto_unload", True))),
                    "exclude_tags": str(item.get("exclude_tags") or ""),
                    "sort_by_score": bool(item.get("sort_by_score", False)),
                    "enabled": bool(item.get("enabled", True)),
                    "image_cardinality": img_card,
                    "fallback_policy": fb_pol,
                })
        tagger["roles"] = norm_tagger_roles
        cfg["tagger"] = tagger

        llm = cfg.get("llm")
        if not isinstance(llm, dict):
            llm = default_config()["llm"]
        if not isinstance(llm.get("task_prompts"), dict):
            llm["task_prompts"] = copy.deepcopy(DEFAULT_TASK_PROMPTS)
        raw_skill_meta = llm.get("skill_meta")
        norm_skill_meta: Dict[str, Dict[str, str]] = {}
        if isinstance(raw_skill_meta, dict):
            for k, v in raw_skill_meta.items():
                ks = str(k or "").strip()
                if not ks or not isinstance(v, dict):
                    continue
                norm_skill_meta[ks] = {
                    "label": str(v.get("label") or "").strip(),
                    "description": str(v.get("description") or "").strip(),
                }
        llm["skill_meta"] = norm_skill_meta

        raw_profiles = llm.get("profiles")
        if isinstance(raw_profiles, list):
            norm_profiles: List[Dict[str, Any]] = []
            for p in raw_profiles:
                if not isinstance(p, dict):
                    continue
                prof = copy.deepcopy(p)
                prof["provider"] = normalize_llm_provider(prof.get("provider"))
                prof.pop("chat_handler", None)
                prof["enabled"] = bool(prof.get("enabled", True))
                if "context_policy" in prof:
                    cp = str(prof.get("context_policy") or "").strip()
                    if cp in _VALID_CONTEXT_POLICIES:
                        prof["context_policy"] = cp
                    else:
                        prof.pop("context_policy", None)
                if "image_cardinality" in prof:
                    ic = str(prof.get("image_cardinality") or "").strip()
                    if ic in _VALID_IMAGE_CARDINALITIES:
                        prof["image_cardinality"] = ic
                    else:
                        prof.pop("image_cardinality", None)
                if "fallback_policy" in prof:
                    fp = str(prof.get("fallback_policy") or "").strip()
                    if fp in _VALID_FALLBACK_POLICIES:
                        prof["fallback_policy"] = fp
                    else:
                        prof.pop("fallback_policy", None)
                if "max_retries" in prof:
                    raw_mr = prof.get("max_retries")
                    if raw_mr is None or (isinstance(raw_mr, str) and not raw_mr.strip()):
                        prof.pop("max_retries", None)
                    else:
                        try:
                            prof["max_retries"] = max(0, min(2, int(raw_mr)))
                        except (TypeError, ValueError):
                            prof.pop("max_retries", None)
                if "system_prompt" in prof:
                    prof["system_prompt"] = str(prof.get("system_prompt") or "")
                if "keep_alive_sec" in prof:
                    raw_ka = prof.get("keep_alive_sec")
                    if raw_ka is None or (isinstance(raw_ka, str) and not raw_ka.strip()):
                        prof.pop("keep_alive_sec", None)
                    else:
                        try:
                            prof["keep_alive_sec"] = max(0, min(3600, int(raw_ka)))
                        except (TypeError, ValueError):
                            prof.pop("keep_alive_sec", None)
                if "use_mmap" in prof:
                    raw_mm = prof.get("use_mmap")
                    if isinstance(raw_mm, bool):
                        prof["use_mmap"] = raw_mm
                    elif isinstance(raw_mm, str):
                        low_mm = raw_mm.strip().lower()
                        if low_mm in ("auto", "dio"):
                            prof["use_mmap"] = low_mm
                        elif low_mm in ("true", "mmap"):
                            prof["use_mmap"] = True
                        elif low_mm in ("false", "none"):
                            prof["use_mmap"] = False
                        else:
                            prof["use_mmap"] = "auto"
                    else:
                        prof["use_mmap"] = "auto"
                if "flash_attn" in prof:
                    prof["flash_attn"] = bool(prof.get("flash_attn"))
                if "n_batch" in prof:
                    raw_nb = prof.get("n_batch")
                    if raw_nb is None or (isinstance(raw_nb, str) and not raw_nb.strip()):
                        prof.pop("n_batch", None)
                    else:
                        try:
                            prof["n_batch"] = max(64, min(8192, int(raw_nb)))
                        except (TypeError, ValueError):
                            prof.pop("n_batch", None)
                if "n_threads" in prof:
                    raw_nt = prof.get("n_threads")
                    if raw_nt is None or (isinstance(raw_nt, str) and not raw_nt.strip()):
                        prof.pop("n_threads", None)
                    else:
                        try:
                            prof["n_threads"] = max(0, min(128, int(raw_nt)))
                        except (TypeError, ValueError):
                            prof.pop("n_threads", None)
                if "preload_to_ram" in prof:
                    if prof.get("preload_to_ram") is None:
                        prof.pop("preload_to_ram", None)
                    else:
                        prof["preload_to_ram"] = bool(prof.get("preload_to_ram"))
                norm_profiles.append(prof)
            llm["profiles"] = norm_profiles
        else:
            llm["profiles"] = []
        valid_profile_ids = {str(p.get("id") or "").strip() for p in llm["profiles"] if isinstance(p, dict)}
        raw_default_profile = str(llm.get("default_profile") or "").strip()
        llm["default_profile"] = raw_default_profile if raw_default_profile in valid_profile_ids else ""
        cfg["llm"] = llm

        vram_cfg = cfg.get("vram")
        if not isinstance(vram_cfg, dict):
            vram_cfg = {}
        try:
            ka_sec = max(0, min(3600, int(vram_cfg.get("keep_alive_sec", 300))))
        except (TypeError, ValueError):
            ka_sec = 300
        try:
            ram_res_gb = round(max(1.0, min(64.0, float(vram_cfg.get("ram_reserve_gb", 6.0)))), 1)
        except (TypeError, ValueError):
            ram_res_gb = 6.0
        cfg["vram"] = {
            "free_comfy_vram_before_load": bool(vram_cfg.get("free_comfy_vram_before_load", True)),
            "strict_serial_unload": bool(vram_cfg.get("strict_serial_unload", True)),
            "keep_alive_sec": ka_sec,
            "unload_before_comfy_queue": bool(vram_cfg.get("unload_before_comfy_queue", True)),
            "preload_to_ram": bool(vram_cfg.get("preload_to_ram", False)),
            "ram_reserve_gb": ram_res_gb,
        }

        roles_cfg = cfg.get("roles")
        if not isinstance(roles_cfg, dict):
            roles_cfg = {}
        raw_disabled = roles_cfg.get("disabled_fn_ids")
        disabled_fn_ids: List[str] = []
        seen_fn = set()
        if isinstance(raw_disabled, list):
            for x in raw_disabled:
                s = str(x or "").strip()
                if s and s not in seen_fn:
                    seen_fn.add(s)
                    disabled_fn_ids.append(s)
        cfg["roles"] = {
            "allow_unmanaged_local_models": bool(roles_cfg.get("allow_unmanaged_local_models", False)),
            "disabled_fn_ids": disabled_fn_ids,
        }

        rep = cfg.get("replay")
        if not isinstance(rep, dict):
            rep = {}
        policy = str(rep.get("default_fallback_policy") or "fallback_to_cache").strip()
        if policy not in ("fail_fast", "fallback_to_cache"):
            policy = "fallback_to_cache"
        try:
            max_imgs = max(1, min(32, int(rep.get("max_images", 8))))
        except (TypeError, ValueError):
            max_imgs = 8
        try:
            max_ret = max(0, min(2, int(rep.get("default_max_retries", 0))))
        except (TypeError, ValueError):
            max_ret = 0
        cfg["replay"] = {
            "default_fallback_policy": policy,
            "max_images": max_imgs,
            "default_max_retries": max_ret,
        }
        cfg["paths"] = _normalize_paths_section(cfg.get("paths"))
        return cfg

    def _skill_dirs_locked(self) -> List[Path]:
        paths_cfg = self._config.get("paths") if isinstance(self._config.get("paths"), dict) else {}
        candidates: List[Path] = [self.layout.skills_dir]
        for extra in paths_cfg.get("extra_skill_dirs", []):
            if str(extra).strip():
                candidates.append(Path(extra))
        return self._dedup_existing_dirs(candidates)

    def _list_skills_locked(self) -> List[Dict[str, Any]]:
        return list_skills_from_dirs(
            self._skill_dirs_locked(),
            writable_dir=self.layout.skills_dir,
            fallback_cfg=self._config,
        )

    def get(self) -> Dict[str, Any]:
        with self._lock:
            out = copy.deepcopy(self._config)
            live_skills = self._list_skills_locked()
            llm = out.setdefault("llm", {})
            llm["task_prompts"] = {item["id"]: item["instruction"] for item in live_skills}
            llm["skill_meta"] = {
                item["id"]: {"label": item["label"], "description": item["description"]}
                for item in live_skills
                if (not item["builtin"]) or item["is_modified"]
            }
            return out

    def ensure_bearer_token(self, *, force_regenerate: bool = False) -> str:
        """Ensure external_access.bearer_token is a non-empty 32+ char secret and persist it."""
        with self._lock:
            token = str(self._config["external_access"].get("bearer_token") or "").strip()
            if force_regenerate or not token:
                token = secrets.token_urlsafe(24)
                candidate = copy.deepcopy(self._config)
                candidate["external_access"]["bearer_token"] = token
                self._save_locked(candidate)
            return token

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            prev_ext = self._config.get("external_access", {})
            prev_bearer = str(prev_ext.get("bearer_token") or "")
            prev_mcp_secrets = {
                str(r.get("id") or "").strip().lower(): str(r.get("secret") or "")
                for r in (prev_ext.get("mcp_roles") or [])
                if isinstance(r, dict) and r.get("id")
            }
            prev_api_keys = {
                str(p.get("id") or "").strip(): str(p.get("api_key") or "")
                for p in (self._config.get("llm", {}).get("profiles") or [])
                if isinstance(p, dict) and p.get("id")
            }

            if "paths" in patch:
                _validate_paths_patch(patch.get("paths"))

            raw_ext_patch = patch.get("external_access")
            if raw_ext_patch is not None:
                if not isinstance(raw_ext_patch, dict):
                    raise ValueError("字段 'external_access' 必须为对象")
                for bkey in (
                    "allow_remote",
                    "allow_read_post",
                    "allow_map",
                    "allow_run",
                    "allow_unauthenticated_loopback",
                ):
                    if bkey in raw_ext_patch:
                        _require_bool(raw_ext_patch[bkey], f"external_access.{bkey}")
                if "bearer_token" in raw_ext_patch:
                    raw_bt = str(raw_ext_patch.get("bearer_token") or "").strip()
                    if raw_bt == "***" and not prev_bearer:
                        raise ValueError("无法保存脱敏占位符 '***' 作为 Bearer Token")
                if "disabled_mcp_tools" in raw_ext_patch:
                    raw_dmt = raw_ext_patch.get("disabled_mcp_tools")
                    if not isinstance(raw_dmt, list):
                        raise ValueError("字段 'external_access.disabled_mcp_tools' 必须为字符串数组")
                if "mcp_roles" in raw_ext_patch:
                    raw_roles_patch = raw_ext_patch.get("mcp_roles")
                    if not isinstance(raw_roles_patch, list):
                        raise ValueError("字段 'external_access.mcp_roles' 必须为数组")
                    for idx, item in enumerate(raw_roles_patch):
                        if not isinstance(item, dict):
                            continue
                        for rkey in ("enabled", "allow_remote", "allow_read_post", "allow_map", "allow_run"):
                            if rkey in item:
                                _require_bool(item[rkey], f"external_access.mcp_roles[{idx}].{rkey}")
                        rid = str(item.get("id") or "").strip().lower()
                        raw_sec = str(item.get("secret") or "").strip()
                        if raw_sec == "***" and not prev_mcp_secrets.get(rid):
                            raise ValueError(f"无法保存脱敏占位符 '***' 作为 MCP 角色 '{rid}' 的密钥")

            raw_llm_patch = patch.get("llm")
            if isinstance(raw_llm_patch, dict) and isinstance(raw_llm_patch.get("profiles"), list):
                for p in raw_llm_patch["profiles"]:
                    if not isinstance(p, dict):
                        continue
                    pid = str(p.get("id") or "").strip()
                    if str(p.get("api_key") or "").strip() == "***" and not prev_api_keys.get(pid):
                        raise ValueError(f"无法保存脱敏占位符 '***' 作为模型配置 '{pid}' 的 API Key")

            merged = _deep_merge(self._config, patch)

            # Preserve real secrets/api_keys if UI submits masked "***" placeholder
            merged_ext = merged.get("external_access")
            if isinstance(merged_ext, dict):
                if str(merged_ext.get("bearer_token") or "").strip() == "***" and prev_bearer:
                    merged_ext["bearer_token"] = prev_bearer
                if isinstance(merged_ext.get("mcp_roles"), list):
                    for r in merged_ext["mcp_roles"]:
                        if not isinstance(r, dict):
                            continue
                        rid = str(r.get("id") or "").strip().lower()
                        raw_sec = str(r.get("secret") or "").strip()
                        if rid in prev_mcp_secrets and raw_sec in ("***", ""):
                            r["secret"] = prev_mcp_secrets[rid]

            merged_llm = merged.get("llm")
            if isinstance(merged_llm, dict) and isinstance(merged_llm.get("profiles"), list):
                for p in merged_llm["profiles"]:
                    if not isinstance(p, dict):
                        continue
                    pid = str(p.get("id") or "").strip()
                    if pid in prev_api_keys and str(p.get("api_key") or "").strip() == "***":
                        p["api_key"] = prev_api_keys[pid]

            # Sync legacy `llm.task_prompts` / `llm.skill_meta` patches directly to file-backed `skills/*.md`
            if isinstance(raw_llm_patch, dict):
                patched_tp = raw_llm_patch.get("task_prompts")
                patched_sm = raw_llm_patch.get("skill_meta")
                touched_ids = set()
                if isinstance(patched_tp, dict):
                    touched_ids.update(str(k).strip() for k in patched_tp.keys() if str(k).strip())
                if isinstance(patched_sm, dict):
                    touched_ids.update(str(k).strip() for k in patched_sm.keys() if str(k).strip())
                if touched_ids:
                    current_by_id = {item["id"]: item for item in self._list_skills_locked()}
                    for sid in touched_ids:
                        if not _SKILL_ID_RE.match(sid):
                            continue
                        existing = current_by_id.get(sid) or {}
                        new_inst = (
                            str(patched_tp.get(sid) or "").strip()
                            if isinstance(patched_tp, dict) and sid in patched_tp
                            else str(existing.get("instruction") or DEFAULT_TASK_PROMPTS.get(sid, "")).strip()
                        )
                        if not new_inst:
                            continue
                        sm_entry = patched_sm.get(sid) if isinstance(patched_sm, dict) and isinstance(patched_sm.get(sid), dict) else {}
                        builtin_meta = _SKILL_CATALOG_BY_ID.get(sid) or {}
                        new_label = str(sm_entry.get("label") or "").strip() or str(existing.get("label") or builtin_meta.get("label") or sid)
                        new_desc = str(sm_entry.get("description") or "").strip() or str(existing.get("description") or builtin_meta.get("description") or "")
                        _write_skill_file(
                            self.layout.skills_dir,
                            skill_id=sid,
                            label=new_label,
                            description=new_desc,
                            instruction=new_inst,
                        )

            # Ensure profiles list remains a list (empty list is valid — no implicit default LLM role)
            profiles = merged.get("llm", {}).get("profiles", [])
            if not isinstance(profiles, list):
                merged["llm"]["profiles"] = []
            merged = self._normalize_runtime_sections(merged)
            if merged["external_access"]["allow_remote"] and not merged["external_access"]["bearer_token"]:
                merged["external_access"]["bearer_token"] = secrets.token_urlsafe(24)
            self._save_locked(merged)
            return self.get()

    def _save_locked(self, candidate: Dict[str, Any]) -> None:
        self.layout.runtime_dir.mkdir(parents=True, exist_ok=True)
        # Keep runtime/config.json lean: skills live as standalone files under resources/skills/
        to_persist = copy.deepcopy(candidate)
        if isinstance(to_persist.get("llm"), dict):
            to_persist["llm"].pop("task_prompts", None)
            to_persist["llm"].pop("skill_meta", None)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.layout.runtime_dir, prefix="config.", suffix=".tmp", delete=False,
            ) as tmp:
                tmp_path = Path(tmp.name)
                json.dump(to_persist, tmp, ensure_ascii=False, indent=2)
            os.replace(tmp_path, self.config_path)
        except BaseException:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        self._config = candidate

    def get_llm_profile(self, profile_id: Optional[str] = None) -> Dict[str, Any]:
        cfg = self.get()
        llm_cfg = cfg["llm"]
        profiles = llm_cfg.get("profiles", [])
        target = (profile_id or "").strip()
        if not target or target == "default":
            target = llm_cfg.get("default_profile") or (profiles[0]["id"] if profiles else "")
        for p in profiles:
            if p.get("id") == target or p.get("name") == target:
                return copy.deepcopy(p)
        if profiles:
            return copy.deepcopy(profiles[0])
        return {
            "id": "",
            "name": "",
            "provider": "llama_server",
            "enabled": True,
            "model_path": "",
            "system_prompt": "",
            "temperature": 0.75,
            "top_p": 0.90,
            "max_tokens": 512,
            "strip_thinking": True,
            "auto_unload": False,
            "use_mmap": "auto",
            "flash_attn": True,
            "n_batch": 2048,
            "n_threads": 0,
            "preload_to_ram": False,
            "timeout_sec": 90,
        }

    def list_llm_profile_ids(self) -> List[str]:
        cfg = self.get()
        ids = ["default"]
        for p in cfg["llm"].get("profiles", []):
            pid = str(p.get("id", "")).strip()
            if pid and pid not in ids:
                ids.append(pid)
        return ids

    def list_skills(self) -> List[Dict[str, Any]]:
        with self._lock:
            return self._list_skills_locked()

    def resolve_skill(self, name: str) -> Optional[Dict[str, Any]]:
        raw = str(name or "").strip()
        if not raw:
            return None
        low = raw.casefold()
        target_id = _SKILL_ALIAS_TO_ID.get(low, raw)
        items = self.list_skills()
        for entry in items:
            if entry["id"] == target_id or entry["id"].casefold() == low:
                return entry
        for entry in items:
            if str(entry.get("label") or "").casefold() == low:
                return entry
        return None

    def _remove_owned_skill_siblings_locked(self, sid: str, *, keep_path: Optional[Path] = None) -> bool:
        """Delete only files inside writable `skills_dir` whose parsed skill ID actually matches `sid`."""
        deleted = False
        if not self.layout.skills_dir.is_dir():
            return False
        skills_root = self.layout.skills_dir.resolve()
        keep_resolved = keep_path.resolve() if keep_path is not None else None
        for item in list(self.layout.skills_dir.iterdir()):
            if item.name.startswith(".") or item.name.casefold() == "readme.md":
                continue
            if item.suffix.lower() not in _SKILL_FILE_EXTS or not item.is_file():
                continue
            try:
                resolved = item.resolve(strict=True)
                if not resolved.is_relative_to(skills_root):
                    continue
            except (OSError, RuntimeError):
                continue
            if keep_resolved is not None and resolved == keep_resolved:
                continue
            parsed = _parse_skill_file(resolved)
            if parsed and parsed["id"] == sid:
                try:
                    resolved.unlink()
                    deleted = True
                except OSError:
                    pass
        return deleted

    def upsert_skill(
        self,
        *,
        skill_id: str,
        label: str = "",
        description: str = "",
        instruction: str = "",
    ) -> Dict[str, Any]:
        sid = _validate_skill_id(skill_id)
        inst = str(instruction or "").strip()
        if not inst:
            raise ValueError("Skill instruction 不能为空")
        clean_label = str(label or "").strip()
        clean_desc = str(description or "").strip()

        with self._lock:
            if sid in _SKILL_CATALOG_BY_ID:
                builtin_meta = _SKILL_CATALOG_BY_ID[sid]
                eff_label = clean_label or builtin_meta["label"]
                eff_desc = clean_desc or builtin_meta["description"]
            else:
                eff_label = clean_label or sid
                eff_desc = clean_desc

            written = _write_skill_file(
                self.layout.skills_dir,
                skill_id=sid,
                label=eff_label,
                description=eff_desc,
                instruction=inst,
            )
            # Clean up any sibling file in writable skills_dir that belongs to this exact skill_id
            self._remove_owned_skill_siblings_locked(sid, keep_path=written)

            for entry in self._list_skills_locked():
                if entry["id"] == sid:
                    return entry
            return {
                "id": sid,
                "label": eff_label,
                "description": eff_desc,
                "jinja": f"{{{{ skill('{sid}') }}}}",
                "instruction": inst,
                "builtin": sid in _SKILL_CATALOG_BY_ID,
                "is_modified": False,
                "default_instruction": DEFAULT_TASK_PROMPTS.get(sid, ""),
                "file_path": str(written),
                "writable": True,
            }

    def reset_skill(self, skill_id: str) -> Optional[Dict[str, Any]]:
        sid = str(skill_id or "").strip()
        if sid not in _SKILL_CATALOG_BY_ID:
            return None
        builtin_meta = _SKILL_CATALOG_BY_ID[sid]
        with self._lock:
            written = _write_skill_file(
                self.layout.skills_dir,
                skill_id=sid,
                label=builtin_meta["label"],
                description=builtin_meta["description"],
                instruction=DEFAULT_TASK_PROMPTS[sid],
            )
            self._remove_owned_skill_siblings_locked(sid, keep_path=written)
            for entry in self._list_skills_locked():
                if entry["id"] == sid:
                    return entry
            return None

    def delete_skill(self, skill_id: str) -> bool:
        sid = str(skill_id or "").strip()
        if sid in _SKILL_CATALOG_BY_ID:
            raise ValueError(f"内置 Skill '{sid}' 不允许删除，请使用重置默认。")
        if not sid:
            return False
        sid = _validate_skill_id(sid)
        with self._lock:
            deleted = self._remove_owned_skill_siblings_locked(sid)
            # Clean any legacy in-memory entries as well
            llm = self._config.get("llm")
            if isinstance(llm, dict):
                if isinstance(llm.get("task_prompts"), dict) and sid in llm["task_prompts"]:
                    llm["task_prompts"].pop(sid, None)
                    deleted = True
                if isinstance(llm.get("skill_meta"), dict) and sid in llm["skill_meta"]:
                    llm["skill_meta"].pop(sid, None)
                    deleted = True
            return deleted

    # --- Per-Role MCP Whitelist Credentials ---

    def authenticate_mcp_token(self, token: str) -> Optional[Dict[str, Any]]:
        parsed = parse_mcp_role_token(token)
        if not parsed:
            return None
        role_id, secret = parsed
        with self._lock:
            roles = self._config.get("external_access", {}).get("mcp_roles", [])
            for role in roles:
                if not isinstance(role, dict):
                    continue
                if role.get("id") != role_id:
                    continue
                if not role.get("enabled", True):
                    return None
                stored_secret = str(role.get("secret") or "").strip()
                if not stored_secret:
                    return None
                if hmac.compare_digest(stored_secret, secret):
                    out = copy.deepcopy(role)
                    out.pop("token", None)
                    return out
                return None
        return None

    def list_mcp_roles(self) -> List[Dict[str, Any]]:
        with self._lock:
            roles = self._config.get("external_access", {}).get("mcp_roles", [])
            out: List[Dict[str, Any]] = []
            for r in roles:
                if not isinstance(r, dict):
                    continue
                item = copy.deepcopy(r)
                item["token"] = format_mcp_role_token(item["id"], item["secret"])
                out.append(item)
            return out

    def create_mcp_role(
        self,
        *,
        name: str,
        role_id: str = "",
        allow_remote: bool = False,
        allow_read_post: bool = True,
        allow_map: bool = True,
        allow_run: bool = False,
        enabled: bool = True,
        description: str = "",
    ) -> Dict[str, Any]:
        with self._lock:
            candidate = copy.deepcopy(self._config)
            ext = candidate.setdefault("external_access", {})
            roles = ext.setdefault("mcp_roles", [])
            existing_ids = {str(r.get("id") or "").strip().lower() for r in roles if isinstance(r, dict)}

            raw_rid = str(role_id or "").strip().lower()
            raw_name = str(name or "").strip()
            if not raw_rid and not raw_name:
                raise ValueError("MCP 角色名称或 role_id 不能为空")

            if raw_rid:
                if not _MCP_ROLE_ID_RE.match(raw_rid):
                    raise ValueError("role_id 必须匹配 ^[a-z0-9][a-z0-9_-]{0,47}$")
                if raw_rid in existing_ids:
                    raise ValueError(f"MCP role_id '{raw_rid}' 已存在")
                rid = raw_rid
            else:
                slug = re.sub(r"[^a-z0-9_-]+", "-", raw_name.lower()).strip("-_")
                slug = re.sub(r"-{2,}", "-", slug)[:40].strip("-_")
                if not slug or not slug[0].isalnum():
                    slug = f"mcp-{secrets.token_hex(4)}"
                rid = slug
                suffix = 2
                while rid in existing_ids:
                    tag = f"-{suffix}"
                    rid = f"{slug[: 48 - len(tag)]}{tag}"
                    suffix += 1

            secret = secrets.token_urlsafe(24)
            entry: Dict[str, Any] = {
                "id": rid,
                "name": raw_name or rid,
                "secret": secret,
                "enabled": _require_bool(enabled, "enabled"),
                "allow_remote": _require_bool(allow_remote, "allow_remote"),
                "allow_read_post": _require_bool(allow_read_post, "allow_read_post"),
                "allow_map": _require_bool(allow_map, "allow_map"),
                "allow_run": _require_bool(allow_run, "allow_run"),
                "description": str(description or "").strip(),
                "created_at": round(time.time(), 3),
            }
            roles.append(entry)
            self._save_locked(candidate)
            out = copy.deepcopy(entry)
            out["token"] = format_mcp_role_token(rid, secret)
            return out

    def update_mcp_role(self, role_id: str, patch: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        rid = str(role_id or "").strip().lower()
        if not rid or not isinstance(patch, dict):
            return None
        with self._lock:
            candidate = copy.deepcopy(self._config)
            roles = candidate["external_access"]["mcp_roles"]
            for role in roles:
                if not isinstance(role, dict) or role.get("id") != rid:
                    continue
                if "name" in patch:
                    val = str(patch.get("name") or "").strip()
                    if val:
                        role["name"] = val
                if "enabled" in patch:
                    role["enabled"] = _require_bool(patch["enabled"], "enabled")
                if "allow_remote" in patch:
                    role["allow_remote"] = _require_bool(patch["allow_remote"], "allow_remote")
                if "allow_read_post" in patch:
                    role["allow_read_post"] = _require_bool(patch["allow_read_post"], "allow_read_post")
                if "allow_map" in patch:
                    role["allow_map"] = _require_bool(patch["allow_map"], "allow_map")
                if "allow_run" in patch:
                    role["allow_run"] = _require_bool(patch["allow_run"], "allow_run")
                if "description" in patch:
                    role["description"] = str(patch.get("description") or "").strip()
                self._save_locked(candidate)
                out = copy.deepcopy(role)
                out["token"] = format_mcp_role_token(role["id"], role["secret"])
                return out
        return None

    def rotate_mcp_role_secret(self, role_id: str) -> Optional[Dict[str, Any]]:
        rid = str(role_id or "").strip().lower()
        if not rid:
            return None
        with self._lock:
            candidate = copy.deepcopy(self._config)
            roles = candidate["external_access"]["mcp_roles"]
            for role in roles:
                if not isinstance(role, dict) or role.get("id") != rid:
                    continue
                role["secret"] = secrets.token_urlsafe(24)
                self._save_locked(candidate)
                out = copy.deepcopy(role)
                out["token"] = format_mcp_role_token(role["id"], role["secret"])
                return out
        return None

    def delete_mcp_role(self, role_id: str) -> bool:
        rid = str(role_id or "").strip().lower()
        if not rid:
            return False
        with self._lock:
            candidate = copy.deepcopy(self._config)
            ext = candidate["external_access"]
            roles = ext.get("mcp_roles", [])
            next_roles = [r for r in roles if not (isinstance(r, dict) and r.get("id") == rid)]
            if len(next_roles) == len(roles):
                return False
            ext["mcp_roles"] = next_roles
            self._save_locked(candidate)
            return True

    def get_custom_processors_dir(self) -> Path:
        return self.layout.processors_dir

    def get_directories_summary(self) -> Dict[str, Any]:
        return self.layout.to_dict()

    def get_skill_dirs(self) -> List[Path]:
        with self._lock:
            return self._skill_dirs_locked()

    def get_rule_dirs(self) -> List[Path]:
        cfg = self.get()["paths"]
        candidates: List[Path] = [self.layout.rules_dir]
        for extra in cfg.get("extra_rule_dirs", []):
            if str(extra).strip():
                candidates.append(Path(extra))
        return self._dedup_existing_dirs(candidates)

    def get_prompt_dirs(self) -> List[Path]:
        cfg = self.get()["paths"]
        candidates: List[Path] = [self.layout.prompts_dir]
        for extra in cfg.get("extra_prompt_dirs", []):
            if str(extra).strip():
                candidates.append(Path(extra))
        return self._dedup_existing_dirs(candidates)

    # --- Unified Asset Directory Discovery ---

    def _dedup_existing_dirs(self, candidates: List[Path]) -> List[Path]:
        seen = set()
        out: List[Path] = []
        for p in candidates:
            try:
                resolved = p.expanduser().resolve()
            except Exception:
                continue
            key = str(resolved).casefold()
            if key not in seen and resolved.is_dir():
                seen.add(key)
                out.append(resolved)
        return out

    def get_tagger_dirs(self) -> List[Path]:
        cfg = self.get()["paths"]
        candidates: List[Path] = [self.layout.tagger_models_dir]
        if self.layout.is_default_plugin_layout or cfg.get("auto_discover_comfy_assets", True):
            candidates.append(TAGGER_MODELS_DIR)
            candidates.append(LEGACY_MODELS_DIR / "tagger")
        for extra in cfg.get("extra_tagger_dirs", []):
            if str(extra).strip():
                candidates.append(Path(extra))
        if cfg.get("auto_discover_comfy_assets", True) and self.comfy_root:
            candidates.extend([
                self.comfy_root / "custom_nodes" / "wd14_batch_tagger" / "models",
                self.comfy_root / "custom_nodes" / "comfyui-wd14-tagger" / "models",
                self.comfy_root / "models" / "taggers",
                self.comfy_root / "models" / "wd14_tagger",
            ])
        return self._dedup_existing_dirs(candidates)

    def get_llm_dirs(self) -> List[Path]:
        cfg = self.get()["paths"]
        candidates: List[Path] = [self.layout.llm_models_dir]
        if self.layout.is_default_plugin_layout or cfg.get("auto_discover_comfy_assets", True):
            candidates.append(LLM_MODELS_DIR)
            candidates.append(LEGACY_MODELS_DIR / "llm")
        for extra in cfg.get("extra_llm_dirs", []):
            if str(extra).strip():
                candidates.append(Path(extra))
        if cfg.get("auto_discover_comfy_assets", True) and self.comfy_root:
            candidates.extend([
                self.comfy_root / "models" / "LLM",
                self.comfy_root / "models" / "llm",
                self.comfy_root / "models" / "gguf",
            ])
        if cfg.get("auto_discover_lmstudio", True):
            candidates.append(Path.home() / ".lmstudio" / "models")
        return self._dedup_existing_dirs(candidates)

    def get_wildcard_dirs(self) -> List[Path]:
        cfg = self.get()["paths"]
        candidates: List[Path] = [self.layout.wildcards_dir]
        if self.layout.is_default_plugin_layout or cfg.get("auto_discover_comfy_assets", True):
            candidates.append(WILDCARDS_DIR)
        if self.layout.is_default_plugin_layout and not is_legacy_layout_migrated(self.layout):
            candidates.append(LEGACY_DATA_DIR / "wildcards")
        for extra in cfg.get("extra_wildcard_dirs", []):
            if str(extra).strip():
                candidates.append(Path(extra))
        if cfg.get("auto_discover_comfy_assets", True) and self.comfy_root:
            candidates.extend([
                self.comfy_root / "wildcards",
                self.comfy_root / "custom_nodes" / "comfyui-impact-pack" / "wildcards",
                self.comfy_root / "custom_nodes" / "comfyui-impact-pack" / "custom_wildcards",
                self.comfy_root / "custom_nodes" / "comfyui_prompt_wildcards" / "wildcards",
            ])
        return self._dedup_existing_dirs(candidates)

    def get_tag_csv_sources(self) -> Dict[str, List[Path]]:
        """Discover main tag CSV files and translation CSV files."""
        cfg = self.get()["paths"]
        main_files: List[Path] = []
        trans_files: List[Path] = []

        def _pick_latest_dated_csv(cands: List[Path]) -> Optional[Path]:
            filtered = [p for p in cands if p.is_file() and "unrefined" not in p.name.casefold()]
            if not filtered:
                return None
            date_re = re.compile(r"(\d{4}-\d{2}-\d{2})")

            def _key(p: Path):
                m = date_re.search(p.name)
                try:
                    size = p.stat().st_size
                except OSError:
                    size = 0
                return (
                    m.group(1) if m else "0000-00-00",
                    1 if "spc" in p.name.casefold() else 0,
                    size,
                    p.name.casefold(),
                )

            filtered.sort(key=_key)
            return filtered[-1]

        def _iter_repo_csvs(repo_dir: Path) -> List[Path]:
            if not repo_dir.is_dir():
                return []
            out: List[Path] = []
            for p in repo_dir.rglob("*.csv"):
                if any(part == ".git" for part in p.parts):
                    continue
                if p.is_file():
                    out.append(p)
            out.sort(key=lambda p: p.as_posix().casefold())
            return out

        rich_files: List[Path] = []
        wiki_files: List[Path] = []

        def _classify_append(csv_file: Path):
            kind = sniff_tag_csv_kind(csv_file)
            if kind == "wiki":
                wiki_files.append(csv_file)
            elif kind == "rich":
                rich_files.append(csv_file)
            elif kind == "translations":
                trans_files.append(csv_file)
            else:
                main_files.append(csv_file)

        def _scan_repos_dir(repos_dir: Path):
            if not repos_dir.is_dir():
                return
            # 1) dbr-e621-lists-archive: prefer standard merged dir, fallback to any main CSV in repo if renamed/moved
            dbr_root = repos_dir / "dbr-e621-lists-archive"
            if dbr_root.is_dir():
                merged_dir = dbr_root / "tag-lists" / "danbooru_e621_merged"
                cands = list(merged_dir.glob("*.csv")) if merged_dir.is_dir() else []
                if not cands:
                    cands = [p for p in _iter_repo_csvs(dbr_root) if sniff_tag_csv_kind(p) == "main"]
                latest_dbr = _pick_latest_dated_csv(cands)
                if latest_dbr is not None:
                    main_files.append(latest_dbr)
            # 2) amenorira/danbooru-tags-data-zh: sniff all CSVs recursively (resilient to renames / dir moves)
            zh_repo = repos_dir / "danbooru-tags-data-zh"
            if zh_repo.is_dir():
                for csv_file in _iter_repo_csvs(zh_repo):
                    kind = sniff_tag_csv_kind(csv_file)
                    if kind == "rich":
                        rich_files.append(csv_file)
                    elif kind == "translations":
                        trans_files.append(csv_file)
            # 3) datasets_danbooru_tag_wiki: sniff Wiki-schema CSVs only (auto-skips older NoobAIXL main CSV)
            wiki_repo = repos_dir / "datasets_danbooru_tag_wiki"
            if wiki_repo.is_dir():
                for csv_file in _iter_repo_csvs(wiki_repo):
                    if sniff_tag_csv_kind(csv_file) == "wiki":
                        wiki_files.append(csv_file)

        def _scan_dir(folder: Path):
            if not folder.is_dir():
                return
            for csv_file in sorted(folder.glob("*.csv"), key=lambda p: p.name.casefold()):
                # `custom_tags.csv` is managed as the dedicated user overlay layer in TagDictionary
                if csv_file.name.casefold() == "custom_tags.csv":
                    continue
                _classify_append(csv_file)
            _scan_repos_dir(folder / "repos")

        _scan_dir(self.layout.tags_dir)
        if self.layout.tags_dir != TAGS_DIR and cfg.get("auto_discover_comfy_assets", True):
            _scan_dir(TAGS_DIR)
        if self.layout.is_default_plugin_layout and not is_legacy_layout_migrated(self.layout) and (LEGACY_DATA_DIR / "tags").is_dir():
            _scan_dir(LEGACY_DATA_DIR / "tags")

        for extra in cfg.get("extra_tag_csv_dirs", []):
            if str(extra).strip():
                p = Path(extra).expanduser()
                if p.is_file() and p.suffix.lower() == ".csv":
                    _classify_append(p)
                elif p.is_dir():
                    _scan_dir(p)

        if cfg.get("auto_discover_comfy_assets", True) and self.comfy_root:
            cn = self.comfy_root / "custom_nodes"
            # Known high-quality local tag dictionaries
            known_main = [
                cn / "comfy-ex-tagcomplete" / "tags" / "danbooru_e621_merged.csv",
                cn / "comfy-ex-tagcomplete" / "tags" / "danbooru.csv",
                cn / "ComfyUI_Mira" / "json" / "wai_characters.csv",
                cn / "wd14_batch_tagger" / "models" / "wd-eva02-tagger-2026-canary.csv",
            ]
            known_trans = [
                cn / "weilin-comfyui-prompt-all-in-one" / "local_complete_tags" / "danbooru-0-zh.csv",
                cn / ".disabled" / "weilin-comfyui-prompt-all-in-one" / "local_complete_tags" / "danbooru-0-zh.csv",
                cn / "comfy-ex-tagcomplete" / "translate" / "zh_danbooru.csv",
                cn / "comfy-ex-tagcomplete" / "translate" / "danbooru-0-zh.csv",
            ]
            for f in known_main:
                if f.is_file():
                    main_files.append(f)
            for f in known_trans:
                if f.is_file():
                    trans_files.append(f)

        # Deduplicate preserving priority order
        def _dedup_files(files: List[Path]) -> List[Path]:
            seen = set()
            res: List[Path] = []
            for f in files:
                try:
                    rf = f.resolve()
                except Exception:
                    continue
                k = str(rf).casefold()
                if k not in seen and rf.is_file():
                    seen.add(k)
                    res.append(rf)
            return res

        return {
            "main": _dedup_files(main_files),
            "translations": _dedup_files(trans_files),
            "rich": _dedup_files(rich_files),
            "wiki": _dedup_files(wiki_files),
        }

    def discover_tagger_models(self) -> List[Dict[str, Any]]:
        """Discover local WD14 (.onnx / .safetensors) models paired with matching .csv."""
        found: List[Dict[str, Any]] = []
        seen_names = set()
        for root in self.get_tagger_dirs():
            for model_path in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
                if not model_path.is_file():
                    continue
                if model_path.suffix.lower() not in (".onnx", ".safetensors"):
                    continue
                csv_path = model_path.with_suffix(".csv")
                if not csv_path.is_file():
                    continue
                name = model_path.name
                if name.casefold() in seen_names:
                    continue
                seen_names.add(name.casefold())
                found.append({
                    "name": name,
                    "path": str(model_path),
                    "csv_path": str(csv_path),
                    "backend": "torch" if model_path.suffix.lower() == ".safetensors" else "onnx",
                    "size_mb": round(model_path.stat().st_size / (1024 * 1024), 1),
                    "source_dir": str(root),
                })
        # Prefer canary/eva02 first if available
        found.sort(key=lambda m: (0 if "canary" in m["name"].lower() else 1, m["name"].casefold()))
        return found

    @staticmethod
    def _find_llama_server_in_dir(root: Path) -> Optional[Path]:
        if not root.is_dir():
            return None
        names = ("llama-server.exe", "llama-server", "llama-server.cmd", "llama-server.bat") if os.name == "nt" else ("llama-server",)
        for name in names:
            cand = root / name
            if cand.is_file():
                return cand
        try:
            subdirs = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda p: p.name.casefold())
        except OSError:
            return None
        for sub in subdirs:
            for name in names:
                cand = sub / name
                if cand.is_file():
                    return cand
        return None

    def resolve_llama_server_binary(self) -> Tuple[str, str]:
        """Resolve official `llama-server` executable path and return `(resolved_path, source)`."""
        cfg = self.get()
        configured = str((cfg.get("paths") or {}).get("llama_server_path") or "").strip()
        if configured:
            p = Path(configured)
            if p.is_file():
                return str(p.resolve()), "config"
            found = self._find_llama_server_in_dir(p)
            if found is not None:
                return str(found.resolve()), "config"
            raise FileNotFoundError(f"配置的 llama-server 路径无效或未找到可执行程序: {configured}")

        env_raw = str(os.environ.get("XCN_LLAMA_SERVER_PATH") or "").strip()
        if env_raw:
            p = Path(env_raw)
            if p.is_file():
                return str(p.resolve()), "env"
            found = self._find_llama_server_in_dir(p)
            if found is not None:
                return str(found.resolve()), "env"
            raise FileNotFoundError(f"环境变量 XCN_LLAMA_SERVER_PATH 无效: {env_raw}")

        found = self._find_llama_server_in_dir(self.layout.llama_cpp_bin_dir)
        if found is not None:
            return str(found.resolve()), "plugin_bin"

        for bin_name in (("llama-server.exe", "llama-server") if os.name == "nt" else ("llama-server",)):
            which_path = shutil.which(bin_name)
            if which_path and Path(which_path).is_file():
                return str(Path(which_path).resolve()), "path"

        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        raise FileNotFoundError(
            f"未检测到 {exe_name}。首次使用本地 GGUF 模型时将自动下载安装至 {self.layout.llama_cpp_bin_dir}，"
            "也可在「角色设置 → 运行设置」点击立即安装或指定已有路径。"
        )

    def get_llama_server_status(self) -> Dict[str, Any]:
        from .llama_server_installer import read_installed_manifest

        bin_dir = str(self.layout.llama_cpp_bin_dir)
        manifest = read_installed_manifest(self.layout.llama_cpp_bin_dir)
        try:
            resolved, source = self.resolve_llama_server_binary()
            devices = list(manifest.get("devices") or []) if source == "plugin_bin" else []
            backend_raw = str(manifest.get("backend") or "") if source == "plugin_bin" else ""
            needs_gpu_repair = bool(source == "plugin_bin" and backend_raw.lower().startswith("cuda") and not devices)
            return {
                "found": True,
                "path": resolved,
                "source": source,
                "bin_dir": bin_dir,
                "tag": str(manifest.get("tag") or "") if source == "plugin_bin" else "",
                "backend": str(manifest.get("backend_label") or backend_raw) if source == "plugin_bin" else "",
                "version": str(manifest.get("version") or "") if source == "plugin_bin" else "",
                "devices": devices,
                "needs_gpu_repair": needs_gpu_repair,
                "auto_install": os.environ.get("XCN_LLAMA_SERVER_AUTO_INSTALL", "1") != "0",
                "error": "",
            }
        except FileNotFoundError as exc:
            return {
                "found": False,
                "path": "",
                "source": "missing",
                "bin_dir": bin_dir,
                "tag": "",
                "backend": "",
                "version": "",
                "devices": [],
                "needs_gpu_repair": False,
                "auto_install": os.environ.get("XCN_LLAMA_SERVER_AUTO_INSTALL", "1") != "0",
                "error": str(exc),
            }

    @staticmethod
    def find_mmproj(model: Path) -> str:
        """Avoid pairing an unrelated vision encoder just because it sorts first."""
        candidates = [p for p in model.parent.glob("*.gguf") if p.is_file() and "mmproj" in p.name.casefold()]
        if len(candidates) > 1:
            def tokens(file):
                return set(re.findall(r"[a-z][a-z0-9]+", file.stem.casefold())) - {
                    "mmproj", "model", "gguf", "bf16", "f32", "f16", "fp16", "fp32"
                }
            hint = tokens(model)
            scores = {p: len(hint & tokens(p)) for p in candidates}
            best = max(scores.values())
            candidates = [p for p in candidates if best and scores[p] == best]
        return str(candidates[0].resolve()) if len(candidates) == 1 else ""

    def discover_llm_models(self) -> List[Dict[str, Any]]:
        """Discover local GGUF files and HuggingFace model directories."""
        found: List[Dict[str, Any]] = []
        seen_paths = set()
        for root in self.get_llm_dirs():
            # 1) Recursive scan for GGUF files (skip mmproj & embedding models, auto-pair sibling mmproj)
            for gguf in sorted(root.rglob("*.gguf"), key=lambda p: p.name.casefold()):
                if not gguf.is_file():
                    continue
                low = gguf.name.casefold()
                if "mmproj" in low:
                    continue
                is_embed = any(k in low for k in ("embed", "bge-m3", "bge_", "rerank"))
                key = str(gguf.resolve()).casefold()
                if key in seen_paths:
                    continue
                seen_paths.add(key)

                # Pair sibling mmproj file in the same directory for local VLM support
                mmproj_path = self.find_mmproj(gguf) if not is_embed else ""
                quant = ""
                for token in re.findall(r"(?:IQ\d+_[A-Z0-9]+|Q\d+_[A-Z0-9_]+|BF16|FP16|F16|F32)", gguf.stem, re.IGNORECASE):
                    quant = token.upper()
                found.append({
                    "name": gguf.name,
                    "rel_name": str(gguf.relative_to(root)),
                    "path": str(gguf.resolve()),
                    "mmproj_path": mmproj_path,
                    "supports_vision": bool(mmproj_path),
                    "format": "gguf",
                    "quant": quant,
                    "is_embedding": is_embed,
                    "size_gb": round(gguf.stat().st_size / (1024 ** 3), 2),
                    "source_dir": str(root),
                })

            # 2) Direct child directories with config.json (HuggingFace transformers models)
            for child in sorted(root.iterdir(), key=lambda p: p.name.casefold()):
                if not child.is_dir():
                    continue
                if (child / "config.json").is_file() and (
                    any(child.glob("*.safetensors")) or any(child.glob("*.bin"))
                ):
                    key = str(child.resolve()).casefold()
                    if key in seen_paths:
                        continue
                    seen_paths.add(key)
                    total_bytes = sum(f.stat().st_size for f in child.glob("*.safetensors")) + sum(
                        f.stat().st_size for f in child.glob("*.bin")
                    )
                    found.append({
                        "name": child.name,
                        "rel_name": child.name,
                        "path": str(child.resolve()),
                        "format": "transformers",
                        "is_embedding": False,
                        "size_gb": round(total_bytes / (1024 ** 3), 2),
                        "source_dir": str(root),
                    })

        # Sort usable chat/prompt models before embedding models, prefer abliterated/qwen/sakiko
        def _rank(item: Dict[str, Any]):
            low = item["name"].casefold()
            embed_pen = 1 if item.get("is_embedding") else 0
            pref = 0 if any(k in low for k in ("abliterated", "sakiko", "qwopus", "qwen")) else 1
            return (embed_pen, pref, item["name"].casefold())

        found.sort(key=_rank)
        return found


_default_config_manager: Optional[ConfigManager] = None


def get_config_manager() -> ConfigManager:
    global _default_config_manager
    if _default_config_manager is None:
        _default_config_manager = ConfigManager()
    return _default_config_manager
