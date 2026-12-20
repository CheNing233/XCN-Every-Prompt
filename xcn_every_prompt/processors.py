"""Unified Process layer contracts (ProcessorSpec, ProcessInput, ProcessOutput) and BaseProcessor hierarchy."""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import re
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Set, Tuple

from .config import ConfigManager, get_config_manager, normalize_llm_provider
from .prompt_ops import (
    apply_rules,
    extract_tag_core,
    split_top_level_tags,
    strip_thinking_tags,
)

BadgeProtocol = Literal["LOCAL", "GGUF", "TORCH", "API", "FN", "ACP", "MCP", "ECHO"]
InputRequirement = Literal["required", "optional", "none"]
ImageCardinality = Literal["merge_all", "take_first", "take_last", "strict_one"]
ContextPolicy = Literal["multi_turn", "single_turn", "optional"]
InvocationMode = Literal["active", "passive"]
OutputModality = Literal["text", "image", "video"]

_LABEL_PREFIX_RE = re.compile(
    r"^(?:tags?|prompts?|output|result|caption|danbooru(?:\s+tags?)?)\s*[:：]\s*",
    re.IGNORECASE,
)
_PROSE_LEAD_RE = re.compile(
    r"^(?:here\s+(?:are|is)\b|based\s+on\b|this\s+(?:image|scene|prompt)\b|the\s+(?:image|girl|character)\b|she\s+|he\s+|they\s+)",
    re.IGNORECASE,
)
_RULE_FN_RE = re.compile(r"^fn:rule_(\d+)$")

_VALID_BADGE_PROTOCOLS = ("LOCAL", "GGUF", "TORCH", "API", "FN", "ACP", "MCP", "ECHO")
_VALID_INPUT_REQUIREMENTS = ("required", "optional", "none")
_VALID_IMAGE_CARDINALITIES = ("merge_all", "take_first", "take_last", "strict_one")
_VALID_CONTEXT_POLICIES = ("multi_turn", "single_turn", "optional")
_VALID_INVOCATION_MODES = ("active", "passive")
_VALID_OUTPUT_MODALITIES = ("text", "image", "video")

_WD14_ROLE_OVERRIDE_KEYS = (
    "model",
    "general_threshold",
    "character_threshold",
    "meta_threshold",
    "rating_threshold",
    "replace_underscore",
    "escape_brackets",
    "use_gpu",
    "auto_unload",
    "exclude_tags",
    "sort_by_score",
)


def _normalize_image_cardinality(value: Any, default: ImageCardinality = "merge_all") -> ImageCardinality:
    s = str(value or "").strip()
    if s in _VALID_IMAGE_CARDINALITIES:
        return s  # type: ignore[return-value]
    return default


def _normalize_context_policy(value: Any, default: ContextPolicy = "multi_turn") -> ContextPolicy:
    s = str(value or "").strip()
    if s in _VALID_CONTEXT_POLICIES:
        return s  # type: ignore[return-value]
    return default


def _serialize_spec(spec: ProcessorSpec) -> Dict[str, Any]:
    return {
        "id": spec.id,
        "display_name": spec.display_name,
        "badge_protocol": spec.badge_protocol,
        "text_input": spec.text_input,
        "image_input": spec.image_input,
        "image_cardinality": spec.image_cardinality,
        "context_policy": spec.context_policy,
        "invocation": spec.invocation,
        "replayable": spec.replayable,
        "output_modalities": list(spec.output_modalities),
    }


def _get_custom_processors_dir(cfg_mgr: ConfigManager) -> Path:
    getter = getattr(cfg_mgr, "get_custom_processors_dir", None)
    if callable(getter):
        return Path(getter())
    return Path(cfg_mgr.resources_dir) / "processors"


def _get_disabled_fn_ids(cfg_mgr: ConfigManager) -> Set[str]:
    cfg = cfg_mgr.get()
    raw = (cfg.get("roles") or {}).get("disabled_fn_ids") or []
    return {str(item).strip() for item in raw if str(item).strip()}


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class ProcessorSpec:
    id: str
    display_name: str
    badge_protocol: BadgeProtocol
    text_input: InputRequirement
    image_input: InputRequirement
    image_cardinality: ImageCardinality
    context_policy: ContextPolicy
    invocation: InvocationMode
    replayable: bool
    output_modalities: Tuple[OutputModality, ...]


@dataclass
class ProcessInput:
    session_id: str = "default"
    rendered_text: str = ""
    full_rendered_text: str = ""
    raw_text: str = ""
    skill_instruction: str = ""
    resolved_skills: List[Dict[str, str]] = field(default_factory=list)
    image_paths: List[Path] = field(default_factory=list)
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    history_messages: List[Dict[str, str]] = field(default_factory=list)
    context_seqs: List[int] = field(default_factory=list)
    seed: int = 0
    composer_state: Dict[str, Any] = field(default_factory=dict)
    input_binding: Optional[Dict[str, Any]] = None
    extra_notice: str = ""
    llm_task: str = "auto"
    on_stream: Optional[Callable[[Dict[str, Any]], None]] = None
    cancel_event: Optional[threading.Event] = None
    evict_after: bool = False


@dataclass
class ProcessOutput:
    text: str = ""
    attachments: List[Dict[str, Any]] = field(default_factory=list)
    model_used: str = ""
    used_vision: bool = False
    notice: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)


class BaseProcessor(ABC):
    """Abstract base class for all Process-layer actors."""

    spec: ProcessorSpec

    def _origin(self) -> str:
        proto = self.spec.badge_protocol
        if self.spec.id in ("direct", "template", "speak_only"):
            return "user"
        if proto == "MCP":
            return "mcp"
        if proto == "API":
            return "api"
        if proto == "ACP":
            return "acp"
        return "local"

    def to_actor_dict(self) -> Dict[str, Any]:
        return {
            "id": self.spec.id,
            "name": self.spec.display_name,
            "origin": self._origin(),
            "protocol": self.spec.badge_protocol,
        }

    def is_local_heavy(self) -> bool:
        return False

    @abstractmethod
    def run(self, inp: ProcessInput) -> ProcessOutput:
        raise NotImplementedError


class SpeakOnlyProcessor(BaseProcessor):
    """Speak-only mode: Render output lands directly as a user message without a duplicate agent bubble."""

    def __init__(self, engine_id: str = "direct") -> None:
        self.spec = ProcessorSpec(
            id=engine_id,
            display_name="仅发言",
            badge_protocol="LOCAL",
            text_input="optional",
            image_input="optional",
            image_cardinality="merge_all",
            context_policy="single_turn",
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        )

    def run(self, inp: ProcessInput) -> ProcessOutput:
        text = (inp.full_rendered_text or inp.rendered_text or "").strip()
        model_used = "template" if self.spec.id == "template" else self.spec.id
        return ProcessOutput(text=text, attachments=list(inp.attachments), model_used=model_used)


def _extract_tags_fn(raw_text: str) -> str:
    cleaned = strip_thinking_tags(raw_text or "")
    if not cleaned:
        return ""
    lines = cleaned.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    collected: List[str] = []
    seen = set()

    for line in lines:
        s = line.strip()
        if not s:
            continue
        # Strip markdown bullet / list prefixes
        s = re.sub(r"^[-*•]\s+", "", s).strip()
        s = _LABEL_PREFIX_RE.sub("", s).strip()
        if not s:
            continue
        # Skip standalone colon header lines like "Here are the tags:"
        if s.endswith((":", "：")) and "," not in s:
            continue
        # Skip pure natural-language prose lines without tag indicators
        if (
            "," not in s
            and not s.startswith("@")
            and "(" not in s
            and "_" not in s
            and (_PROSE_LEAD_RE.match(s) or (len(s.split()) >= 6 and s.endswith((".", "!", "?", "。", "！", "？"))))
        ):
            continue

        tokens = split_top_level_tags(s)
        for tok in tokens:
            t = tok.strip()
            if not t:
                continue
            t = _LABEL_PREFIX_RE.sub("", t).strip()
            if not t:
                continue
            # Strip trailing sentence period from last tag on a line, unless ellipsis
            if t.endswith(".") and not t.endswith("..") and not t.endswith(")"):
                t = t[:-1].strip()
            if not t:
                continue
            # Skip inline prose clauses inside mixed output
            words = t.split()
            if (
                len(words) >= 6
                and not t.startswith(("@", "[", "("))
                and "_" not in t
                and ":" not in t
                and (_PROSE_LEAD_RE.match(t) or t.endswith((".", "!", "?")))
            ):
                continue

            _pw, core, _sw = extract_tag_core(t)
            canon = re.sub(r"[\s_]+", " ", core.replace("\\(", "(").replace("\\)", ")")).strip().lower()
            if not canon or canon in seen:
                continue
            seen.add(canon)
            collected.append(t)

    return ", ".join(collected)


class FnProcessor(BaseProcessor):
    """Pure 0ms / 0-VRAM functional IO processors (`fn:tag_cleanup`, `fn:extract_tags`, `fn:rule_<id>`)."""

    BUILTIN_SPECS: Dict[str, ProcessorSpec] = {
        "fn:tag_cleanup": ProcessorSpec(
            id="fn:tag_cleanup",
            display_name="标签清洗去重",
            badge_protocol="FN",
            text_input="required",
            image_input="none",
            image_cardinality="merge_all",
            context_policy="single_turn",
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        ),
        "fn:extract_tags": ProcessorSpec(
            id="fn:extract_tags",
            display_name="提取规范标签",
            badge_protocol="FN",
            text_input="required",
            image_input="none",
            image_cardinality="merge_all",
            context_policy="single_turn",
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        ),
    }

    def __init__(
        self,
        fn_id: str,
        *,
        db: Any = None,
        rule_set: Optional[Dict[str, Any]] = None,
    ) -> None:
        raw_id = str(fn_id or "").strip()
        norm_id = raw_id if raw_id.startswith("fn:") else f"fn:{raw_id}"
        self._rule_set_id: Optional[int] = None
        self._rule_set: Optional[Dict[str, Any]] = None
        self.db = db

        if norm_id in self.BUILTIN_SPECS:
            self.spec = self.BUILTIN_SPECS[norm_id]
            return

        rule_match = _RULE_FN_RE.match(norm_id)
        if rule_match:
            rule_id = int(rule_match.group(1))
            rs: Optional[Dict[str, Any]] = None
            if isinstance(rule_set, dict) and int(rule_set.get("id", -1)) == rule_id:
                rs = dict(rule_set)
            else:
                if self.db is None:
                    from .database import get_database

                    self.db = get_database()
                rs = self.db.get_rule_set(rule_id)
            if not rs:
                raise ValueError(f"未找到规则集纯函数处理器: {norm_id}")
            self._rule_set_id = int(rs["id"])
            self._rule_set = dict(rs)
            self.spec = ProcessorSpec(
                id=f"fn:rule_{rs['id']}",
                display_name=str(rs.get("name") or f"规则集 #{rs['id']}"),
                badge_protocol="FN",
                text_input="required",
                image_input="none",
                image_cardinality="merge_all",
                context_policy="single_turn",
                invocation="active",
                replayable=True,
                output_modalities=("text",),
            )
            return

        raise ValueError(f"未知的纯函数处理器: {fn_id}")

    def run(self, inp: ProcessInput) -> ProcessOutput:
        src_text = (inp.rendered_text or inp.full_rendered_text or "").strip()
        if not src_text:
            raise ValueError(f"{self.spec.display_name} 需要文本输入。")

        if self._rule_set_id is not None:
            rs = self._rule_set
            if self.db is not None:
                live_rs = self.db.get_rule_set(self._rule_set_id)
                if live_rs is None:
                    raise ValueError(f"规则集 #{self._rule_set_id} 不存在或已被删除。")
                rs = live_rs
            rs = rs or {}
            out_text = apply_rules(
                src_text,
                rs.get("rules") or [],
                deduplicate=bool(rs.get("deduplicate", True)),
                normalize_commas=bool(rs.get("normalize_commas", True)),
            )
            return ProcessOutput(
                text=out_text,
                model_used=self.spec.id,
                notice=inp.extra_notice,
                meta={"fn": self.spec.id, "rule_set_id": self._rule_set_id},
            )

        if self.spec.id == "fn:tag_cleanup":
            state = inp.composer_state or {}
            rules = state.get("rules") if isinstance(state.get("rules"), list) else None
            if rules is None and self.db is not None and state.get("rules_enabled", True):
                rs = None
                rs_id = state.get("rule_set_id")
                if rs_id:
                    try:
                        rs = self.db.get_rule_set(int(rs_id))
                    except (TypeError, ValueError):
                        rs = None
                if rs is None:
                    sets = self.db.list_rule_sets()
                    rs = sets[0] if sets else None
                rules = rs.get("rules", []) if rs else []
            out_text = apply_rules(
                src_text,
                rules or [],
                deduplicate=True,
                normalize_commas=True,
            )
            return ProcessOutput(
                text=out_text,
                model_used=self.spec.id,
                notice=inp.extra_notice,
                meta={"fn": self.spec.id},
            )

        if self.spec.id == "fn:extract_tags":
            out_text = _extract_tags_fn(src_text)
            return ProcessOutput(
                text=out_text,
                model_used=self.spec.id,
                notice=inp.extra_notice,
                meta={"fn": self.spec.id},
            )

        raise ValueError(f"未实现的纯函数处理器: {self.spec.id}")


class CustomPythonFnProcessor(BaseProcessor):
    """Adapter wrapping a local Python script's PROCESSOR_SPEC + run(inp) contract."""

    def __init__(
        self,
        spec: ProcessorSpec,
        run_fn: Callable[[ProcessInput], Any],
        *,
        source_path: Optional[Path] = None,
        description: str = "",
    ) -> None:
        self.spec = spec
        self._run_fn = run_fn
        self.source_path = source_path
        self.description = description

    def run(self, inp: ProcessInput) -> ProcessOutput:
        if self.spec.text_input == "required":
            src_text = (inp.rendered_text or inp.full_rendered_text or "").strip()
            if not src_text:
                raise ValueError(f"{self.spec.display_name} 需要文本输入。")
        res = self._run_fn(inp)
        if isinstance(res, ProcessOutput):
            if not res.model_used:
                res.model_used = self.spec.id
            if inp.extra_notice:
                if not res.notice:
                    res.notice = inp.extra_notice
                elif inp.extra_notice not in res.notice:
                    res.notice = f"{inp.extra_notice}；{res.notice}"
            return res
        if isinstance(res, str):
            return ProcessOutput(
                text=res,
                model_used=self.spec.id,
                notice=inp.extra_notice,
                meta={"fn": self.spec.id},
            )
        raise TypeError(
            f"自定义处理器 {self.spec.id} 的 run(inp) 必须返回 ProcessOutput 或 str，实际返回 {type(res).__name__}"
        )


_CUSTOM_PROC_LOCK = threading.RLock()
# Keyed by (str(resolved_path), stat.st_mtime_ns) -> (stat.st_size, module_name, record)
_CUSTOM_PROC_CACHE: Dict[Tuple[str, int], Tuple[int, str, Dict[str, Any]]] = {}


def _normalize_custom_fn_id(raw_id: Any, default_id: str) -> str:
    s = str(raw_id or "").strip()
    if not s:
        norm = default_id
    elif s.startswith("fn:"):
        norm = s if len(s) > 3 else default_id
    else:
        norm = f"fn:{s}"
    if norm in FnProcessor.BUILTIN_SPECS or _RULE_FN_RE.match(norm):
        raise ValueError(f"自定义处理器 ID '{norm}' 与内置或规则集保留 ID 冲突")
    return norm


def _coerce_custom_spec(raw_spec: Any, *, default_id: str) -> ProcessorSpec:
    if isinstance(raw_spec, ProcessorSpec):
        norm_id = _normalize_custom_fn_id(raw_spec.id, default_id)
        if norm_id != raw_spec.id:
            return replace(raw_spec, id=norm_id)
        return raw_spec
    if isinstance(raw_spec, dict):
        norm_id = _normalize_custom_fn_id(raw_spec.get("id"), default_id)
        display_name = str(raw_spec.get("display_name") or raw_spec.get("name") or norm_id).strip() or norm_id
        raw_proto = str(raw_spec.get("badge_protocol") or "FN").strip().upper()
        badge_protocol: BadgeProtocol = raw_proto if raw_proto in _VALID_BADGE_PROTOCOLS else "FN"  # type: ignore[assignment]
        raw_text_in = str(raw_spec.get("text_input") or "required").strip()
        text_input: InputRequirement = raw_text_in if raw_text_in in _VALID_INPUT_REQUIREMENTS else "required"  # type: ignore[assignment]
        raw_img_in = str(raw_spec.get("image_input") or "none").strip()
        image_input: InputRequirement = raw_img_in if raw_img_in in _VALID_INPUT_REQUIREMENTS else "none"  # type: ignore[assignment]
        image_cardinality = _normalize_image_cardinality(raw_spec.get("image_cardinality"), default="merge_all")
        context_policy = _normalize_context_policy(raw_spec.get("context_policy"), default="single_turn")
        raw_inv = str(raw_spec.get("invocation") or "active").strip()
        invocation: InvocationMode = raw_inv if raw_inv in _VALID_INVOCATION_MODES else "active"  # type: ignore[assignment]
        replayable = bool(raw_spec.get("replayable", True))
        raw_mods = raw_spec.get("output_modalities")
        if isinstance(raw_mods, (list, tuple)):
            mods = tuple(m for m in (str(x).strip() for x in raw_mods) if m in _VALID_OUTPUT_MODALITIES)
        else:
            mods = ()
        output_modalities: Tuple[OutputModality, ...] = mods if mods else ("text",)  # type: ignore[assignment]
        return ProcessorSpec(
            id=norm_id,
            display_name=display_name,
            badge_protocol=badge_protocol,
            text_input=text_input,
            image_input=image_input,
            image_cardinality=image_cardinality,
            context_policy=context_policy,
            invocation=invocation,
            replayable=replayable,
            output_modalities=output_modalities,
        )
    raise TypeError(f"PROCESSOR_SPEC 必须为 ProcessorSpec 实例或 dict，实际为 {type(raw_spec).__name__}")


def _load_custom_python_processor_file(
    resolved: Path,
    st_mtime_ns: int,
    st_size: int,
) -> Dict[str, Any]:
    path_str = str(resolved)
    cache_key = (path_str, st_mtime_ns)
    with _CUSTOM_PROC_LOCK:
        cached = _CUSTOM_PROC_CACHE.get(cache_key)
        if cached is not None and cached[0] == st_size:
            return cached[2]

        # Evict stale versions of the same file path from cache and sys.modules
        stale_keys = [k for k in _CUSTOM_PROC_CACHE if k[0] == path_str]
        for sk in stale_keys:
            _, old_mod_name, _ = _CUSTOM_PROC_CACHE.pop(sk)
            sys.modules.pop(old_mod_name, None)

        default_id = f"fn:py_{resolved.stem}"
        mod_name = (
            f"xcn_custom_proc_{hashlib.sha1(path_str.encode('utf-8')).hexdigest()[:12]}"
            f"_{st_mtime_ns}_{st_size}"
        )
        doc = ""
        try:
            spec_obj = importlib.util.spec_from_file_location(mod_name, path_str)
            if spec_obj is None or spec_obj.loader is None:
                raise ImportError(f"无法为 {resolved.name} 创建模块加载器")
            mod = importlib.util.module_from_spec(spec_obj)
            sys.modules[mod_name] = mod
            spec_obj.loader.exec_module(mod)
            doc = str(getattr(mod, "__doc__", "") or "").strip()

            proc_instance: Optional[BaseProcessor] = None
            has_spec = hasattr(mod, "PROCESSOR_SPEC")
            run_fn = getattr(mod, "run", None)
            proc_cls = getattr(mod, "Processor", None)

            if has_spec and callable(run_fn):
                spec = _coerce_custom_spec(getattr(mod, "PROCESSOR_SPEC"), default_id=default_id)
                proc_instance = CustomPythonFnProcessor(
                    spec,
                    run_fn,
                    source_path=resolved,
                    description=doc,
                )
            elif (
                isinstance(proc_cls, type)
                and issubclass(proc_cls, BaseProcessor)
                and proc_cls is not BaseProcessor
            ):
                inst = proc_cls()
                raw_inst_spec = getattr(inst, "spec", None)
                if raw_inst_spec is None:
                    raise ValueError("Processor 子类实例必须设置 spec 属性")
                inst.spec = _coerce_custom_spec(raw_inst_spec, default_id=default_id)
                proc_instance = inst
            elif has_spec:
                raise ValueError("模块定义了 PROCESSOR_SPEC，但缺少可调用的 run(inp) 函数")
            else:
                raise ValueError("模块必须定义 PROCESSOR_SPEC + run(inp)，或定义继承自 BaseProcessor 的 Processor 子类")

            record: Dict[str, Any] = {
                "id": proc_instance.spec.id,
                "filename": resolved.name,
                "path": path_str,
                "status": "ok",
                "error": "",
                "spec": _serialize_spec(proc_instance.spec),
                "description": doc,
                "_processor": proc_instance,
            }
        except Exception as exc:
            sys.modules.pop(mod_name, None)
            record = {
                "id": default_id,
                "filename": resolved.name,
                "path": path_str,
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "spec": None,
                "description": doc,
                "_processor": None,
            }

        _CUSTOM_PROC_CACHE[cache_key] = (st_size, mod_name, record)
        return record


def scan_custom_python_processors(config_manager: Optional[ConfigManager] = None) -> List[Dict[str, Any]]:
    """Read-only scan & cached load of local `resources/processors/*.py` custom pure-function scripts."""
    cfg_mgr = config_manager or get_config_manager()
    proc_dir = _get_custom_processors_dir(cfg_mgr)
    if not proc_dir.is_dir():
        return []

    base_resolved = proc_dir.resolve()
    disabled_set = _get_disabled_fn_ids(cfg_mgr)
    results: List[Dict[str, Any]] = []
    seen_ids: Dict[str, str] = {}

    try:
        candidates = sorted(proc_dir.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return []

    for p in candidates:
        if p.name.startswith(("_", ".")) or p.suffix.lower() != ".py":
            continue
        if not p.is_file():
            continue
        try:
            resolved = p.resolve()
        except OSError:
            continue
        if not _is_relative_to(resolved, base_resolved):
            continue
        try:
            st = resolved.stat()
        except OSError:
            continue

        rec = _load_custom_python_processor_file(resolved, st.st_mtime_ns, st.st_size)
        entry = dict(rec)
        if isinstance(entry.get("spec"), dict):
            entry["spec"] = dict(entry["spec"])

        if entry["status"] == "ok":
            pid = entry["id"]
            if pid in seen_ids:
                entry["status"] = "error"
                entry["error"] = f"自定义处理器 ID '{pid}' 与 {seen_ids[pid]} 冲突"
                entry["spec"] = None
                entry["_processor"] = None
            else:
                seen_ids[pid] = entry["filename"]

        entry["enabled"] = entry["id"] not in disabled_set
        results.append(entry)

    return results


def list_custom_python_processors(config_manager: Optional[ConfigManager] = None) -> List[Dict[str, Any]]:
    """Public JSON-safe metadata list of local custom Python processors (strips internal `_processor`)."""
    out: List[Dict[str, Any]] = []
    for item in scan_custom_python_processors(config_manager):
        pub = {k: v for k, v in item.items() if k != "_processor"}
        if isinstance(pub.get("spec"), dict):
            pub["spec"] = dict(pub["spec"])
        out.append(pub)
    return out


class WD14TaggerProcessor(BaseProcessor):
    """Local WD14 image tagger (`image_input='required'`, `text_input='none'`, managed roles supported)."""

    def __init__(
        self,
        engine_str: str = "tagger",
        *,
        wd14: Any,
        config_manager: ConfigManager,
        role: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.wd14 = wd14
        self.config_manager = config_manager
        self.role_id = ""
        self.role_config: Optional[Dict[str, Any]] = None
        self.explicit_model = ""

        eng = (engine_str or "tagger").strip()
        cardinality: ImageCardinality = "merge_all"
        if eng.startswith("tagger:role:"):
            self.role_id = eng[len("tagger:role:"):].strip()
            matched: Optional[Dict[str, Any]] = dict(role) if isinstance(role, dict) else None
            if matched is None and self.role_id:
                roles = (config_manager.get().get("tagger") or {}).get("roles") or []
                for item in roles:
                    if isinstance(item, dict) and str(item.get("id") or "").strip() == self.role_id:
                        matched = dict(item)
                        break
            if matched is not None:
                self.role_config = matched
                display = str(matched.get("name") or matched.get("id") or self.role_id).strip() or "WD14"
                cardinality = _normalize_image_cardinality(matched.get("image_cardinality"), default="merge_all")
                protocol: BadgeProtocol = (
                    "LOCAL" if str(matched.get("model") or "").strip().lower().endswith(".onnx") else "TORCH"
                )
            else:
                display = f"WD14 ({self.role_id})" if self.role_id else "WD14"
                protocol = "TORCH"
        else:
            self.explicit_model = eng.split(":", 1)[1].strip() if ":" in eng else ""
            display = f"WD14 ({self.explicit_model})" if self.explicit_model else "WD14"
            protocol = "LOCAL" if self.explicit_model.lower().endswith(".onnx") else "TORCH"

        self.spec = ProcessorSpec(
            id=eng or "tagger",
            display_name=display,
            badge_protocol=protocol,
            text_input="none",
            image_input="required",
            image_cardinality=cardinality,
            context_policy="single_turn",
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        )

    def is_local_heavy(self) -> bool:
        return True

    def run(self, inp: ProcessInput) -> ProcessOutput:
        if not inp.image_paths:
            raise ValueError("MISSING_IMAGE: 图片反推需要图片输入。")
        overrides: Dict[str, Any] = {}
        if self.role_config:
            for key in _WD14_ROLE_OVERRIDE_KEYS:
                if key in self.role_config and self.role_config[key] is not None:
                    overrides[key] = self.role_config[key]
        call_overrides = (inp.composer_state or {}).get("tagger_override")
        if isinstance(call_overrides, dict):
            for key, val in call_overrides.items():
                if val is not None:
                    overrides[key] = val
        if self.explicit_model:
            overrides["model"] = self.explicit_model
        notice_parts: List[str] = []
        if inp.extra_notice:
            notice_parts.append(inp.extra_notice)
        if (inp.raw_text or "").strip():
            notice_parts.append("图片反推仅处理图片输入，已自动忽略文本")
        res = self.wd14.tag_images(inp.image_paths, overrides=overrides)
        role_model_fallback = str((self.role_config or {}).get("model") or "").strip()
        meta: Dict[str, Any] = {"tagger_model": res.get("model", "")}
        if self.role_id:
            meta["tagger_role_id"] = self.role_id
        return ProcessOutput(
            text=str(res.get("tags_text") or ""),
            model_used=f"wd14:{res.get('model', self.explicit_model or role_model_fallback or 'default')}",
            used_vision=True,
            notice="；".join(p for p in notice_parts if p),
            meta=meta,
        )


def _is_toriigate_profile(profile: Dict[str, Any]) -> bool:
    hay = " ".join([
        str(profile.get("id") or ""),
        str(profile.get("name") or ""),
        str(profile.get("model") or ""),
        str(profile.get("model_path") or ""),
    ]).lower()
    return "toriigate" in hay


class _BaseLLMProcessor(BaseProcessor):
    def __init__(
        self,
        *,
        spec: ProcessorSpec,
        profile_id: str,
        profile: Dict[str, Any],
        profile_override: Optional[Dict[str, Any]],
        llm: Any,
    ) -> None:
        self.spec = spec
        self.profile_id = profile_id
        self.profile = profile
        self.profile_override = profile_override
        self.llm = llm

    def run(self, inp: ProcessInput) -> ProcessOutput:
        resolved_user = (inp.rendered_text or "").strip()
        state = inp.composer_state or {}
        node_custom = str(state.get("custom_system_prompt") or "").strip()
        profile_sys = str(self.profile.get("system_prompt") or "").strip()
        skill_inst = (inp.skill_instruction or "").strip()
        base_sys = node_custom if node_custom else profile_sys
        if skill_inst and base_sys:
            custom_sys = f"{skill_inst}\n\n{base_sys}"
        else:
            custom_sys = skill_inst or base_sys

        supports_vision = self.spec.image_input != "none"
        llm_image_args: List[str] = []
        notice_parts: List[str] = [inp.extra_notice] if inp.extra_notice else []
        used_vision = False

        if inp.image_paths:
            if supports_vision:
                llm_image_args = [str(p) for p in inp.image_paths]
                used_vision = True
            else:
                notice_parts.append("当前 LLM 模型仅支持文本，已自动忽略图片输入")

        hist_msgs = [] if self.spec.context_policy == "single_turn" else list(inp.history_messages or [])

        if not resolved_user and not llm_image_args and not inp.resolved_skills and not hist_msgs:
            msg = "当前 LLM 模型仅支持文本，已自动忽略图片输入，请输入文本指令后再发送。" if notice_parts else "请输入文本指令或附带图片后再发送。"
            raise ValueError(msg)

        llm_kwargs: Dict[str, Any] = {
            "user_text": resolved_user,
            "task": inp.llm_task or "auto",
            "profile_id": self.profile_id,
            "image_paths": llm_image_args,
            "history_messages": hist_msgs,
            "custom_system_prompt": custom_sys,
            "seed": inp.seed,
        }
        if self.profile_override:
            llm_kwargs["profile_override"] = self.profile_override

        try:
            sig = inspect.signature(self.llm.generate)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if inp.on_stream is not None and (has_var_kw or "on_stream" in sig.parameters):
                llm_kwargs["on_stream"] = inp.on_stream
            if inp.cancel_event is not None and (has_var_kw or "cancel_event" in sig.parameters):
                llm_kwargs["cancel_event"] = inp.cancel_event
            if inp.evict_after and (has_var_kw or "evict_after" in sig.parameters):
                llm_kwargs["evict_after"] = True
        except (TypeError, ValueError):
            pass

        llm_res = self.llm.generate(**llm_kwargs)
        resp_atts = [a for a in (llm_res.get("attachments") or []) if isinstance(a, dict)]
        used_vision = bool(llm_res.get("used_vision", used_vision))
        model_used = f"{llm_res.get('provider', 'llm')}:{llm_res.get('model', self.profile_id)}"
        if llm_res.get("cancelled"):
            notice_parts.append("已手动停止生成")
        out_meta: Dict[str, Any] = {
            "provider": llm_res.get("provider", ""),
            "task": llm_res.get("task", inp.llm_task),
        }
        for key in ("load_ms", "gen_ms", "first_token_ms", "free_vram_ms", "image_prepare_ms"):
            if key in llm_res and llm_res[key] is not None:
                out_meta[key] = llm_res[key]
        if llm_res.get("load_mode"):
            out_meta["load_mode"] = str(llm_res["load_mode"])
        for key in ("cached_in_vram", "cancelled"):
            if bool(llm_res.get(key)):
                out_meta[key] = True
        if "vram_released" in llm_res:
            out_meta["vram_released"] = bool(llm_res["vram_released"])
        if llm_res.get("device"):
            out_meta["device"] = str(llm_res["device"])
        if llm_res.get("reasoning"):
            out_meta["reasoning"] = str(llm_res["reasoning"])
        return ProcessOutput(
            text=str(llm_res.get("text") or ""),
            attachments=resp_atts,
            model_used=model_used,
            used_vision=used_vision,
            notice="；".join(p for p in notice_parts if p),
            meta=out_meta,
        )


class ToriiGateProcessor(_BaseLLMProcessor):
    """Single-turn image captioning / rewriting profile (e.g. ToriiGate or single_turn profile)."""

    def __init__(
        self,
        *,
        engine_id: str,
        profile_id: str,
        profile: Dict[str, Any],
        profile_override: Optional[Dict[str, Any]],
        llm: Any,
        supports_vision: bool,
    ) -> None:
        provider = normalize_llm_provider(profile.get("provider"))
        proto: BadgeProtocol = "API" if provider == "openai_api" else "GGUF"
        display = str(profile.get("name") or profile_id or "ToriiGate")
        spec = ProcessorSpec(
            id=engine_id,
            display_name=display,
            badge_protocol=proto,
            text_input="optional",
            image_input="optional" if supports_vision else "none",
            image_cardinality=_normalize_image_cardinality(profile.get("image_cardinality"), default="take_first"),
            context_policy="single_turn",
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        )
        super().__init__(
            spec=spec,
            profile_id=profile_id,
            profile=profile,
            profile_override=profile_override,
            llm=llm,
        )

    def is_local_heavy(self) -> bool:
        return str(self.profile.get("provider") or "") != "openai_api"


class LocalLLMProcessor(_BaseLLMProcessor):
    """Local GGUF or HuggingFace Transformers multi-turn LLM/VLM."""

    def __init__(
        self,
        *,
        engine_id: str,
        profile_id: str,
        profile: Dict[str, Any],
        profile_override: Optional[Dict[str, Any]],
        llm: Any,
        supports_vision: bool,
    ) -> None:
        provider = normalize_llm_provider(profile.get("provider"))
        proto: BadgeProtocol = "LOCAL" if provider == "transformers_local" else "GGUF"
        display = str(profile.get("name") or profile_id or "Local LLM")
        if profile_override and profile_override.get("model_path") and not profile.get("name"):
            display = Path(str(profile_override["model_path"])).name
        spec = ProcessorSpec(
            id=engine_id,
            display_name=display,
            badge_protocol=proto,
            text_input="optional",
            image_input="optional" if supports_vision else "none",
            image_cardinality=_normalize_image_cardinality(profile.get("image_cardinality"), default="merge_all"),
            context_policy=_normalize_context_policy(profile.get("context_policy"), default="multi_turn"),
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        )
        super().__init__(
            spec=spec,
            profile_id=profile_id,
            profile=profile,
            profile_override=profile_override,
            llm=llm,
        )

    def is_local_heavy(self) -> bool:
        return True


class OpenAIAPIProcessor(_BaseLLMProcessor):
    """OpenAI-compatible API endpoint (LM Studio, Ollama, Remote OpenAI/DeepSeek/etc.)."""

    def __init__(
        self,
        *,
        engine_id: str,
        profile_id: str,
        profile: Dict[str, Any],
        profile_override: Optional[Dict[str, Any]],
        llm: Any,
        supports_vision: bool,
    ) -> None:
        display = str(profile.get("name") or profile.get("model") or profile_id or "OpenAI API")
        ctx_pol: ContextPolicy = _normalize_context_policy(profile.get("context_policy"), default="multi_turn")
        spec = ProcessorSpec(
            id=engine_id,
            display_name=display,
            badge_protocol="API",
            text_input="optional",
            image_input="optional" if supports_vision else "none",
            image_cardinality=_normalize_image_cardinality(profile.get("image_cardinality"), default="merge_all"),
            context_policy=ctx_pol,
            invocation="active",
            replayable=True,
            output_modalities=("text",),
        )
        super().__init__(
            spec=spec,
            profile_id=profile_id,
            profile=profile,
            profile_override=profile_override,
            llm=llm,
        )


class PassiveMCPActor(BaseProcessor):
    """Identity modeling for external MCP actors (not actively invocable, replayable=False)."""

    def __init__(self, actor_name: str = "External AI", actor_id: str = "mcp:external") -> None:
        self.spec = ProcessorSpec(
            id=actor_id,
            display_name=actor_name or "External AI",
            badge_protocol="MCP",
            text_input="optional",
            image_input="optional",
            image_cardinality="merge_all",
            context_policy="optional",
            invocation="passive",
            replayable=False,
            output_modalities=("text", "image"),
        )

    def run(self, inp: ProcessInput) -> ProcessOutput:
        raise RuntimeError("PassiveMCPActor 属于被动外部角色，不支持在本地重放或主动调用。")


def _resolve_file_profile_override(model_key: str, config_manager: ConfigManager) -> Dict[str, Any]:
    discovered = config_manager.discover_llm_models()
    matched = next(
        (
            m
            for m in discovered
            if model_key.casefold() in (m["name"].casefold(), m["rel_name"].casefold(), m["path"].casefold())
        ),
        None,
    )
    if matched:
        return {
            "provider": "transformers_local" if matched.get("format") == "transformers" else "llama_server",
            "model_path": matched["path"],
            "mmproj_path": matched.get("mmproj_path") or "",
            "name": matched["name"],
        }
    return {"model_path": model_key, "name": Path(model_key).name or model_key}


def resolve_processor(
    engine_str: str,
    config_manager: Optional[ConfigManager] = None,
    *,
    wd14: Any = None,
    llm: Any = None,
    db: Any = None,
    profile_override: Optional[Dict[str, Any]] = None,
    allow_disabled: bool = False,
) -> BaseProcessor:
    """Resolve an engine string (`direct`, `fn:*`, `tagger`, `tagger:role:*`, `llm:<profile>`, `mcp:...`) into a BaseProcessor."""
    cfg_mgr = config_manager or get_config_manager()
    eng = (engine_str or "direct").strip()

    if eng in ("direct", "template", "speak_only", "external") or eng.startswith("random"):
        return SpeakOnlyProcessor(eng)

    if eng.startswith("fn:"):
        rule_match = _RULE_FN_RE.match(eng)
        if rule_match:
            eng = f"fn:rule_{int(rule_match.group(1))}"
        if not allow_disabled and eng in _get_disabled_fn_ids(cfg_mgr):
            processor_type = "纯函数" if rule_match or eng in FnProcessor.BUILTIN_SPECS else "自定义纯函数"
            raise ValueError(f"该{processor_type}处理器已停用: {eng}")
        if eng in FnProcessor.BUILTIN_SPECS:
            return FnProcessor(eng, db=db)
        if rule_match:
            proc = FnProcessor(eng, db=db)
            if not allow_disabled and not (proc._rule_set or {}).get("expose_as_role"):
                raise ValueError(f"该规则集未公开为角色: {eng}")
            return proc
        for entry in scan_custom_python_processors(cfg_mgr):
            if entry["id"] == eng:
                if entry["status"] != "ok" or entry["_processor"] is None:
                    raise ValueError(f"自定义纯函数处理器加载失败 ({eng}): {entry.get('error') or 'unknown error'}")
                return entry["_processor"]
        raise ValueError(f"未知的纯函数处理器: {eng}")

    if eng in ("tagger", "tagger_merge") or eng.startswith("tagger:"):
        proc = WD14TaggerProcessor(eng, wd14=wd14, config_manager=cfg_mgr)
        if eng.startswith("tagger:role:"):
            if proc.role_config is None:
                raise ValueError(f"未找到 WD14 角色: {proc.role_id}")
            if proc.role_config.get("enabled") is False:
                raise ValueError(f"该 WD14 角色已停用: {proc.role_id}")
        return proc

    if eng == "mcp" or eng.startswith("mcp:"):
        name = eng.split(":", 1)[1].strip() if ":" in eng else "External AI"
        return PassiveMCPActor(actor_name=name or "External AI", actor_id=eng)

    if eng == "llm" or eng.startswith("llm:"):
        raw_target = eng.split(":", 1)[1].strip() if ":" in eng else "default"
        profile_id = raw_target or "default"
        merged_override = dict(profile_override) if profile_override else None
        if raw_target.startswith("file:"):
            model_key = raw_target[5:].strip()
            profile_id = "default"
            file_ovr = _resolve_file_profile_override(model_key, cfg_mgr)
            merged_override = {**file_ovr, **(merged_override or {})}

        if profile_id == "default":
            profile = cfg_mgr.get_llm_profile(profile_id)
        else:
            profiles = cfg_mgr.get()["llm"].get("profiles", [])
            profile = next((p for p in profiles if p.get("id") == profile_id), None)
            if profile is None:
                raise ValueError(f"未找到 LLM 配置: {profile_id}")
            if profile.get("enabled") is False:
                raise ValueError(f"该 LLM 配置已停用: {profile_id}")
        if merged_override:
            profile = {**profile, **merged_override}

        supports_vision = bool(llm.profile_supports_vision(profile)) if llm is not None else bool(
            profile.get("supports_vision", False) or profile.get("mmproj_path")
        )
        provider = normalize_llm_provider(profile.get("provider"))
        if _is_toriigate_profile(profile) or profile.get("context_policy") == "single_turn":
            return ToriiGateProcessor(
                engine_id=eng,
                profile_id=profile_id,
                profile=profile,
                profile_override=merged_override,
                llm=llm,
                supports_vision=supports_vision,
            )
        if provider == "openai_api":
            return OpenAIAPIProcessor(
                engine_id=eng,
                profile_id=profile_id,
                profile=profile,
                profile_override=merged_override,
                llm=llm,
                supports_vision=supports_vision,
            )
        return LocalLLMProcessor(
            engine_id=eng,
            profile_id=profile_id,
            profile=profile,
            profile_override=merged_override,
            llm=llm,
            supports_vision=supports_vision,
        )

    return SpeakOnlyProcessor(eng)


def test_fn_processor(
    fn_id: str,
    sample_text: str,
    config_manager: Optional[ConfigManager] = None,
    db: Any = None,
    *,
    allow_disabled: bool = True,
) -> Dict[str, Any]:
    """Execute a `fn:*` processor (builtin, `fn:rule_*`, or scanned custom `.py`) on sample text."""
    cfg_mgr = config_manager or get_config_manager()
    raw_id = str(fn_id or "").strip()
    if not raw_id:
        raise ValueError("fn_id 不能为空。")
    if ":" in raw_id and not raw_id.startswith("fn:"):
        raise ValueError(f"仅支持测试 fn:* 纯函数处理器: {fn_id}")
    norm_id = raw_id if raw_id.startswith("fn:") else f"fn:{raw_id}"

    resolved_db = db
    if resolved_db is None:
        try:
            from .database import get_database

            resolved_db = get_database()
        except Exception:
            resolved_db = None

    proc = resolve_processor(
        norm_id,
        cfg_mgr,
        db=resolved_db,
        allow_disabled=allow_disabled,
    )
    t0 = time.perf_counter()
    out = proc.run(
        ProcessInput(
            rendered_text=sample_text,
            full_rendered_text=sample_text,
            raw_text=sample_text,
        )
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "ok": True,
        "fn_id": proc.spec.id,
        "display_name": proc.spec.display_name,
        "output_text": out.text,
        "notice": out.notice,
        "elapsed_ms": elapsed_ms,
        "model_used": out.model_used or proc.spec.id,
    }


def list_active_processors(
    config_manager: Optional[ConfigManager] = None,
    db: Any = None,
) -> List[Dict[str, Any]]:
    """Return catalog metadata for all active processors (SpeakOnly, Fn, RuleSets, Custom Python, WD14, LLM profiles)."""
    cfg_mgr = config_manager or get_config_manager()
    cfg = cfg_mgr.get()
    disabled_fn_ids = _get_disabled_fn_ids(cfg_mgr)
    items: List[Dict[str, Any]] = []

    def _entry(proc: BaseProcessor, category: str, **extra: Any) -> Dict[str, Any]:
        s = proc.spec
        data: Dict[str, Any] = {
            "id": s.id,
            "display_name": s.display_name,
            "badge_protocol": s.badge_protocol,
            "category": category,
            "text_input": s.text_input,
            "image_input": s.image_input,
            "image_cardinality": s.image_cardinality,
            "context_policy": s.context_policy,
            "invocation": s.invocation,
            "replayable": s.replayable,
            "output_modalities": list(s.output_modalities),
            "enabled": True,
        }
        data.update(extra)
        return data

    # 1) Speak-only
    items.append(_entry(SpeakOnlyProcessor("direct"), "speak_only", source="builtin"))

    # 2) Builtin pure functions
    for fn_id in FnProcessor.BUILTIN_SPECS:
        if fn_id in disabled_fn_ids:
            continue
        items.append(_entry(FnProcessor(fn_id), "fn", source="builtin"))

    # 3) Exposed rule sets (`fn:rule_<id>`)
    resolved_db = db
    if resolved_db is None:
        try:
            from .database import get_database

            resolved_db = get_database()
        except Exception:
            resolved_db = None
    if resolved_db is not None:
        try:
            rule_sets = resolved_db.list_rule_sets() or []
        except Exception:
            rule_sets = []
        for rs in rule_sets:
            if not isinstance(rs, dict) or not rs.get("expose_as_role"):
                continue
            rs_id = rs.get("id")
            if rs_id is None:
                continue
            fn_rule_id = f"fn:rule_{int(rs_id)}"
            if fn_rule_id in disabled_fn_ids:
                continue
            try:
                proc = FnProcessor(fn_rule_id, db=resolved_db, rule_set=rs)
            except Exception:
                continue
            items.append(_entry(proc, "fn", source="rule_set", rule_set_id=int(rs_id)))

    # 4) Scanned local Python custom pure-function processors
    for custom in scan_custom_python_processors(cfg_mgr):
        if custom["status"] != "ok" or not custom.get("enabled", True) or custom["_processor"] is None:
            continue
        items.append(
            _entry(
                custom["_processor"],
                "fn",
                source="python_file",
                filename=custom["filename"],
            )
        )

    # 5) Explicitly added managed WD14 tagger roles (legacy `tagger` engine still works via resolve_processor)
    for role in (cfg.get("tagger") or {}).get("roles") or []:
        if not isinstance(role, dict):
            continue
        rid = str(role.get("id") or "").strip()
        if not rid or not bool(role.get("enabled", True)):
            continue
        proc = WD14TaggerProcessor(f"tagger:role:{rid}", wd14=None, config_manager=cfg_mgr, role=role)
        items.append(_entry(proc, "tagger", source="managed_role", role_id=rid))

    # 6) Configured enabled LLM profiles
    for prof in (cfg.get("llm") or {}).get("profiles") or []:
        if not isinstance(prof, dict):
            continue
        pid = str(prof.get("id") or "").strip()
        if not pid or not bool(prof.get("enabled", True)):
            continue
        proc = resolve_processor(f"llm:{pid}", cfg_mgr)
        items.append(_entry(proc, "llm", source="llm_profile", profile_id=pid))

    return items
