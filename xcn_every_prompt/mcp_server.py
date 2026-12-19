"""Streamable HTTP JSON-RPC 2.0 MCP Server, 9 core CRUD/workflow tools, and llms.txt / context.md generators."""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import mimetypes
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .config import ConfigManager, get_config_manager
from .database import PromptDatabase, get_database
from .pipeline import (
    PromptPipeline,
    ReplayContractError,
    _probe_image_dimensions,
    get_pipeline,
)
from .processors import list_active_processors
from .tag_dict import TagDictionary, get_tag_dictionary
from .template_engine import validate_prompt_template
from .wildcards import WildcardEngine, get_wildcard_engine

SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
ALLOWED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "WEBP", "BMP"}
MAX_IMAGE_BYTES = 20 * 1024 * 1024

_MIME_BY_FORMAT = {
    "PNG": "image/png",
    "JPEG": "image/jpeg",
    "WEBP": "image/webp",
    "BMP": "image/bmp",
}

_LOCAL_PATH_HINT_RE = re.compile(r"^(?:[a-zA-Z]:[/\\]|/|\\\\|\.\.?[/\\]|file://)", re.IGNORECASE)
_BASE64_CHARS_RE = re.compile(r"^[A-Za-z0-9+/=\r\n]+$")


class PrivacyFinalOnlyError(PermissionError):
    """Raised when external access attempts to read/write a final_only session or asset."""

    def __init__(self, message: str = "该会话处于 final_only 纯净终稿模式，拒绝外部访问。") -> None:
        self.code = "PRIVACY_FINAL_ONLY"
        super().__init__(message)


class CapabilityDeniedError(PermissionError):
    """Raised when an external MCP request lacks a required capability or its role is disabled."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "PERMISSION_DENIED",
        hint: str = "",
        role_id: str = "",
        capability: str = "",
    ) -> None:
        self.code = code
        self.hint = hint
        self.role_id = role_id
        self.capability = capability
        super().__init__(message)

    def to_payload(self) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "ok": False,
            "code": self.code,
            "error": str(self),
        }
        if self.role_id:
            payload["role_id"] = self.role_id
        if self.capability:
            payload["capability"] = self.capability
        if self.hint:
            payload["hint"] = self.hint
        return payload


def _require_capability(
    cap_key: str,
    *,
    cfg_mgr: ConfigManager,
    authenticated_role: Optional[Dict[str, Any]] = None,
    action_desc: str = "",
) -> None:
    """Enforce per-role capability when `authenticated_role` is bound, else global `external_access`."""
    default_val = False if cap_key == "allow_run" else True
    if authenticated_role is not None:
        role_id = str(authenticated_role.get("id") or "").strip()
        role_name = str(authenticated_role.get("name") or role_id or "External AI").strip()
        if not bool(authenticated_role.get("enabled", True)):
            raise CapabilityDeniedError(
                f"外部角色「{role_name}」已被停用，拒绝调用。",
                code="ROLE_DISABLED",
                role_id=role_id,
                capability=cap_key,
            )
        if not bool(authenticated_role.get(cap_key, default_val)):
            err_code = "RUN_DISABLED" if cap_key == "allow_run" else "PERMISSION_DENIED"
            raise CapabilityDeniedError(
                f"角色「{role_name}」未开启 {cap_key} 权限。",
                code=err_code,
                hint=f"请在角色配置中心为「{role_name}」开启 {cap_key} 权限后重试。",
                role_id=role_id,
                capability=cap_key,
            )
        return

    ext_cfg = cfg_mgr.get().get("external_access", {})
    if not bool(ext_cfg.get(cap_key, default_val)):
        if cap_key == "allow_run":
            raise CapabilityDeniedError(
                "外部远程触发执行默认关闭（external_access.allow_run=false）。",
                code="RUN_DISABLED",
                hint="请在节点设置中显式开启 allow_run 后重试。",
                capability=cap_key,
            )
        suffix = f"，{action_desc}" if action_desc else ""
        raise CapabilityDeniedError(
            f"{cap_key} 已关闭{suffix}。",
            code="PERMISSION_DENIED",
            capability=cap_key,
        )


# ---------------------------------------------------------------------------
# Thread-safe Remote Run Future Registry
# ---------------------------------------------------------------------------

_RUN_LOCK = threading.Lock()
_PENDING_RUNS: Dict[str, Tuple[asyncio.AbstractEventLoop, asyncio.Future]] = {}


def register_remote_run(run_id: str, loop: Optional[asyncio.AbstractEventLoop] = None) -> asyncio.Future:
    ev_loop = loop or asyncio.get_running_loop()
    fut = ev_loop.create_future()
    with _RUN_LOCK:
        _PENDING_RUNS[run_id] = (ev_loop, fut)
    return fut


def resolve_remote_run(run_id: str, payload: Dict[str, Any]) -> bool:
    """Resolve a pending `xcn_run_workflow(wait_for_result=True)` Future from `/remote_run/complete`."""
    rid = str(run_id or "").strip()
    if not rid:
        return False
    with _RUN_LOCK:
        entry = _PENDING_RUNS.pop(rid, None)
    if entry is None:
        return False
    ev_loop, fut = entry

    def _set() -> None:
        if not fut.done():
            fut.set_result(dict(payload or {}))

    try:
        ev_loop.call_soon_threadsafe(_set)
    except RuntimeError:
        return False
    return True


def cancel_remote_run(run_id: str) -> None:
    with _RUN_LOCK:
        entry = _PENDING_RUNS.pop(str(run_id or "").strip(), None)
    if entry is not None:
        ev_loop, fut = entry
        try:
            ev_loop.call_soon_threadsafe(lambda: fut.cancel() if not fut.done() else None)
        except RuntimeError:
            pass


# ---------------------------------------------------------------------------
# MCP Tool Schemas (9 Core CRUD & Workflow Primitives)
# ---------------------------------------------------------------------------

MCP_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "name": "xcn_list_sessions",
        "description": "列出 XCN Every Prompt 会话列表（含所属工作流项目信息），画布当前聚焦的活跃会话置顶。final_only 隐私会话会自动脱敏。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {"type": "integer", "minimum": 1, "maximum": 100, "default": 20},
                "project_id": {"type": "string", "description": "可选：按工作流项目 ID 筛选会话"},
            },
        },
    },
    {
        "name": "xcn_get_session",
        "description": "读取指定会话（支持 ID 或别名，缺省取最近聚焦会话）的 QAAAAAA 消息流、图片路径与 URL、输出跳线台 F 及组装结果 O。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "会话 ID 或 alias，省略时读取当前聚焦会话"},
                "include_muted": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "xcn_read_image",
        "description": "按文件名读取会话附件图片并返回 MCP ImageContent（base64 + mimeType）与尺寸元信息。受 final_only 隐私保护。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "附件文件名（如 att_xxx.png）"},
            },
            "required": ["filename"],
        },
    },
    {
        "name": "xcn_query_assets",
        "description": "查询本地提示词库（library）、Danbooru/中文标签词典（tags）、随机词表（wildcards）、Skills 目录（skills）或预览 Render 模板（render_preview）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": ["library", "tags", "wildcards", "skills", "render_preview"],
                },
                "query": {"type": "string", "default": ""},
                "template": {"type": "string", "default": ""},
                "seed": {"type": "integer", "default": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 200, "default": 30},
            },
            "required": ["kind"],
        },
    },
    {
        "name": "xcn_post_message",
        "description": "以外部 AI 角色身份向会话写入一条锁定且不可重放的原子消息（支持附带合规图片），并实时广播刷新 ComfyUI 画布。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "会话 ID 或 alias；留空取当前聚焦会话"},
                "actor_name": {"type": "string", "default": "External AI"},
                "text": {"type": "string", "default": ""},
                "images": {
                    "type": "array",
                    "description": "图片列表（支持 base64 / data URI；仅回环本机调用允许传本地路径）",
                    "items": {"type": ["string", "object"]},
                },
                "reply_to": {"type": "integer", "description": "可选前置消息 ID"},
                "muted_from_ctx": {"type": "boolean", "default": False},
                "protocol": {"type": "string", "default": "MCP"},
            },
        },
    },
    {
        "name": "xcn_update_message",
        "description": "修改会话中的指定消息内容、静音或星标状态（按 message_id 或 seq 定位），并实时广播刷新 ComfyUI 画布与 Web APP。按角色令牌鉴权时仅可修改该角色自身消息。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "会话 ID 或 alias；留空取当前聚焦会话"},
                "message_id": {"type": "integer", "description": "目标消息 ID（与 seq 二选一）"},
                "seq": {"type": "integer", "description": "目标消息在会话中的序号 #seq（与 message_id 二选一）"},
                "text": {"type": "string", "description": "新的消息文本内容"},
                "muted_from_ctx": {"type": "boolean", "description": "是否对上下文静音"},
                "starred": {"type": "boolean", "description": "是否星标"},
            },
        },
    },
    {
        "name": "xcn_delete_message",
        "description": "删除会话中的一条或多条历史消息（支持 message_id / message_ids / seq / seqs），自动清理输出端口引用并实时广播刷新 ComfyUI 画布与 Web APP。按角色令牌鉴权时仅可删除该角色自身消息。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "会话 ID 或 alias；留空取当前聚焦会话或按 message_id 自动定位"},
                "message_id": {"type": "integer", "description": "要删除的单条消息 ID"},
                "message_ids": {
                    "type": "array",
                    "description": "要批量删除的消息 ID 列表",
                    "items": {"type": "integer"},
                },
                "seq": {"type": "integer", "description": "要删除的单条消息序号 #seq"},
                "seqs": {
                    "type": "array",
                    "description": "要批量删除的消息序号列表",
                    "items": {"type": "integer"},
                },
            },
        },
    },
    {
        "name": "xcn_bind_output",
        "description": "更新既有输出端口内容或追加新命名端口（受防断线护栏保护，严禁删除/重排既有端口或修改已有端口类型）。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "port_name": {"type": "string", "default": "prompt"},
                "kind": {"type": "string", "enum": ["string", "image"], "default": "string"},
                "items": {"type": "array", "items": {"type": "object"}},
                "image_filename": {"type": "string"},
                "image_source": {"type": "string", "enum": ["attachment", "wired", "unbound"]},
                "create_if_missing": {"type": "boolean", "default": True},
                "turn_seq": {"type": "integer"},
                "turn_role": {"type": "string", "enum": ["request", "response", "upload", "wired"]},
            },
        },
    },
    {
        "name": "xcn_run_workflow",
        "description": "在开启 allow_run 权限后向画布前端派发远程运行信号，可选等待执行完成并返回成品图路径或结构化契约诊断。",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "wait_for_result": {"type": "boolean", "default": False},
                "timeout_sec": {"type": "integer", "minimum": 1, "maximum": 600, "default": 120},
            },
        },
    },
]


_MCP_TOOL_META: Dict[str, Dict[str, str]] = {
    "xcn_list_sessions": {"category": "read", "category_label": "查询", "capability": "allow_read_post"},
    "xcn_get_session": {"category": "read", "category_label": "查询", "capability": "allow_read_post"},
    "xcn_read_image": {"category": "read", "category_label": "查询", "capability": "allow_read_post"},
    "xcn_query_assets": {"category": "read", "category_label": "查询", "capability": "allow_read_post"},
    "xcn_post_message": {"category": "write", "category_label": "新增", "capability": "allow_read_post"},
    "xcn_update_message": {"category": "write", "category_label": "修改", "capability": "allow_read_post"},
    "xcn_delete_message": {"category": "delete", "category_label": "删除", "capability": "allow_read_post"},
    "xcn_bind_output": {"category": "output", "category_label": "输出", "capability": "allow_map"},
    "xcn_run_workflow": {"category": "run", "category_label": "执行", "capability": "allow_run"},
}


def get_disabled_mcp_tools(cfg_mgr: Optional[ConfigManager] = None) -> set[str]:
    mgr = cfg_mgr or get_config_manager()
    ext = mgr.get().get("external_access", {})
    raw = ext.get("disabled_mcp_tools") if isinstance(ext, dict) else []
    if not isinstance(raw, list):
        return set()
    return {str(item or "").strip() for item in raw if str(item or "").strip()}


def list_mcp_tools_status(cfg_mgr: Optional[ConfigManager] = None) -> List[Dict[str, Any]]:
    """Return every MCP tool schema summary along with its live enabled/disabled toggle state."""
    disabled = get_disabled_mcp_tools(cfg_mgr)
    items: List[Dict[str, Any]] = []
    for schema in MCP_TOOL_SCHEMAS:
        name = str(schema["name"])
        meta = _MCP_TOOL_META.get(name, {"category": "read", "category_label": "工具", "capability": "allow_read_post"})
        props = (schema.get("inputSchema") or {}).get("properties") or {}
        required = list((schema.get("inputSchema") or {}).get("required") or [])
        items.append({
            "name": name,
            "description": str(schema.get("description") or ""),
            "enabled": name not in disabled,
            "category": meta["category"],
            "category_label": meta["category_label"],
            "capability": meta["capability"],
            "params": list(props.keys()),
            "required_params": required,
        })
    return items


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_session_final_only(sess: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(sess, dict):
        return False
    if str(sess.get("privacy_mode") or "").strip().lower() == "final_only":
        return True
    rcfg = sess.get("replay_config")
    if isinstance(rcfg, dict) and str(rcfg.get("privacy_mode") or "").strip().lower() == "final_only":
        return True
    return False


def _slugify_actor(name: str) -> str:
    slug = re.sub(r"[^a-z0-9_-]+", "_", (name or "").strip().lower()).strip("_")
    return slug[:40] or "external"


def _resolve_target_session(
    db: PromptDatabase,
    session_id: Optional[str],
) -> Tuple[Optional[str], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    if session_id is not None:
        raw = str(session_id or "").strip() or "default"
        resolved = db.resolve_session_id(raw)
        if not resolved:
            return None, None, {
                "ok": False,
                "code": "SESSION_NOT_FOUND",
                "error": f"未找到指定会话（id 或 alias）: {raw}",
            }
        sess = db.get_session(resolved)
        return resolved, sess, None

    sessions = db.list_sessions_with_focus(limit=1)
    if not sessions:
        sess = db.ensure_session("default")
        return sess["id"], sess, None
    top = sessions[0]
    return top["id"], top, None


async def _maybe_call(fn: Optional[Callable[..., Any]], *args: Any, **kwargs: Any) -> Any:
    if fn is None:
        return None
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def _validate_and_decode_image_input(
    item: Any,
    *,
    is_local_host_client: bool,
) -> Tuple[bytes, str]:
    """Validate image data or import a local file for the host client."""
    from PIL import Image

    raw_bytes: Optional[bytes] = None
    orig_name = "external.png"

    if isinstance(item, dict):
        local_path = item.get("local_path") or item.get("path") or item.get("file_path")
        if local_path:
            if not is_local_host_client:
                raise PermissionError("仅本机宿主客户端可导入本机文件，请改用 base64 或 data URI。")
            fpath = Path(str(local_path)).expanduser()
            if not fpath.is_file():
                raise ValueError(f"本机图片文件不存在: {fpath}")
            if fpath.suffix.lower() not in ALLOWED_IMAGE_EXTS:
                raise ValueError(f"不支持的图片扩展名: {fpath.suffix}")
            size = fpath.stat().st_size
            if size <= 0 or size > MAX_IMAGE_BYTES:
                raise ValueError(f"图片文件大小超出限制（上限 20 MB，实际 {size} 字节）。")
            raw_bytes = fpath.read_bytes()
            orig_name = fpath.name
        else:
            b64_src = str(item.get("data_url") or item.get("base64") or item.get("data") or "").strip()
            if not b64_src:
                raise ValueError("图片对象缺少有效的 base64 / data_url 字段。")
            orig_name = Path(str(item.get("filename") or item.get("name") or "external.png")).name or "external.png"
            raw_bytes, detected_ext = _decode_base64_or_data_uri(b64_src)
            if detected_ext and Path(orig_name).suffix.lower() not in ALLOWED_IMAGE_EXTS:
                orig_name = f"{Path(orig_name).stem}{detected_ext}"
    elif isinstance(item, str):
        s = item.strip()
        if not s:
            raise ValueError("图片输入不能为空字符串。")
        if s.startswith("data:"):
            raw_bytes, detected_ext = _decode_base64_or_data_uri(s)
            if detected_ext:
                orig_name = f"external{detected_ext}"
        else:
            looks_like_path = bool(_LOCAL_PATH_HINT_RE.match(s)) or (
                s.lower().endswith(tuple(ALLOWED_IMAGE_EXTS)) and len(s) < 512
            )
            if looks_like_path:
                if not is_local_host_client:
                    raise PermissionError("仅本机宿主客户端可导入本机文件，请改用 base64 或 data URI。")
                fpath = Path(s).expanduser()
                if not fpath.is_file():
                    raise ValueError(f"本机图片文件不存在: {fpath}")
                if fpath.suffix.lower() not in ALLOWED_IMAGE_EXTS:
                    raise ValueError(f"不支持的图片扩展名: {fpath.suffix}")
                size = fpath.stat().st_size
                if size <= 0 or size > MAX_IMAGE_BYTES:
                    raise ValueError(f"图片文件大小超出限制（上限 20 MB，实际 {size} 字节）。")
                raw_bytes = fpath.read_bytes()
                orig_name = fpath.name
            else:
                # Could be raw base64 or a relative local filename
                if is_local_host_client and len(s) < 512 and Path(s).is_file():
                    fpath = Path(s)
                    if fpath.suffix.lower() not in ALLOWED_IMAGE_EXTS:
                        raise ValueError(f"不支持的图片扩展名: {fpath.suffix}")
                    size = fpath.stat().st_size
                    if size <= 0 or size > MAX_IMAGE_BYTES:
                        raise ValueError(f"图片文件大小超出限制（上限 20 MB，实际 {size} 字节）。")
                    raw_bytes = fpath.read_bytes()
                    orig_name = fpath.name
                else:
                    if not is_local_host_client and not _BASE64_CHARS_RE.match(s):
                        raise PermissionError("外部调用仅允许 base64 / data URI 图片数据。")
                    try:
                        raw_bytes, _ = _decode_base64_or_data_uri(s)
                    except Exception as exc:
                        if not is_local_host_client:
                            raise PermissionError("外部调用仅允许有效的 base64 / data URI 图片。") from exc
                        raise
    else:
        raise ValueError("图片列表项必须是字符串（data URI / base64 / 回环路径）或对象。")

    if not raw_bytes:
        raise ValueError("解码后的图片数据为空。")
    if len(raw_bytes) > MAX_IMAGE_BYTES:
        raise ValueError(f"图片大小超过 20 MB 上限（实际 {len(raw_bytes)} 字节）。")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            fmt = (im.format or "").upper()
            im.verify()
    except Exception as exc:
        raise ValueError(f"无效的图片内容（PIL 校验失败）: {exc}") from exc

    if fmt not in ALLOWED_PIL_FORMATS:
        raise ValueError(f"不支持的图片格式 '{fmt}'，仅允许 png/jpg/jpeg/webp/bmp。")

    ext_for_fmt = ".jpg" if fmt == "JPEG" else f".{fmt.lower()}"
    if Path(orig_name).suffix.lower() not in ALLOWED_IMAGE_EXTS:
        orig_name = f"{Path(orig_name).stem or 'external'}{ext_for_fmt}"
    return raw_bytes, orig_name


def _decode_base64_or_data_uri(raw: str) -> Tuple[bytes, str]:
    s = raw.strip()
    ext = ".png"
    if s.startswith("data:"):
        if "," not in s:
            raise ValueError("无效的 data URI 格式。")
        header, b64_part = s.split(",", 1)
        header_low = header.lower()
        if ";base64" not in header_low:
            raise ValueError("data URI 必须使用 base64 编码。")
        mime = header_low[5:].split(";", 1)[0].strip()
        if mime == "image/jpeg" or mime == "image/jpg":
            ext = ".jpg"
        elif mime == "image/webp":
            ext = ".webp"
        elif mime == "image/bmp":
            ext = ".bmp"
        elif mime == "image/png":
            ext = ".png"
        else:
            raise ValueError(f"不支持的 data URI MIME 类型: {mime}")
        s = b64_part.strip()

    # Quick pre-check before base64 decoding huge payloads
    if len(s) > int(MAX_IMAGE_BYTES * 1.45):
        raise ValueError("图片 base64 数据超出 20 MB 上限。")
    try:
        decoded = base64.b64decode(s, validate=True)
    except Exception as exc:
        raise ValueError(f"无效的 base64 图片数据: {exc}") from exc
    return decoded, ext


# ---------------------------------------------------------------------------
# Discovery Documents: llms.txt, llms-full.txt, context.md
# ---------------------------------------------------------------------------

def build_llms_txt(
    base_url: str = "",
    *,
    db: Optional[PromptDatabase] = None,
    config_manager: Optional[ConfigManager] = None,
) -> str:
    """Generate concise self-describing llms.txt respecting final_only redaction."""
    database = db or get_database()
    cfg_mgr = config_manager or get_config_manager()
    ext_cfg = cfg_mgr.get().get("external_access", {})
    base = base_url.rstrip("/")
    sessions = database.list_sessions_with_focus(limit=20)

    focused = next((s for s in sessions if s.get("focused")), None)
    lines: List[str] = [
        "# XCN Every Prompt",
        "",
        "> ComfyUI multimodal Q -> Process -> A prompt workbench, output patchbay (F -> O), and MCP collaboration hub.",
        "",
        "## Endpoints",
        f"- MCP (Streamable HTTP JSON-RPC 2.0): {base}/xcn_every_prompt/mcp",
        "- MCP stdio bridge: `python -m xcn_every_prompt.mcp_stdio`",
        f"- Full specification & schemas: {base}/xcn_every_prompt/llms-full.txt",
        f"- Session markdown context: {base}/xcn_every_prompt/sessions/{{id_or_alias}}/context.md",
        f"- Live events (SSE): {base}/xcn_every_prompt/events",
        "",
        "## Permissions",
        "- per_role_auth: `Authorization: Bearer xcn_<role_id>.<secret>` (binds actor identity & per-role permissions)",
        f"- allow_remote: {bool(ext_cfg.get('allow_remote', False))}",
        f"- allow_read_post: {bool(ext_cfg.get('allow_read_post', True))}",
        f"- allow_map: {bool(ext_cfg.get('allow_map', True))}",
        f"- allow_run: {bool(ext_cfg.get('allow_run', False))}",
        "",
    ]

    if focused:
        f_alias = f" (alias: {focused['alias']})" if focused.get("alias") else ""
        if _is_session_final_only(focused):
            lines.append(f"## Focused Session\n- `{focused['id']}`{f_alias} [privacy: final_only, redacted]")
        else:
            lines.append(
                f"## Focused Session\n- `{focused['id']}`{f_alias} — {focused.get('title') or focused['id']} "
                f"(node: {focused.get('focused_node_title') or focused.get('focused_node_id') or 'canvas'})"
            )
        lines.append("")

    lines.append("## Active Sessions")
    for s in sessions:
        alias_txt = f" alias=`{s['alias']}`" if s.get("alias") else ""
        focus_mark = " [FOCUSED]" if s.get("focused") else ""
        if _is_session_final_only(s):
            lines.append(f"- `{s['id']}`{alias_txt}{focus_mark} — [REDACTED: final_only]")
        else:
            lines.append(
                f"- `{s['id']}`{alias_txt}{focus_mark} — {s.get('title') or s['id']} "
                f"(messages={s.get('message_count', 0)}, context={base}/xcn_every_prompt/sessions/{s.get('alias') or s['id']}/context.md)"
            )
    lines.append("")
    return "\n".join(lines)


def build_llms_full_txt(
    base_url: str = "",
    *,
    config_manager: Optional[ConfigManager] = None,
    db: Optional[PromptDatabase] = None,
) -> str:
    """Generate complete external integration guide with all 9 MCP schemas, Render syntax, and Skills."""
    cfg_mgr = config_manager or get_config_manager()
    base = base_url.rstrip("/")
    skills = cfg_mgr.list_skills()
    processors = list_active_processors(cfg_mgr, db=db)

    disabled_tools = get_disabled_mcp_tools(cfg_mgr)
    active_schemas = [s for s in MCP_TOOL_SCHEMAS if s["name"] not in disabled_tools]
    lines: List[str] = [
        "# XCN Every Prompt — Full External AI Interface Specification",
        "",
        "## 1. Transport & Authentication",
        f"- Streamable HTTP MCP Endpoint: `POST {base}/xcn_every_prompt/mcp`",
        "- `stdio` Bridge: `python -m xcn_every_prompt.mcp_stdio --url http://127.0.0.1:8188/xcn_every_prompt/mcp`",
        "- Per-role Bearer Token: `Authorization: Bearer xcn_<role_id>.<secret>` (forces bound `actor.id` / `actor.name` and enforces per-role `allow_read_post`, `allow_map`, `allow_run`, and `allow_remote`).",
        "- Loopback (`127.0.0.1` / `::1`) requests are permitted locally when enabled. Remote requests require remote access permission and a valid Bearer token.",
        "",
        f"## 2. MCP Tools ({len(active_schemas)} Enabled Primitives)",
        "```json",
        json.dumps(active_schemas, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 3. Render Layer Jinja2 Syntax",
        "- `{{ wc('wildcard_name') }}`: Deterministic wildcard line roll from local wildcard files.",
        "- `{{ random_lib(kind='full', folder='', favorite=false, query='') }}`: Roll a prompt from SQLite Prompt Library.",
        "- `{{ preset('title_or_id') }}`: Inject a saved library preset.",
        "- `{{ pick('opt1', 'opt2') }}`: Deterministic random choice using step seed.",
        "- `{{ msg(seq) }}`: Reference atomic message `#seq` text in `QAAAAAA` timeline.",
        "- `{{ turn(seq) }}`: Reference folded logical turn `#seq` response text.",
        "- `{{ latest }}`: Reference the latest non-error session message text.",
        "- `{{ external }}`: Inject wired ComfyUI `external_text` input.",
        "- `{{ tag('name', artist=false) }}`: Format Danbooru tag / `@artist` tag.",
        "- `{{ skill('skill_id') }}`: Attach built-in or custom Skill instruction before Process.",
        "",
        "## 4. Built-in Skills",
    ]
    for sk in skills:
        lines.append(f"- `{sk['id']}` ({sk['label']}): {sk.get('description') or ''} — `{sk['jinja']}`")

    lines.extend(["", "## 5. Active Local Processors"])
    for p in processors:
        lines.append(
            f"- `{p['id']}` [{p['badge_protocol']}] ({p['display_name']}): "
            f"text={p['text_input']}, image={p['image_input']}, cardinality={p['image_cardinality']}, context={p['context_policy']}"
        )

    lines.extend([
        "",
        "## 6. Quick MCP JSON-RPC Example",
        "```json",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "xcn_get_session",
                    "arguments": {"include_muted": False},
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
    ])
    return "\n".join(lines)


def build_session_context_md(
    id_or_alias: str,
    *,
    include_muted: bool = False,
    base_url: str = "",
    db: Optional[PromptDatabase] = None,
    pipeline: Optional[PromptPipeline] = None,
) -> str:
    """Generate low-token Markdown summary for a session, enforcing final_only privacy."""
    database = db or get_database()
    pipe = pipeline or get_pipeline()
    sid, sess, err = _resolve_target_session(database, id_or_alias)
    if err or not sid or not sess:
        raise KeyError(id_or_alias or "default")
    if _is_session_final_only(sess):
        raise PrivacyFinalOnlyError("该会话处于 final_only 模式，禁止外部读取 context.md。")

    msgs = database.list_messages(sid)
    if not include_muted:
        msgs = [m for m in msgs if not m.get("muted_from_ctx")]
    images = database.list_session_images(sid)
    assembled = pipe.assemble_session_output(sid)
    base = base_url.rstrip("/")

    lines: List[str] = [
        f"# Session: {sess.get('title') or sid}",
        f"- id: `{sid}`",
        f"- alias: `{sess.get('alias') or ''}`",
        f"- privacy_mode: `{sess.get('privacy_mode') or 'session'}`",
        "",
        "## Messages (`QAAAAAA`)",
    ]
    if not msgs:
        lines.append("_No messages yet._")
    for m in msgs:
        actor = m.get("actor") or {}
        aname = actor.get("name") or m["kind"]
        proto = actor.get("protocol") or "LOCAL"
        lock_state = "locked" if m.get("locked", True) else "unlocked"
        muted_tag = " [MUTED]" if m.get("muted_from_ctx") else ""
        status = (m.get("meta") or {}).get("status")
        status_tag = f" [status={status}]" if status and status != "ok" else ""
        body = str(m.get("text") or m.get("rendered_text") or "").strip()
        lines.append(f"### #{m['seq']} [{aname} · {proto}] ({m['kind']}, {lock_state}{muted_tag}{status_tag})")
        if body:
            lines.append(body)
        atts = m.get("attachments") or []
        if atts:
            att_names = ", ".join(str(a.get("filename") or "") for a in atts if isinstance(a, dict) and a.get("filename"))
            if att_names:
                lines.append(f"- images: {att_names}")
        lines.append("")

    if images:
        lines.append("## Session Images")
        for img in images:
            fn = img["filename"]
            p = pipe.attachments.resolve_safe(fn)
            dims = ""
            if img.get("width") and img.get("height"):
                dims = f" ({img['width']}x{img['height']})"
            elif p is not None:
                w, h = _probe_image_dimensions(p)
                if w and h:
                    dims = f" ({w}x{h})"
            lines.append(
                f"- `{fn}`{dims} role={img.get('source_role', 'request')} "
                f"url={base}/xcn_every_prompt/attachments/{fn}"
                + (f" path=`{p}`" if p else "")
            )
        lines.append("")

    lines.append("## Output Ports (`F -> O`)")
    for out in assembled.get("outputs") or []:
        if not isinstance(out, dict):
            continue
        if out.get("kind") == "image":
            lines.append(f"- `{out.get('name')}` (IMAGE, source={out.get('source')}): `{out.get('filename') or ''}`")
        else:
            val = str(out.get("value") or "")
            lines.append(f"- `{out.get('name')}` (STRING, mode={out.get('mode')}):\n```\n{val}\n```")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool Dispatchers
# ---------------------------------------------------------------------------

def _tool_list_sessions(
    args: Dict[str, Any],
    *,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止读取会话列表",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    try:
        limit = max(1, min(100, int(args.get("limit", 20))))
    except (TypeError, ValueError):
        limit = 20

    project_filter = str(args.get("project_id") or "").strip() or None
    sessions = db.list_sessions_with_focus(limit=limit, project_id=project_filter, ensure_default=False)
    out_items: List[Dict[str, Any]] = []
    for s in sessions:
        sid = s["id"]
        is_final = _is_session_final_only(s)
        if is_final:
            out_items.append({
                "id": sid,
                "alias": s.get("alias") or "",
                "title": s.get("title") or sid,
                "project_id": s.get("project_id") or "",
                "project_name": s.get("project_name") or "",
                "is_temporary": bool(s.get("is_temporary", False)),
                "focused": bool(s.get("focused", False)),
                "focused_node_id": s.get("focused_node_id") or "",
                "focused_node_title": s.get("focused_node_title") or "",
                "snapshot_mode": "final_only",
                "privacy_mode": "final_only",
                "message_count": s.get("message_count", 0),
                "snapshot_count": s.get("snapshot_count", 0),
                "outputs_summary": [
                    {"id": o.get("id"), "name": o.get("name"), "kind": o.get("kind"), "redacted": True}
                    for o in (s.get("outputs") or [])
                    if isinstance(o, dict)
                ],
                "last_message_preview": "",
                "updated_at": s.get("updated_at"),
                "redacted": True,
            })
        else:
            msgs = db.list_messages(sid)
            last_preview = ""
            for m in reversed(msgs):
                if (m.get("meta") or {}).get("status") == "error":
                    continue
                aname = (m.get("actor") or {}).get("name") or m.get("kind") or "msg"
                txt = str(m.get("text") or m.get("rendered_text") or "").strip()
                atts = m.get("attachments") or []
                if txt:
                    last_preview = f"[{aname}] {txt[:120]}"
                    break
                if atts:
                    last_preview = f"[{aname}] ({len(atts)} images)"
                    break
            out_items.append({
                "id": sid,
                "alias": s.get("alias") or "",
                "title": s.get("title") or sid,
                "project_id": s.get("project_id") or "",
                "project_name": s.get("project_name") or "",
                "is_temporary": bool(s.get("is_temporary", False)),
                "focused": bool(s.get("focused", False)),
                "focused_node_id": s.get("focused_node_id") or "",
                "focused_node_title": s.get("focused_node_title") or "",
                "snapshot_mode": s.get("privacy_mode") or "session",
                "privacy_mode": s.get("privacy_mode") or "session",
                "message_count": s.get("message_count", len(msgs)),
                "snapshot_count": s.get("snapshot_count", 0),
                "outputs_summary": [
                    {
                        "id": o.get("id"),
                        "name": o.get("name"),
                        "kind": o.get("kind"),
                        **({"source": o.get("source"), "filename": o.get("filename") or ""} if o.get("kind") == "image" else {"item_count": len(o.get("items") or [])}),
                    }
                    for o in (s.get("outputs") or [])
                    if isinstance(o, dict)
                ],
                "last_message_preview": last_preview,
                "updated_at": s.get("updated_at"),
                "redacted": False,
            })
    return _json_result({"ok": True, "sessions": out_items, "count": len(out_items)}, False)


def _tool_get_session(
    args: Dict[str, Any],
    *,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    base_url: str,
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止读取会话详情",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    sid, sess, err = _resolve_target_session(db, args.get("session_id"))
    if err or not sid or not sess:
        return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)
    if _is_session_final_only(sess):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "session_id": sid,
            "error": "该会话处于 final_only 纯净终稿隐私模式，拒绝外部读取会话历史。",
        }, True)

    include_muted = bool(args.get("include_muted", False))
    all_msgs = db.list_messages(sid)
    msgs = all_msgs if include_muted else [m for m in all_msgs if not m.get("muted_from_ctx")]

    raw_images = db.list_session_images(sid)
    enriched_images: List[Dict[str, Any]] = []
    base = base_url.rstrip("/")
    for img in raw_images:
        fn = str(img.get("filename") or "")
        p = pipeline.attachments.resolve_safe(fn) if fn else None
        w = img.get("width")
        h = img.get("height")
        if (w is None or h is None) and p is not None:
            pw, ph = _probe_image_dimensions(p)
            w = w if w is not None else pw
            h = h if h is not None else ph
        rel_url = f"/xcn_every_prompt/attachments/{fn}" if fn else ""
        enriched_images.append({
            **img,
            "local_path": str(p) if p is not None else "",
            "url": rel_url,
            **({"full_url": f"{base}{rel_url}"} if base and rel_url else {}),
            "width": w,
            "height": h,
        })

    assembled = pipeline.assemble_session_output(sid)
    return _json_result({
        "ok": True,
        "session": sess,
        "messages": msgs,
        "images": enriched_images,
        "outputs": sess.get("outputs") or assembled.get("outputs") or [],
        "assembled": assembled,
    }, False)


def _tool_read_image(
    args: Dict[str, Any],
    *,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止读取图片",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    filename = str(args.get("filename") or "").strip()
    if not filename:
        return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "filename 不能为空。"}, True)

    target = pipeline.attachments.resolve_safe(filename)
    if target is None:
        return _json_result({"ok": False, "code": "IMAGE_NOT_FOUND", "error": f"图片不存在或路径非法: {filename}"}, True)

    owners = db.find_sessions_for_attachment(target.name)
    if any(_is_session_final_only(s) for s in owners):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "filename": target.name,
            "error": "该图片归属于 final_only 隐私会话，拒绝外部读取。",
        }, True)

    raw = target.read_bytes()
    w, h = _probe_image_dimensions(target)
    mime, _ = mimetypes.guess_type(target.name)
    if not mime or not mime.startswith("image/"):
        mime = "image/png"
    b64 = base64.b64encode(raw).decode("ascii")
    meta_text = json.dumps({
        "ok": True,
        "filename": target.name,
        "width": w,
        "height": h,
        "mimeType": mime,
        "local_path": str(target),
        "url": f"/xcn_every_prompt/attachments/{target.name}",
    }, ensure_ascii=False)
    return [
        {"type": "image", "data": b64, "mimeType": mime},
        {"type": "text", "text": meta_text},
    ], False


def _tool_query_assets(
    args: Dict[str, Any],
    *,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    tag_dict: TagDictionary,
    wildcards: WildcardEngine,
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止查询本地资产",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    kind = str(args.get("kind") or "").strip().lower()
    query = str(args.get("query") or "")
    template = str(args.get("template") or "")
    try:
        seed = int(args.get("seed") or 0)
    except (TypeError, ValueError):
        seed = 0
    try:
        limit = max(1, min(200, int(args.get("limit", 30))))
    except (TypeError, ValueError):
        limit = 30

    if kind == "library":
        items = db.search_prompts(query=query, limit=limit)
        return _json_result({"ok": True, "kind": "library", "items": items, "count": len(items)}, False)
    if kind == "tags":
        items = tag_dict.search(query, limit=limit)
        return _json_result({"ok": True, "kind": "tags", "items": items, "count": len(items)}, False)
    if kind == "wildcards":
        items = wildcards.list_wildcards(query, limit=limit)
        return _json_result({"ok": True, "kind": "wildcards", "items": items, "count": len(items)}, False)
    if kind == "skills":
        skills = cfg_mgr.list_skills()
        if query.strip():
            ql = query.strip().casefold()
            skills = [
                s for s in skills
                if ql in str(s.get("id") or "").casefold()
                or ql in str(s.get("label") or "").casefold()
                or ql in str(s.get("description") or "").casefold()
                or ql in str(s.get("instruction") or "").casefold()
            ]
        skills = skills[:limit]
        return _json_result({"ok": True, "kind": "skills", "items": skills, "count": len(skills)}, False)
    if kind == "render_preview":
        tpl = template or query
        opt_sid = args.get("session_id")
        resolved_sid: Optional[str] = None
        if opt_sid is not None:
            resolved_sid, sess, err = _resolve_target_session(db, opt_sid)
            if err or not resolved_sid or not sess:
                return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)
            if _is_session_final_only(sess):
                return _json_result({
                    "ok": False,
                    "code": "PRIVACY_FINAL_ONLY",
                    "error": "该会话处于 final_only 模式，禁止外部结合会话历史预览。",
                }, True)
        try:
            rendered = pipeline.render_template(tpl, session_id=resolved_sid, seed=seed)
        except ValueError as exc:
            return _json_result({"ok": False, "code": "TEMPLATE_ERROR", "error": str(exc)}, True)
        return _json_result({"ok": True, "kind": "render_preview", "template": tpl, "seed": seed, "rendered": rendered}, False)

    return _json_result({"ok": False, "code": "INVALID_ASSET_KIND", "error": f"不支持的查询类型 kind={kind!r}"}, True)


async def _tool_post_message(
    args: Dict[str, Any],
    *,
    is_loopback: bool,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    broadcast_fn: Optional[Callable[[str, Dict[str, Any]], Any]],
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止外部写入消息",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    sid, sess, err = _resolve_target_session(db, args.get("session_id"))
    if err or not sid or not sess:
        return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)
    if _is_session_final_only(sess):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "session_id": sid,
            "error": "该会话处于 final_only 纯净终稿模式，禁止外部写入消息。",
        }, True)

    actor_name = str(args.get("actor_name") or "External AI").strip() or "External AI"
    protocol = str(args.get("protocol") or "MCP").strip() or "MCP"
    text = str(args.get("text") or "")
    muted_from_ctx = bool(args.get("muted_from_ctx", False))
    reply_to_raw = args.get("reply_to")
    reply_to: Optional[int] = None
    if reply_to_raw is not None:
        try:
            reply_to = int(reply_to_raw)
        except (TypeError, ValueError):
            return _json_result({"ok": False, "code": "INVALID_REPLY_TO", "error": "reply_to 必须为整数消息 ID。"}, True)
        parent_msg = db.get_message(reply_to)
        if not parent_msg or parent_msg.get("session_id") != sid:
            return _json_result({
                "ok": False,
                "code": "INVALID_REPLY_TO",
                "error": f"reply_to={reply_to} 不存在或不属于目标会话 {sid}。",
            }, True)

    raw_images = args.get("images")
    saved_atts: List[Dict[str, Any]] = []
    if raw_images is not None:
        if not isinstance(raw_images, list):
            return _json_result({"ok": False, "code": "INVALID_IMAGE", "error": "images 必须为数组。"}, True)
        is_local_host_client = is_loopback and authenticated_role is None
        decoded_items: List[Tuple[bytes, str]] = []
        for img_item in raw_images:
            try:
                decoded_items.append(_validate_and_decode_image_input(
                    img_item, is_local_host_client=is_local_host_client,
                ))
            except PermissionError as exc:
                return _json_result({"ok": False, "code": "REMOTE_LOCAL_PATH_FORBIDDEN", "error": str(exc)}, True)
            except Exception as exc:
                return _json_result({"ok": False, "code": "INVALID_IMAGE", "error": str(exc)}, True)
        for img_bytes, orig_name in decoded_items:
            saved_atts.append(pipeline.attachments.save_bytes(img_bytes, orig_name))

    if not text.strip() and not saved_atts:
        return _json_result({"ok": False, "code": "EMPTY_MESSAGE", "error": "消息文本与图片不能同时为空。"}, True)

    if authenticated_role is not None:
        role_id = str(authenticated_role["id"]).strip()
        bound_name = str(authenticated_role.get("name") or role_id).strip() or role_id
        claimed_name = str(args.get("actor_name") or "").strip()
        actor = {
            "id": f"mcp:{role_id}",
            "name": bound_name,
            "origin": "mcp",
            "protocol": "MCP",
        }
        msg_meta: Dict[str, Any] = {
            "engine": actor["id"],
            "model_used": bound_name,
            "replayable": False,
            "status": "ok",
            "source": "mcp",
            "mcp_role_id": role_id,
            "last_good_cache": {"text": text.strip(), "attachments": saved_atts},
        }
        if claimed_name and claimed_name != bound_name:
            msg_meta["claimed_actor_name"] = claimed_name
    else:
        slug = _slugify_actor(actor_name)
        actor = {
            "id": f"mcp:{slug}",
            "name": actor_name,
            "origin": "external",
            "protocol": protocol,
        }
        msg_meta = {
            "engine": actor["id"],
            "model_used": actor_name,
            "replayable": False,
            "status": "ok",
            "source": "mcp",
            "last_good_cache": {"text": text.strip(), "attachments": saved_atts},
        }
    msg = db.add_message(
        session_id=sid,
        kind="agent",
        actor=actor,
        raw_text="",
        rendered_text="",
        text=text.strip(),
        attachments=saved_atts,
        locked=True,
        reply_to=reply_to,
        muted_from_ctx=muted_from_ctx,
        meta=msg_meta,
    )
    await _maybe_call(
        broadcast_fn,
        "xcn.session_updated",
        {"session_id": sid, "reason": "mcp_post_message", "message_id": msg["id"], "seq": msg["seq"]},
    )
    return _json_result({
        "ok": True,
        "session_id": sid,
        "message": msg,
        "images": saved_atts,
    }, False)


def _check_mcp_message_ownership(
    msg: Dict[str, Any],
    *,
    is_loopback: bool,
    authenticated_role: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Enforce host vs per-role ownership consistently with REST `_check_message_actor`."""
    if is_loopback and authenticated_role is None:
        return None
    if authenticated_role is not None:
        expected_actor_id = f"mcp:{str(authenticated_role.get('id') or '').strip()}"
        if (msg.get("actor") or {}).get("id") == expected_actor_id:
            return None
    return {
        "ok": False,
        "code": "FORBIDDEN_ACTOR",
        "message_id": msg.get("id"),
        "error": "外部角色仅允许修改或删除其自身创建的消息。",
    }


async def _tool_update_message(
    args: Dict[str, Any],
    *,
    is_loopback: bool,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    broadcast_fn: Optional[Callable[[str, Dict[str, Any]], Any]],
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止外部修改消息",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    msg: Optional[Dict[str, Any]] = None
    sid: Optional[str] = None
    sess: Optional[Dict[str, Any]] = None

    raw_mid = args.get("message_id")
    raw_seq = args.get("seq")
    if raw_mid is not None:
        try:
            mid = int(raw_mid)
        except (TypeError, ValueError):
            return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "message_id 必须为整数。"}, True)
        msg = db.get_message(mid)
        if not msg:
            return _json_result({"ok": False, "code": "MESSAGE_NOT_FOUND", "error": f"未找到消息 ID={mid}。"}, True)
        sid = str(msg["session_id"])
        if args.get("session_id") is not None:
            req_sid, _, err = _resolve_target_session(db, args.get("session_id"))
            if err or req_sid != sid:
                return _json_result({"ok": False, "code": "MESSAGE_NOT_FOUND", "error": f"消息 ID={mid} 不属于指定会话。"}, True)
        sess = db.get_session(sid)
    elif raw_seq is not None:
        sid, sess, err = _resolve_target_session(db, args.get("session_id"))
        if err or not sid or not sess:
            return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)
        try:
            target_seq = int(raw_seq)
        except (TypeError, ValueError):
            return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "seq 必须为整数。"}, True)
        msg = next((m for m in db.list_messages(sid) if int(m.get("seq", -1)) == target_seq), None)
        if not msg:
            return _json_result({"ok": False, "code": "MESSAGE_NOT_FOUND", "error": f"会话 {sid} 中未找到消息 #{target_seq}。"}, True)
    else:
        return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "必须提供 message_id 或 seq。"}, True)

    if _is_session_final_only(sess):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "session_id": sid,
            "error": "该会话处于 final_only 纯净终稿模式，禁止外部修改消息。",
        }, True)

    denied_actor = _check_mcp_message_ownership(
        msg,
        is_loopback=is_loopback,
        authenticated_role=authenticated_role,
    )
    if denied_actor is not None:
        return _json_result(denied_actor, True)

    patch: Dict[str, Any] = {}
    if "text" in args and args["text"] is not None:
        new_text = str(args["text"]).strip()
        if not new_text and not (msg.get("attachments") or []):
            return _json_result({"ok": False, "code": "EMPTY_MESSAGE", "error": "无附件消息的文本不能为空。"}, True)
        if msg.get("kind") == "user":
            patch["raw_text"] = new_text
            patch["rendered_text"] = new_text
        patch["text"] = new_text
    if "muted_from_ctx" in args and args["muted_from_ctx"] is not None:
        patch["muted_from_ctx"] = bool(args["muted_from_ctx"])
    if "starred" in args and args["starred"] is not None:
        patch["starred"] = bool(args["starred"])

    if not patch:
        return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "未提供任何可更新字段（text / muted_from_ctx / starred）。"}, True)

    try:
        updated = db.update_message(int(msg["id"]), patch, mark_edited=("text" in patch))
    except ValueError as exc:
        return _json_result({"ok": False, "code": "INVALID_UPDATE", "error": str(exc)}, True)
    if not updated:
        return _json_result({"ok": False, "code": "MESSAGE_NOT_FOUND", "error": f"消息 ID={msg['id']} 不存在。"}, True)

    await _maybe_call(
        broadcast_fn,
        "xcn.session_updated",
        {"session_id": sid, "reason": "mcp_update_message", "message_id": updated["id"], "seq": updated["seq"]},
    )
    return _json_result({
        "ok": True,
        "session_id": sid,
        "message": updated,
        "assembled": pipeline.assemble_session_output(sid),
    }, False)


async def _tool_delete_message(
    args: Dict[str, Any],
    *,
    is_loopback: bool,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    broadcast_fn: Optional[Callable[[str, Dict[str, Any]], Any]],
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_read_post",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止外部删除消息",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    raw_ids: List[int] = []
    raw_seqs: List[int] = []
    if args.get("message_id") is not None:
        try:
            raw_ids.append(int(args["message_id"]))
        except (TypeError, ValueError):
            return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "message_id 必须为整数。"}, True)
    if args.get("message_ids") is not None:
        if not isinstance(args["message_ids"], list):
            return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "message_ids 必须为整数数组。"}, True)
        for v in args["message_ids"]:
            try:
                raw_ids.append(int(v))
            except (TypeError, ValueError):
                return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": f"无效的 message_id: {v!r}"}, True)
    if args.get("seq") is not None:
        try:
            raw_seqs.append(int(args["seq"]))
        except (TypeError, ValueError):
            return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "seq 必须为整数。"}, True)
    if args.get("seqs") is not None:
        if not isinstance(args["seqs"], list):
            return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": "seqs 必须为整数数组。"}, True)
        for v in args["seqs"]:
            try:
                raw_seqs.append(int(v))
            except (TypeError, ValueError):
                return _json_result({"ok": False, "code": "INVALID_ARGUMENT", "error": f"无效的 seq: {v!r}"}, True)

    if not raw_ids and not raw_seqs:
        return _json_result({
            "ok": False,
            "code": "INVALID_ARGUMENT",
            "error": "必须提供 message_id / message_ids / seq / seqs 中的至少一项。",
        }, True)

    # Resolve target session & collect all target message objects atomically before deleting
    sid: Optional[str] = None
    sess: Optional[Dict[str, Any]] = None
    explicit_sid = args.get("session_id")
    if explicit_sid is not None or raw_seqs:
        sid, sess, err = _resolve_target_session(db, explicit_sid)
        if err or not sid or not sess:
            return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)

    targets_by_id: Dict[int, Dict[str, Any]] = {}
    for mid in raw_ids:
        m = db.get_message(mid)
        if not m:
            return _json_result({"ok": False, "code": "MESSAGE_NOT_FOUND", "error": f"未找到消息 ID={mid}。"}, True)
        msid = str(m["session_id"])
        if sid is None:
            sid = msid
            sess = db.get_session(sid)
        elif msid != sid:
            return _json_result({
                "ok": False,
                "code": "CROSS_SESSION_DELETE",
                "error": f"消息 ID={mid} 属于会话 {msid}，与目标会话 {sid} 不一致。",
            }, True)
        targets_by_id[int(m["id"])] = m

    if raw_seqs and sid is not None:
        by_seq = {int(m["seq"]): m for m in db.list_messages(sid)}
        for seq_num in raw_seqs:
            m = by_seq.get(seq_num)
            if not m:
                return _json_result({
                    "ok": False,
                    "code": "MESSAGE_NOT_FOUND",
                    "error": f"会话 {sid} 中未找到消息 #{seq_num}。",
                }, True)
            targets_by_id[int(m["id"])] = m

    assert sid is not None
    if _is_session_final_only(sess):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "session_id": sid,
            "error": "该会话处于 final_only 纯净终稿模式，禁止外部删除消息。",
        }, True)

    targets = sorted(targets_by_id.values(), key=lambda m: int(m["seq"]))
    for m in targets:
        denied_actor = _check_mcp_message_ownership(
            m,
            is_loopback=is_loopback,
            authenticated_role=authenticated_role,
        )
        if denied_actor is not None:
            return _json_result(denied_actor, True)

    deleted_ids: List[int] = []
    deleted_seqs: List[int] = []
    for m in targets:
        mid = int(m["id"])
        if db.delete_message(mid):
            deleted_ids.append(mid)
            deleted_seqs.append(int(m["seq"]))

    await _maybe_call(
        broadcast_fn,
        "xcn.session_updated",
        {
            "session_id": sid,
            "reason": "mcp_delete_message",
            "deleted_ids": deleted_ids,
            "deleted_seqs": deleted_seqs,
        },
    )
    remaining = db.list_messages(sid)
    updated_sess = db.get_session(sid) or {}
    return _json_result({
        "ok": True,
        "session_id": sid,
        "deleted_ids": deleted_ids,
        "deleted_seqs": deleted_seqs,
        "remaining_count": len(remaining),
        "outputs": updated_sess.get("outputs") or [],
        "assembled": pipeline.assemble_session_output(sid),
    }, False)


async def _tool_bind_output(
    args: Dict[str, Any],
    *,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    pipeline: PromptPipeline,
    broadcast_fn: Optional[Callable[[str, Dict[str, Any]], Any]],
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_map",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
            action_desc="禁止外部修改输出端口映射",
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    sid, sess, err = _resolve_target_session(db, args.get("session_id"))
    if err or not sid or not sess:
        return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)
    if _is_session_final_only(sess):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "session_id": sid,
            "error": "该会话处于 final_only 纯净终稿模式，禁止外部修改输出端口。",
        }, True)

    port_name = str(args.get("port_name") or "prompt").strip() or "prompt"
    kind = str(args.get("kind") or "string").strip().lower()
    items = args.get("items")
    image_filename = args.get("image_filename")
    image_source = args.get("image_source")
    create_if_missing = bool(args.get("create_if_missing", True))
    turn_seq = args.get("turn_seq")
    turn_role = args.get("turn_role")

    if kind == "string" and isinstance(items, list):
        for item in items:
            if (
                isinstance(item, dict)
                and str(item.get("type") or "").lower() == "text"
                and item.get("source_turn_id") is None
                and item.get("source_message_id") is None
            ):
                try:
                    validate_prompt_template(str(item.get("content") or ""))
                except ValueError as exc:
                    return _json_result({"ok": False, "code": "TEMPLATE_ERROR", "error": str(exc)}, True)

    if kind == "image" and image_filename:
        p = pipeline.attachments.resolve_safe(str(image_filename))
        if p is None:
            return _json_result({"ok": False, "code": "IMAGE_NOT_FOUND", "error": f"绑定的图片附件不存在: {image_filename}"}, True)
        owners = db.find_sessions_for_attachment(p.name)
        if any(_is_session_final_only(s) for s in owners):
            return _json_result({
                "ok": False,
                "code": "PRIVACY_FINAL_ONLY",
                "filename": p.name,
                "error": "该图片归属于 final_only 隐私会话，禁止跨会话绑定。",
            }, True)
        image_filename = p.name

    try:
        updated_sess = db.bind_session_output(
            sid,
            port_name=port_name,
            kind=kind,
            items=items if isinstance(items, list) else None,
            image_filename=str(image_filename) if image_filename is not None else None,
            image_source=str(image_source) if image_source is not None else None,
            create_if_missing=create_if_missing,
            turn_seq=int(turn_seq) if turn_seq is not None else None,
            turn_role=str(turn_role) if turn_role is not None else None,
        )
    except ValueError as exc:
        msg = str(exc)
        code = "ANTI_DISCONNECT" if "ANTI_DISCONNECT" in msg else "INVALID_BINDING"
        return _json_result({"ok": False, "code": code, "error": msg}, True)

    await _maybe_call(
        broadcast_fn,
        "xcn.session_updated",
        {"session_id": sid, "reason": "mcp_bind_output", "port_name": port_name},
    )
    outputs = updated_sess.get("outputs") or []
    try:
        _require_capability("allow_read_post", cfg_mgr=cfg_mgr, authenticated_role=authenticated_role)
    except CapabilityDeniedError:
        return _json_result({"ok": True, "session_id": sid, "outputs_count": len(outputs)}, False)
    return _json_result({
        "ok": True,
        "session_id": sid,
        "outputs": outputs,
        "assembled": pipeline.assemble_session_output(sid),
    }, False)


async def _tool_run_workflow(
    args: Dict[str, Any],
    *,
    cfg_mgr: ConfigManager,
    db: PromptDatabase,
    broadcast_fn: Optional[Callable[[str, Dict[str, Any]], Any]],
    dispatch_remote_run_fn: Optional[Callable[[str, Dict[str, Any]], Any]],
    has_active_frontend_fn: Optional[Callable[[], bool]],
    get_focused_tab_id_fn: Optional[Callable[[str], str]] = None,
    authenticated_role: Optional[Dict[str, Any]] = None,
) -> Tuple[List[Dict[str, Any]], bool]:
    try:
        _require_capability(
            "allow_run",
            cfg_mgr=cfg_mgr,
            authenticated_role=authenticated_role,
        )
    except CapabilityDeniedError as exc:
        return _json_result(exc.to_payload(), True)

    sid, sess, err = _resolve_target_session(db, args.get("session_id"))
    if err or not sid or not sess:
        return _json_result(err or {"ok": False, "code": "SESSION_NOT_FOUND"}, True)
    if _is_session_final_only(sess):
        return _json_result({
            "ok": False,
            "code": "PRIVACY_FINAL_ONLY",
            "session_id": sid,
            "error": "该会话处于 final_only 纯净终稿模式，禁止外部远程触发执行。",
        }, True)

    wait_for_result = bool(args.get("wait_for_result", False))
    try:
        timeout_sec = max(1, min(600, int(args.get("timeout_sec", 120))))
    except (TypeError, ValueError):
        timeout_sec = 120

    if wait_for_result and has_active_frontend_fn is not None and not has_active_frontend_fn():
        return _json_result({
            "ok": False,
            "code": "NO_ACTIVE_FRONTEND",
            "session_id": sid,
            "error": "当前无任何活跃 ComfyUI 前端连接（WS/SSE），无法等待画布执行完成。",
            "hint": "请在浏览器打开 ComfyUI 画布保持连接，或设置 wait_for_result=false 仅异步派发。",
        }, True)

    run_id = f"run_{uuid.uuid4().hex[:12]}"
    target_tab_id = ""
    if callable(get_focused_tab_id_fn):
        try:
            target_tab_id = str(get_focused_tab_id_fn(sid) or "").strip()
        except Exception:
            target_tab_id = ""
    run_payload: Dict[str, Any] = {
        "run_id": run_id,
        "session_id": sid,
        "node_id": sess.get("focused_node_id") or "",
        "wait_for_result": wait_for_result,
        "timeout_sec": timeout_sec,
    }
    if target_tab_id:
        run_payload["target_tab_id"] = target_tab_id

    fut: Optional[asyncio.Future] = None
    if wait_for_result:
        fut = register_remote_run(run_id, asyncio.get_running_loop())

    try:
        if dispatch_remote_run_fn is not None:
            await _maybe_call(dispatch_remote_run_fn, run_id, run_payload)
        else:
            await _maybe_call(broadcast_fn, "xcn.remote_run", run_payload)
    except Exception as exc:
        if fut is not None:
            cancel_remote_run(run_id)
        return _json_result({"ok": False, "code": "DISPATCH_FAILED", "run_id": run_id, "error": str(exc)}, True)

    if not wait_for_result:
        return _json_result({
            "ok": True,
            "dispatched": True,
            "run_id": run_id,
            "session_id": sid,
            "node_id": sess.get("focused_node_id") or "",
        }, False)

    assert fut is not None
    try:
        completion = await asyncio.wait_for(fut, timeout=timeout_sec)
    except asyncio.TimeoutError:
        cancel_remote_run(run_id)
        return _json_result({
            "ok": False,
            "code": "RUN_TIMEOUT",
            "run_id": run_id,
            "session_id": sid,
            "error": f"等待画布远程执行结果超时（{timeout_sec}s）。",
        }, True)

    result_obj = dict(completion or {})
    result_obj.setdefault("run_id", run_id)
    result_obj.setdefault("session_id", sid)
    is_err = result_obj.get("ok") is False or bool(result_obj.get("error")) or bool(result_obj.get("code"))
    if "ok" not in result_obj:
        result_obj["ok"] = not is_err
    return _json_result(result_obj, bool(is_err))


def _json_result(payload: Dict[str, Any], is_error: bool) -> Tuple[List[Dict[str, Any]], bool]:
    return [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}], is_error


# ---------------------------------------------------------------------------
# Streamable HTTP JSON-RPC 2.0 Entrypoint
# ---------------------------------------------------------------------------

def _rpc_result(req_id: Any, result: Any) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str, data: Any = None) -> Dict[str, Any]:
    err: Dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": err}


async def handle_mcp_jsonrpc(
    payload: Any,
    *,
    is_loopback: bool = True,
    authenticated_role: Optional[Dict[str, Any]] = None,
    base_url: str = "",
    broadcast_fn: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    dispatch_remote_run_fn: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    has_active_frontend_fn: Optional[Callable[[], bool]] = None,
    get_focused_tab_id_fn: Optional[Callable[[str], str]] = None,
    config_manager: Optional[ConfigManager] = None,
    db: Optional[PromptDatabase] = None,
    pipeline: Optional[PromptPipeline] = None,
    tag_dict: Optional[TagDictionary] = None,
    wildcards: Optional[WildcardEngine] = None,
) -> Any:
    """Handle an MCP JSON-RPC 2.0 request (or batch); returns `None` for notifications."""
    if isinstance(payload, list):
        if not payload:
            return _rpc_error(None, -32600, "Invalid Request: empty batch")
        responses = []
        for item in payload:
            res = await handle_mcp_jsonrpc(
                item,
                is_loopback=is_loopback,
                authenticated_role=authenticated_role,
                base_url=base_url,
                broadcast_fn=broadcast_fn,
                dispatch_remote_run_fn=dispatch_remote_run_fn,
                has_active_frontend_fn=has_active_frontend_fn,
                get_focused_tab_id_fn=get_focused_tab_id_fn,
                config_manager=config_manager,
                db=db,
                pipeline=pipeline,
                tag_dict=tag_dict,
                wildcards=wildcards,
            )
            if res is not None:
                responses.append(res)
        return responses if responses else None

    if not isinstance(payload, dict):
        return _rpc_error(None, -32600, "Invalid Request: payload must be a JSON object")

    req_id = payload.get("id")
    has_id = "id" in payload
    method = str(payload.get("method") or "").strip()
    params = payload.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        return _rpc_error(req_id, -32602, "Invalid params: params must be an object") if has_id else None

    if not method:
        return _rpc_error(req_id, -32600, "Invalid Request: missing method") if has_id else None

    # Notifications (no id, or notifications/*)
    if method == "notifications/initialized" or (method.startswith("notifications/") and not has_id):
        return None

    if method == "initialize":
        req_ver = str(params.get("protocolVersion") or "").strip()
        proto_ver = req_ver if req_ver in SUPPORTED_PROTOCOL_VERSIONS else "2024-11-05"
        return _rpc_result(req_id, {
            "protocolVersion": proto_ver,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "xcn-every-prompt", "version": "1.0.0"},
            "instructions": (
                "Use xcn_list_sessions / xcn_get_session to inspect the active ComfyUI XCN Every Prompt session, "
                "xcn_post_message / xcn_update_message / xcn_delete_message to manage messages/images, "
                "xcn_bind_output to map outputs, and xcn_run_workflow to run."
            ),
        })

    if method == "ping":
        return _rpc_result(req_id, {})

    if method == "tools/list":
        cfg_mgr = config_manager or get_config_manager()
        disabled_tools = get_disabled_mcp_tools(cfg_mgr)
        enabled_tools = [t for t in MCP_TOOL_SCHEMAS if t["name"] not in disabled_tools]
        return _rpc_result(req_id, {"tools": enabled_tools})

    if method == "tools/call":
        tool_name = str(params.get("name") or "").strip()
        args = params.get("arguments")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            return _rpc_error(req_id, -32602, "Invalid params: arguments must be an object")

        cfg_mgr = config_manager or get_config_manager()
        database = db or get_database()
        pipe = pipeline or get_pipeline()
        td = tag_dict or get_tag_dictionary()
        wc = wildcards or get_wildcard_engine()

        known_tool_names = {t["name"] for t in MCP_TOOL_SCHEMAS}
        if tool_name in known_tool_names and tool_name in get_disabled_mcp_tools(cfg_mgr):
            content, is_err = _json_result({
                "ok": False,
                "code": "TOOL_DISABLED",
                "tool": tool_name,
                "error": f"MCP 工具 '{tool_name}' 已在角色设置中单独停用。",
                "hint": "请在「角色设置 -> MCP 工具」中重新启用该工具后再调用。",
            }, True)
            if not has_id:
                return None
            return _rpc_result(req_id, {"content": content, "isError": bool(is_err)})

        if tool_name == "xcn_list_sessions":
            content, is_err = _tool_list_sessions(
                args,
                cfg_mgr=cfg_mgr,
                db=database,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_get_session":
            content, is_err = _tool_get_session(
                args,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                base_url=base_url,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_read_image":
            content, is_err = _tool_read_image(
                args,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_query_assets":
            content, is_err = _tool_query_assets(
                args,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                tag_dict=td,
                wildcards=wc,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_post_message":
            content, is_err = await _tool_post_message(
                args,
                is_loopback=is_loopback,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                broadcast_fn=broadcast_fn,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_update_message":
            content, is_err = await _tool_update_message(
                args,
                is_loopback=is_loopback,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                broadcast_fn=broadcast_fn,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_delete_message":
            content, is_err = await _tool_delete_message(
                args,
                is_loopback=is_loopback,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                broadcast_fn=broadcast_fn,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_bind_output":
            content, is_err = await _tool_bind_output(
                args,
                cfg_mgr=cfg_mgr,
                db=database,
                pipeline=pipe,
                broadcast_fn=broadcast_fn,
                authenticated_role=authenticated_role,
            )
        elif tool_name == "xcn_run_workflow":
            content, is_err = await _tool_run_workflow(
                args,
                cfg_mgr=cfg_mgr,
                db=database,
                broadcast_fn=broadcast_fn,
                dispatch_remote_run_fn=dispatch_remote_run_fn,
                has_active_frontend_fn=has_active_frontend_fn,
                get_focused_tab_id_fn=get_focused_tab_id_fn,
                authenticated_role=authenticated_role,
            )
        else:
            return _rpc_error(req_id, -32602, f"Unknown tool: {tool_name}")

        if not has_id:
            return None
        return _rpc_result(req_id, {"content": content, "isError": bool(is_err)})

    if not has_id:
        return None
    return _rpc_error(req_id, -32601, f"Method not found: {method}")
