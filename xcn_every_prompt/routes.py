"""ComfyUI PromptServer aiohttp REST, MCP, and SSE routes for XCN Every Prompt."""

from __future__ import annotations

import asyncio
import base64
import functools
import hmac
import io
import json
import logging
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from .config import get_config_manager
from .database import (
    MessageUpdateConflict,
    get_database,
    is_temp_project_id,
    is_temp_session_id,
    sanitize_json_value,
)
from .echo import _get_comfy_dirs, record_echo_message
from .image_meta import (
    copy_png_bytes_to_windows_clipboard,
    encode_image_for_copy,
)
from .engines.llm_engine import get_llm_engine
from .engines.wd14_engine import get_wd14_engine
from .handoff import (
    build_session_snapshot,
    export_session_handoff_zip,
    import_session_handoff_zip,
    restore_session_snapshot,
)
from .llama_server_installer import get_install_state as get_llama_install_state, install_llama_server
from .lifecycle import get_lifecycle_manager
from .mcp_server import (
    ALLOWED_IMAGE_EXTS,
    ALLOWED_PIL_FORMATS,
    MAX_IMAGE_BYTES,
    PrivacyFinalOnlyError,
    build_llms_full_txt,
    build_llms_txt,
    build_session_context_md,
    handle_mcp_jsonrpc,
    list_mcp_tools_status,
    resolve_remote_run,
)
from .pipeline import ReplayContractError, derive_seed, get_pipeline, parse_composer_state
from .plugin_updater import get_plugin_git_status, sync_plugin_update
from .tag_sync import get_upstream_repos_status, sync_upstream_tag_repos
from .processors import (
    ProcessInput,
    ProcessOutput,
    SpeakOnlyProcessor,
    list_active_processors,
    list_custom_python_processors,
    resolve_processor,
    test_fn_processor,
)
from .tag_dict import get_tag_dictionary
from .template_engine import validate_prompt_template
from .wildcards import get_wildcard_engine
from .workflow_importer import extract_prompts_from_workflow
from .workflows_fs import (
    list_persisted_workflows,
    normalize_workflow_key,
    resolve_comfy_workflows_dir,
    resolve_workflow_file,
    workflow_display_name,
)
from .run_lifecycle import get_run_lifecycle_manager

logger = logging.getLogger("xcn_every_prompt.routes")


def _strict_json_dumps(data: Any) -> str:
    """Serialize strict RFC 8259 JSON so NaN/Infinity never break browser `res.json()`."""
    try:
        return json.dumps(data, allow_nan=False)
    except ValueError:
        return json.dumps(sanitize_json_value(data), allow_nan=False)

_ROUTES_REGISTERED = False
_realtime_broadcaster: Optional[Callable[..., None]] = None
_WEBAPP_DIR = Path(__file__).resolve().parent.parent / "webapp"


def emit_realtime_event(event_name: str, payload: Dict[str, Any], *, private_session: bool = False) -> None:
    """Broadcast a real-time event via the active PromptServer/SSE broadcaster if routes are registered."""
    fn = _realtime_broadcaster
    if callable(fn):
        try:
            fn(event_name, payload, private_session=private_session)
        except Exception as exc:
            logger.debug("emit_realtime_event(%s) failed: %s", event_name, exc)
_LOOPBACK_ADDRS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
_LOOPBACK_ORIGIN_HOSTS = {"localhost", "127.0.0.1", "::1"}
_PROXY_FORWARDING_HEADERS = (
    "X-Forwarded-For",
    "Forwarded",
    "X-Real-IP",
    "CF-Connecting-IP",
    "True-Client-IP",
)


def _has_proxy_forwarding_headers(request: Any) -> bool:
    headers = getattr(request, "headers", None)
    if not headers:
        return False
    return any(str(headers.get(h) or "").strip() for h in _PROXY_FORWARDING_HEADERS)


def _is_loopback_request(request: Any) -> bool:
    """Strictly inspect TCP peer address `request.remote` and reject proxied loopback requests."""
    remote = str(getattr(request, "remote", "") or "").strip()
    if remote not in _LOOPBACK_ADDRS:
        return False
    if _has_proxy_forwarding_headers(request):
        return False
    return True


def _extract_host_without_port(raw_host: str) -> str:
    h = (raw_host or "").strip().lower()
    if not h:
        return ""
    if h.startswith("["):
        end = h.find("]")
        return h[1:end] if end != -1 else h
    if h.count(":") == 1:
        return h.split(":", 1)[0]
    return h


def _is_session_final_only(sess: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(sess, dict):
        return False
    if str(sess.get("privacy_mode") or "").strip().lower() == "final_only":
        return True
    rcfg = sess.get("replay_config")
    if isinstance(rcfg, dict) and str(rcfg.get("privacy_mode") or "").strip().lower() == "final_only":
        return True
    return False


def _redact_mcp_roles(roles: List[Dict[str, Any]], *, is_loopback: bool) -> List[Dict[str, Any]]:
    copied = json.loads(json.dumps(roles))
    if not is_loopback:
        for role in copied:
            if isinstance(role, dict):
                for key in ("secret", "token"):
                    if role.get(key):
                        role[key] = "***"
    return copied


def _redact_config_for_response(cfg: Dict[str, Any], *, is_loopback: bool, is_authenticated: bool) -> Dict[str, Any]:
    out = json.loads(json.dumps(cfg))
    if not is_loopback or not is_authenticated:
        ext = out.get("external_access")
        if isinstance(ext, dict):
            tok = str(ext.get("bearer_token") or "")
            ext["bearer_token"] = "***" if tok else ""
            if isinstance(ext.get("mcp_roles"), list):
                ext["mcp_roles"] = _redact_mcp_roles(ext["mcp_roles"], is_loopback=False)
        paths_cfg = out.get("paths")
        if isinstance(paths_cfg, dict):
            if "llama_server_path" in paths_cfg:
                paths_cfg["llama_server_path"] = ""
            for key in (
                "extra_llm_dirs",
                "extra_tagger_dirs",
                "extra_wildcard_dirs",
                "extra_tag_csv_dirs",
                "extra_skill_dirs",
                "extra_rule_dirs",
                "extra_prompt_dirs",
            ):
                if key in paths_cfg:
                    paths_cfg[key] = []
        llm_cfg = out.get("llm")
        if isinstance(llm_cfg, dict) and isinstance(llm_cfg.get("profiles"), list):
            for prof in llm_cfg["profiles"]:
                if isinstance(prof, dict):
                    if prof.get("api_key"):
                        prof["api_key"] = "***"
                    for pkey in ("model_path", "mmproj_path"):
                        val = str(prof.get(pkey) or "").strip()
                        if val:
                            prof[pkey] = Path(val).name
                    if prof.get("base_url"):
                        prof["base_url"] = ""
    return out


def _redact_local_items(items: List[Dict[str, Any]], *, is_loopback: bool, path_keys: Tuple[str, ...]) -> List[Dict[str, Any]]:
    if is_loopback:
        return items
    copied = json.loads(json.dumps(items))
    for item in copied:
        if not isinstance(item, dict):
            continue
        for key in path_keys:
            val = str(item.get(key) or "").strip()
            if val:
                item[key] = Path(val).name
    return copied


def _redact_profiles_for_response(profiles: List[Dict[str, Any]], *, is_loopback: bool) -> List[Dict[str, Any]]:
    copied = json.loads(json.dumps(profiles))
    if not is_loopback:
        for prof in copied:
            if isinstance(prof, dict) and prof.get("api_key"):
                prof["api_key"] = "***"
    return copied


def _rerun_single_message(
    pipeline: Any,
    message_id: int,
    body: Dict[str, Any],
    *,
    on_stream: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> Tuple[Dict[str, Any], int]:
    """Rerun a single replayable `user` (Q Render) or `agent` (A Processor) message in-place."""
    def _emit(payload: Dict[str, Any]) -> None:
        if on_stream is None:
            return
        try:
            on_stream(payload)
        except Exception:
            pass

    db = pipeline.db
    msg = db.get_message(message_id)
    if not msg:
        return {"ok": False, "code": "MESSAGE_NOT_FOUND", "error": "Message not found"}, 404
    kind = str(msg.get("kind") or "")
    if kind not in ("agent", "user"):
        return {"ok": False, "code": "INVALID_MESSAGE_KIND", "error": "仅支持对用户输入（user）或角色回复（agent）消息执行单步重跑。"}, 400

    sid = msg["session_id"]
    mseq = int(msg["seq"])
    orig_meta = dict(msg.get("meta") or {})
    orig_edited = bool(orig_meta.get("edited", False))
    was_error = orig_meta.get("status") == "error"
    meta = dict(orig_meta)
    actor = msg.get("actor") or {}
    if meta.get("replayable") is False or actor.get("origin") in ("mcp", "external") or actor.get("protocol") == "MCP":
        return {"ok": False, "code": "NOT_REPLAYABLE", "error": "外部被动消息不支持本地单步重跑。"}, 400
    if orig_edited:
        return {"ok": False, "code": "FIXED_LOCKED", "error": "人工编辑过的气泡已固定锁定，不支持单步重跑。"}, 400

    all_msgs = db.list_messages(sid)
    s_prefix = [m for m in all_msgs if int(m["seq"]) < mseq]
    prefix_by_id = {int(m["id"]): m for m in s_prefix}
    prefix_by_seq = {int(m["seq"]): m for m in s_prefix}

    seed = int(body.get("seed") if body.get("seed") is not None else (meta.get("seed") or 0))
    sub_seed = derive_seed(seed, mseq)
    external_text = str(body.get("external_text") or "")
    state = parse_composer_state(body.get("composer_state"))
    cfg_replay = pipeline.config_manager.get().get("replay", {})
    max_images = int(cfg_replay.get("max_images", 8))

    if kind == "user":
        rt_start = time.perf_counter()
        try:
            q_res = pipeline._render_q(
                str(msg.get("raw_text") or ""),
                seed=sub_seed,
                external_text=external_text,
                session_messages=s_prefix,
                session_turns=db.project_turns_from_messages(s_prefix),
                structured_skills=True,
            )
            new_text = q_res["full_rendered_text"]
            out_obj = ProcessOutput(
                text=new_text,
                attachments=list(msg.get("attachments") or []),
                model_used=str(meta.get("model_used") or "direct"),
            )
            pipeline._check_output_guard(
                SpeakOnlyProcessor().spec,
                out_obj,
                max_images=max_images,
                cardinality="merge_all",
                is_image_only_user=(not str(msg.get("raw_text") or "").strip() and bool(msg.get("attachments"))),
            )
        except ReplayContractError as exc:
            return {
                **dict(exc.diagnostic),
                "session_id": sid,
                "failed_step": mseq,
                "failed_message_id": message_id,
                "messages": db.list_messages(sid),
            }, 422
        except Exception as exc:
            return {
                "ok": False,
                "code": "EXECUTION_ERROR",
                "error": str(exc),
                "session_id": sid,
                "failed_step": mseq,
                "failed_message_id": message_id,
                "messages": db.list_messages(sid),
            }, 422

        meta["skills"] = [{"id": s["id"], "label": s["label"]} for s in q_res["resolved_skills"]]
        meta["skill_instruction"] = q_res["skill_instruction"]
        meta["seed"] = sub_seed
        meta["elapsed_ms"] = round((time.perf_counter() - rt_start) * 1000)
        meta["status"] = "ok"
        meta["fallback_used"] = False
        meta["edited"] = False
        meta.pop("error_code", None)
        meta.pop("error_message", None)
        meta["last_good_cache"] = {"text": new_text, "attachments": list(msg.get("attachments") or [])}
        user_body_for_msg = new_text if meta.get("speak_only") else str(q_res.get("rendered_text") or new_text)
        patch = {
            "locked": bool(msg.get("locked", True)),
            "rendered_text": new_text,
            "text": user_body_for_msg,
            "meta": meta,
            "clear_meta_keys": ["error_code", "error_message"],
        }
        try:
            updated = db.update_message(
                message_id, patch, mark_edited=False, expected_updated_at=msg["updated_at"],
            )
        except MessageUpdateConflict as exc:
            return {
                "ok": False,
                "session_id": sid,
                "failed_step": mseq,
                "failed_message_id": message_id,
                "code": "CONCURRENT_CONFLICT",
                "error": str(exc),
                "messages": db.list_messages(sid),
            }, 409
        if updated is None:
            return {"ok": False, "code": "MESSAGE_NOT_FOUND", "error": "Message not found"}, 404
        assembled = pipeline.assemble_session_output(sid, composer_state=state, seed=seed, external_text=external_text)
        return {
            "ok": True,
            "cancelled": bool(patch and (patch.get("meta") or {}).get("stopped")),
            "session_id": sid,
            "message": updated,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "images": db.list_session_images(sid),
            "assembled": assembled,
        }, 200

    eng_str = str(meta.get("engine") or actor.get("id") or "llm:default")
    try:
        proc = resolve_processor(
            eng_str,
            pipeline.config_manager,
            wd14=pipeline.wd14,
            llm=pipeline.llm,
            db=db,
        )
    except ValueError as exc:
        return {"ok": False, "code": "INVALID_PROCESSOR", "error": str(exc)}, 400

    ib = msg.get("input_binding") or {}
    tf = ib.get("text_from")
    user_body = ""
    skill_inst = str(meta.get("skill_instruction") or "")
    resolved_skills = list(meta.get("skills") or [])
    raw_for_step = str(msg.get("raw_text") or "")

    ctx_up_to_seq = mseq - 1
    temp_files: List[Path] = []
    try:
        user_body, skill_inst, resolved_skills, raw_for_step, parent = (
            pipeline.resolve_agent_step_text_and_skills(
                msg,
                s_prefix,
                external_text=external_text,
            )
        )
        if parent is not None:
            ctx_up_to_seq = min(ctx_up_to_seq, max(0, int(parent["seq"]) - 1))

        cand_paths: List[Path] = []
        cand_atts: List[Dict[str, Any]] = []
        explicit_imgs_bound = isinstance(ib.get("images_from"), list) and len(ib["images_from"]) > 0
        if explicit_imgs_bound:
            cand_paths, cand_atts = pipeline._resolve_images_from_binding(
                ib["images_from"],
                s_prefix,
                persist_wired=False,
                temp_files=temp_files,
            )
        elif parent is not None:
            cand_paths, cand_atts = pipeline._collect_image_inputs(
                parent.get("attachments") or [],
                None,
                persist_wired_for_bubble=False,
                temp_files=temp_files,
            )

        step_cardinality = str(ib.get("image_cardinality") or proc.spec.image_cardinality)
        pt_start = time.perf_counter()

        failure = None
        patch: Optional[Dict[str, Any]] = None
        cancelled_empty = False
        stream_id = f"retry_{message_id}_{uuid.uuid4().hex[:6]}"
        _emit({
            "type": "agent_start",
            "stream_id": stream_id,
            "message_id": message_id,
            "seq": mseq,
            "engine": eng_str,
            "actor": proc.to_actor_dict(),
        })

        def _step_stream(ev: Dict[str, Any]) -> None:
            etype = ev.get("type")
            if etype == "stage":
                _emit({
                    "type": "agent_stage",
                    "stream_id": stream_id,
                    "message_id": message_id,
                    "engine": eng_str,
                    "stage": str(ev.get("stage") or "generating"),
                    **{k: v for k, v in ev.items() if k not in ("type", "stage")},
                })
            elif etype == "delta":
                _emit({
                    "type": "agent_delta",
                    "stream_id": stream_id,
                    "message_id": message_id,
                    "engine": eng_str,
                    "content": str(ev.get("content") or ""),
                    "reasoning": str(ev.get("reasoning") or ""),
                })

        try:
            adapted_paths, adapted_atts, card_notice = pipeline._adapt_images_for_processor(
                cand_paths,
                cand_atts,
                proc.spec,
                cardinality=step_cardinality,
                max_images=max_images,
                explicit_images_bound=explicit_imgs_bound,
            )
            hist_msgs, ctx_seqs = pipeline.build_llm_context_messages(
                sid,
                up_to_seq=ctx_up_to_seq,
                use_context=bool(meta.get("use_context", True)),
                context_message_ids=meta.get("context_message_ids"),
                messages_override=s_prefix,
                context_policy=proc.spec.context_policy,
                context_explicit_empty=bool(meta.get("context_explicit_empty", False)),
            )
            inp = ProcessInput(
                session_id=sid,
                rendered_text=user_body,
                full_rendered_text=user_body,
                raw_text=raw_for_step,
                skill_instruction=skill_inst,
                resolved_skills=resolved_skills,
                image_paths=adapted_paths,
                attachments=adapted_atts,
                history_messages=hist_msgs,
                context_seqs=ctx_seqs,
                seed=sub_seed,
                composer_state=state,
                input_binding=ib or None,
                extra_notice=card_notice,
                llm_task=str(meta.get("task") or "auto"),
                on_stream=_step_stream if on_stream is not None else None,
                cancel_event=cancel_event,
            )
            if proc.is_local_heavy():
                with pipeline._local_exec_lock:
                    out_res: ProcessOutput = proc.run(inp)
            else:
                out_res = proc.run(inp)

            out_res_meta = out_res.meta or {}
            is_cancelled = bool(out_res_meta.get("cancelled")) or (
                cancel_event is not None and cancel_event.is_set()
            )
            if is_cancelled and not str(out_res.text or "").strip() and not (out_res.attachments or []):
                cancelled_empty = True
                _emit({
                    "type": "agent_cancelled",
                    "stream_id": stream_id,
                    "message_id": message_id,
                    "engine": eng_str,
                    "has_partial": False,
                })
            else:
                if not is_cancelled:
                    pipeline._check_output_guard(
                        proc.spec,
                        out_res,
                        max_images=max_images,
                        cardinality=step_cardinality,
                    )

                meta["model_used"] = out_res.model_used or meta.get("model_used", "")
                meta["used_vision"] = out_res.used_vision
                meta["elapsed_ms"] = round((time.perf_counter() - pt_start) * 1000)
                meta["seed"] = sub_seed
                meta["context_seqs"] = ctx_seqs
                meta["status"] = "ok"
                meta["fallback_used"] = False
                meta["edited"] = orig_edited
                meta.pop("error_code", None)
                meta.pop("error_message", None)
                clear_keys = ["error_code", "error_message", "fanout_error"]
                if out_res_meta.get("reasoning"):
                    meta["reasoning"] = str(out_res_meta["reasoning"])
                else:
                    meta.pop("reasoning", None)
                    clear_keys.append("reasoning")
                if out_res_meta.get("load_ms") is not None:
                    meta["load_ms"] = int(out_res_meta["load_ms"])
                if out_res_meta.get("gen_ms") is not None:
                    meta["gen_ms"] = int(out_res_meta["gen_ms"])
                for timing_key in ("first_token_ms", "free_vram_ms", "image_prepare_ms"):
                    if out_res_meta.get(timing_key) is not None:
                        meta[timing_key] = int(out_res_meta[timing_key])
                    else:
                        meta.pop(timing_key, None)
                        clear_keys.append(timing_key)
                if out_res_meta.get("load_mode"):
                    meta["load_mode"] = str(out_res_meta["load_mode"])
                if out_res_meta.get("device"):
                    meta["device"] = str(out_res_meta["device"])
                else:
                    meta.pop("device", None)
                    clear_keys.append("device")
                if "vram_released" in out_res_meta:
                    meta["vram_released"] = bool(out_res_meta["vram_released"])
                else:
                    meta.pop("vram_released", None)
                    clear_keys.append("vram_released")
                if out_res_meta.get("cached_in_vram"):
                    meta["cached_in_vram"] = True
                else:
                    meta.pop("cached_in_vram", None)
                    clear_keys.append("cached_in_vram")
                if is_cancelled:
                    meta["stopped"] = True
                else:
                    meta.pop("stopped", None)
                    clear_keys.append("stopped")
                if out_res.notice:
                    meta["notice"] = out_res.notice
                else:
                    meta.pop("notice", None)
                    clear_keys.append("notice")
                if not is_cancelled:
                    meta["last_good_cache"] = {"text": out_res.text, "attachments": list(out_res.attachments or [])}

                patch = {
                    "locked": True if was_error else bool(msg.get("locked", True)),
                    "rendered_text": user_body,
                    "text": out_res.text,
                    "attachments": list(out_res.attachments or []),
                    "meta": meta,
                    "clear_meta_keys": clear_keys,
                }
        except ReplayContractError as exc:
            failure = dict(exc.diagnostic)
            if was_error:
                meta["status"] = "error"
                meta["error_code"] = failure.get("code") or "CONTRACT_ERROR"
                meta["error_message"] = str(exc)
                meta["edited"] = orig_edited
                patch = {"locked": False, "meta": meta}
        except Exception as exc:
            err_code = "MISSING_IMAGE" if "MISSING_IMAGE" in str(exc) else "EXECUTION_ERROR"
            if was_error:
                meta["status"] = "error"
                meta["error_code"] = err_code
                meta["error_message"] = str(exc)
                meta["edited"] = orig_edited
                patch = {"locked": False, "meta": meta}
            failure = {"ok": False, "code": err_code, "error": str(exc)}

        if cancelled_empty:
            assembled = pipeline.assemble_session_output(sid, composer_state=state, seed=seed, external_text=external_text)
            return {
                "ok": True,
                "cancelled": True,
                "session_id": sid,
                "message": msg,
                "messages": db.list_messages(sid),
                "turns": db.list_turns(sid),
                "images": db.list_session_images(sid),
                "assembled": assembled,
            }, 200

        if failure is not None and patch is None:
            return {
                **failure,
                "session_id": sid,
                "failed_step": mseq,
                "failed_message_id": message_id,
                "messages": db.list_messages(sid),
            }, 422

        assert patch is not None
        try:
            updated = db.update_message(
                message_id, patch, mark_edited=False, expected_updated_at=msg["updated_at"],
            )
        except MessageUpdateConflict as exc:
            return {
                "ok": False,
                "session_id": sid,
                "failed_step": mseq,
                "failed_message_id": message_id,
                "code": "CONCURRENT_CONFLICT",
                "error": str(exc),
                "messages": db.list_messages(sid),
            }, 409
        if updated is None:
            return {"ok": False, "code": "MESSAGE_NOT_FOUND", "error": "Message not found"}, 404
        if failure is not None:
            return {
                **failure,
                "session_id": sid,
                "failed_step": mseq,
                "failed_message_id": message_id,
                "messages": db.list_messages(sid),
            }, 422
        _emit({
            "type": "agent_done",
            "stream_id": stream_id,
            "message_id": message_id,
            "engine": eng_str,
            "message": updated,
        })
        assembled = pipeline.assemble_session_output(sid, composer_state=state, seed=seed, external_text=external_text)
        return {
            "ok": True,
            "cancelled": bool(patch and (patch.get("meta") or {}).get("stopped")),
            "session_id": sid,
            "message": updated,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "images": db.list_session_images(sid),
            "assembled": assembled,
        }, 200
    finally:
        for tf_path in temp_files:
            try:
                tf_path.unlink(missing_ok=True)
            except OSError:
                pass


_retry_failed_agent_message = _rerun_single_message


def register_routes(
    *,
    extra_comfy_input_dirs: Optional[List[Path]] = None,
    extra_comfy_workflows_dir: Optional[Path] = None,
) -> bool:
    """Register all `/xcn_every_prompt/*` endpoints on ComfyUI's PromptServer."""
    global _ROUTES_REGISTERED, _realtime_broadcaster
    if _ROUTES_REGISTERED:
        return True
    injected_input_dirs: List[Path] = [Path(d) for d in (extra_comfy_input_dirs or [])]
    injected_workflows_dir: Optional[Path] = Path(extra_comfy_workflows_dir) if extra_comfy_workflows_dir else None

    try:
        from aiohttp import web as _aiohttp_web  # type: ignore
        from server import PromptServer  # type: ignore
    except Exception as e:
        logger.debug("PromptServer/aiohttp unavailable (running outside ComfyUI): %s", e)
        return False

    class _SafeWeb:
        FileResponse = _aiohttp_web.FileResponse
        Request = _aiohttp_web.Request
        Response = _aiohttp_web.Response
        StreamResponse = _aiohttp_web.StreamResponse

        @staticmethod
        def json_response(data: Any = None, **kwargs: Any) -> Any:
            kwargs.setdefault("dumps", _strict_json_dumps)
            return _aiohttp_web.json_response(data, **kwargs)

    web = _SafeWeb

    server_inst = getattr(PromptServer, "instance", None)
    if server_inst is None or not hasattr(server_inst, "routes"):
        return False

    # Install ComfyUI full-run lifecycle hooks (execution_start / success / error / interrupted)
    get_run_lifecycle_manager().install_hooks(server_inst)

    raw_routes = server_inst.routes
    main_loop_ref: Dict[str, Optional[asyncio.AbstractEventLoop]] = {"loop": None}
    try:
        main_loop_ref["loop"] = asyncio.get_running_loop()
    except RuntimeError:
        main_loop_ref["loop"] = None

    sse_clients: Dict[asyncio.Queue, Tuple[bool, bool]] = {}
    active_streams: Dict[str, threading.Event] = {}
    ws_focus_sessions: Dict[str, Dict[str, Any]] = {}
    _focused_tab_by_session: Dict[str, str] = {}
    recently_deleted_sessions: Dict[str, float] = {}
    _DELETE_TOMBSTONE_TTL_SEC = 15.0

    def _is_recently_deleted(sid: str) -> bool:
        now = time.time()
        expired = [k for k, ts in recently_deleted_sessions.items() if (now - ts) > _DELETE_TOMBSTONE_TTL_SEC]
        for k in expired:
            recently_deleted_sessions.pop(k, None)
        ts = recently_deleted_sessions.get(sid)
        return ts is not None and (now - ts) <= _DELETE_TOMBSTONE_TTL_SEC

    def get_focused_tab_id(sid: str) -> str:
        return _focused_tab_by_session.get(sid, "")

    def _capture_running_loop() -> None:
        try:
            main_loop_ref["loop"] = asyncio.get_running_loop()
        except RuntimeError:
            pass

    def _validate_loopback_origin(request: web.Request, *, has_bearer_token: bool) -> Optional[web.Response]:
        host = str(getattr(request, "host", "") or "")
        if not has_bearer_token and host and _extract_host_without_port(host) not in _LOOPBACK_ORIGIN_HOSTS:
            return web.json_response(
                {"ok": False, "code": "FORBIDDEN_HOST", "error": "Forbidden: untrusted loopback Host header"},
                status=403,
            )
        origin_hdr = request.headers.get("Origin")
        if not origin_hdr:
            return None
        parsed = urlparse(origin_hdr.strip())
        origin_host = (parsed.hostname or "").strip().lower()
        if parsed.scheme not in ("http", "https") or origin_host not in _LOOPBACK_ORIGIN_HOSTS:
            return web.json_response(
                {"ok": False, "code": "FORBIDDEN_ORIGIN", "error": "Forbidden: cross-origin loopback request"},
                status=403,
            )
        return None

    def _authorize_request(request: web.Request) -> Optional[web.Response]:
        is_lb = _is_loopback_request(request)
        cfg_mgr = get_config_manager()
        ext = cfg_mgr.get().get("external_access", {})
        auth_hdr = str(request.headers.get("Authorization") or "").strip()
        parts = auth_hdr.split(maxsplit=1)
        provided = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else ""
        if not provided and request.path == "/xcn_every_prompt/events":
            provided = str(request.query.get("token") or "").strip()

        allow_remote = ext.get("allow_remote", False)
        if not provided and not is_lb and not allow_remote and not any(
            role.get("enabled", True) and role.get("allow_remote", False)
            for role in ext.get("mcp_roles", [])
        ):
            return _json_err("Remote access disabled", status=403)

        role = None
        if provided:
            try:
                role = cfg_mgr.authenticate_mcp_token(provided)
            except TypeError:
                # Role secrets are ASCII. A non-ASCII secret cannot match one.
                pass

        if role is not None:
            if not is_lb and not role.get("allow_remote", False):
                return web.json_response(
                    {"ok": False, "code": "REMOTE_FORBIDDEN_FOR_ROLE", "error": "Remote access disabled for this MCP role"},
                    status=403,
                )
        elif provided or not is_lb:
            expected = ext.get("bearer_token", "")
            if not provided or not expected or not hmac.compare_digest(
                provided.encode("utf-8", "surrogatepass"), expected.encode("utf-8", "surrogatepass")
            ):
                return web.json_response(
                    {"ok": False, "code": "UNAUTHORIZED", "error": "Unauthorized: Invalid Bearer token"},
                    status=401,
                )
            if not is_lb and not allow_remote:
                return _json_err("Remote access disabled", status=403)

        if is_lb:
            denied = _validate_loopback_origin(request, has_bearer_token=bool(provided))
            if denied is not None:
                return denied
            if (
                not provided
                and request.path == "/xcn_every_prompt/mcp"
                and not ext.get("allow_unauthenticated_loopback", True)
            ):
                return web.json_response(
                    {
                        "ok": False,
                        "code": "MCP_TOKEN_REQUIRED",
                        "error": "未开启本机回环匿名兼容开关，请提供角色 Bearer Token (xcn_<role_id>.<secret>)",
                    },
                    status=401,
                )
        request["xcn_mcp_role"] = role
        return None

    def _is_local_host_client(request: web.Request) -> bool:
        return _is_loopback_request(request) and request.get("xcn_mcp_role") is None

    def _deny_remote_admin(request: web.Request) -> Optional[web.Response]:
        if _is_local_host_client(request):
            return None
        return web.json_response(
            {"ok": False, "code": "ADMIN_LOCAL_ONLY", "error": "Host admin mutations require a local host client"},
            status=403,
        )

    def _check_remote_capability(request: web.Request, cap_key: str) -> Optional[web.Response]:
        default_val = cap_key != "allow_run"
        role = request.get("xcn_mcp_role")
        if role is not None:
            if role.get(cap_key, default_val):
                return None
            return web.json_response(
                {
                    "ok": False,
                    "code": "PERMISSION_DENIED",
                    "role_id": role["id"],
                    "error": f"{cap_key} is disabled for MCP role {role['id']}",
                },
                status=403,
            )
        if _is_loopback_request(request):
            return None
        ext = get_config_manager().get().get("external_access", {})
        if not ext.get(cap_key, default_val):
            return web.json_response(
                {"ok": False, "code": "PERMISSION_DENIED", "error": f"{cap_key} is disabled for remote callers"},
                status=403,
            )
        return None

    def _check_remote_privacy(request: web.Request, session_id: str) -> Optional[web.Response]:
        norm_sid = str(session_id or "").strip() or "default"
        if _is_local_host_client(request):
            return None
        sess = get_database().get_session(norm_sid)
        if sess is not None and _is_session_final_only(sess):
            return web.json_response(
                {
                    "ok": False,
                    "code": "PRIVACY_FINAL_ONLY",
                    "session_id": norm_sid,
                    "error": "该会话处于 final_only 纯净终稿隐私模式，禁止外部访问。",
                },
                status=403,
            )
        return None

    def _remote_can_read_post(request: web.Request) -> bool:
        role = request.get("xcn_mcp_role")
        if role is not None:
            return bool(role.get("allow_read_post", True))
        if _is_loopback_request(request):
            return True
        return bool(get_config_manager().get().get("external_access", {}).get("allow_read_post", True))

    def _resolve_sid(raw_sid: Any) -> str:
        norm_sid = str(raw_sid or "").strip() or "default"
        return get_database().resolve_session_id(norm_sid) or norm_sid

    def _check_attachment_privacy(
        request: web.Request, sid: Optional[str], *attachment_lists: Any, input_binding: Any = None,
    ) -> Optional[web.Response]:
        if _is_local_host_client(request):
            return None
        references = [
            item for items in attachment_lists if isinstance(items, list) for item in items
        ]
        sources = input_binding.get("images_from") if isinstance(input_binding, dict) else None
        if isinstance(sources, list):
            bound = [
                src for src in sources if isinstance(src, dict)
                and str(src.get("type") or "").lower() in ("attachment", "message")
            ]
            references.extend(bound)
            message_sources = [src for src in bound if str(src["type"]).lower() == "message"]
            if message_sources and sid and get_database().get_session(sid):
                paths, attachments = get_pipeline()._resolve_images_from_binding(
                    message_sources, get_database().list_messages(sid),
                )
                references.extend(attachments)
                references.extend(path.name for path in paths)
        if not references:
            return None
        store = get_pipeline().attachments
        db = get_database()
        filenames = {
            Path(str((item.get("filename") if isinstance(item, dict) else item) or "")).name
            for item in references
        }
        for filename in filenames - {""}:
            target = store.resolve_safe(filename)
            names = {filename, target.name} if target is not None else {filename}
            if any(_is_session_final_only(owner) for name in names for owner in db.find_sessions_for_attachment(name)):
                return web.json_response(
                    {"ok": False, "code": "PRIVACY_PROTECTED", "error": "该图片归属于 final_only 隐私会话。"},
                    status=403,
                )
        return None

    def _request_actor(request: web.Request) -> Optional[Dict[str, Any]]:
        role = request.get("xcn_mcp_role")
        if role is None:
            return None
        return {"id": f"mcp:{role['id']}", "name": role["name"], "origin": "mcp", "protocol": "MCP"}

    def _check_message_actor(request: web.Request, msg: Dict[str, Any], sid: str) -> Optional[web.Response]:
        same_session = msg["session_id"] == sid
        if _is_local_host_client(request):
            return None if same_session else _json_err("Message not found in this session", status=404)
        actor = _request_actor(request)
        if same_session and actor and (msg.get("actor") or {}).get("id") == actor["id"]:
            return None
        return web.json_response(
            {"ok": False, "code": "FORBIDDEN_ACTOR", "error": "External clients may only modify their own messages"},
            status=403,
        )

    def _active_frontend_count() -> int:
        return sum(is_local_host for is_local_host, _ in sse_clients.values()) + len(
            getattr(server_inst, "sockets", None) or {}
        )

    def _has_active_frontend() -> bool:
        return _active_frontend_count() > 0

    def broadcast_event(event_name: str, payload: Dict[str, Any], *, private_session: bool = False) -> None:
        out_payload = dict(payload or {})
        out_payload.setdefault("event_id", uuid.uuid4().hex)
        out_payload.setdefault("ts", time.time())

        send_sync = getattr(server_inst, "send_sync", None)
        if callable(send_sync):
            try:
                send_sync(event_name, out_payload)
            except Exception as exc:
                logger.debug("send_sync(%s) failed: %s", event_name, exc)

        if not sse_clients:
            return

        def _push() -> None:
            subscribers = list(sse_clients.items())
            sid = out_payload.get("session_id")
            private = private_session
            if not private and sid and any(not local and can_read for _, (local, can_read) in subscribers):
                private = _is_session_final_only(get_database().get_session(str(sid)))
            for q, (is_local_host, can_read_post) in subscribers:
                if not is_local_host and (not can_read_post or private):
                    continue
                try:
                    q.put_nowait((event_name, out_payload))
                except asyncio.QueueFull:
                    pass

        loop = main_loop_ref.get("loop")
        if loop is not None and not loop.is_closed():
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                _push()
            else:
                try:
                    loop.call_soon_threadsafe(_push)
                except RuntimeError:
                    pass

    _realtime_broadcaster = broadcast_event

    class _GuardedRoutes:
        def __init__(self, target):
            self._target = target

        @staticmethod
        def _wrap(fn):
            @functools.wraps(fn)
            async def _handler(request):
                _capture_running_loop()
                denied = _authorize_request(request)
                if denied is not None:
                    return denied
                return await fn(request)

            return _handler

        def get(self, path: str, **kwargs):
            def _dec(fn):
                return self._target.get(path, **kwargs)(self._wrap(fn))

            return _dec

        def post(self, path: str, **kwargs):
            def _dec(fn):
                return self._target.post(path, **kwargs)(self._wrap(fn))

            return _dec

        def put(self, path: str, **kwargs):
            def _dec(fn):
                return self._target.put(path, **kwargs)(self._wrap(fn))

            return _dec

        def patch(self, path: str, **kwargs):
            def _dec(fn):
                return self._target.patch(path, **kwargs)(self._wrap(fn))

            return _dec

        def delete(self, path: str, **kwargs):
            def _dec(fn):
                return self._target.delete(path, **kwargs)(self._wrap(fn))

            return _dec

    routes = _GuardedRoutes(raw_routes)

    def _json_err(msg: str, status: int = 400):
        return web.json_response({"ok": False, "error": msg}, status=status)

    async def _read_json(request) -> Dict[str, Any]:
        try:
            data = await request.json()
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _base_url(request) -> str:
        host = str(getattr(request, "host", "") or "").strip()
        scheme = str(getattr(request, "scheme", "http") or "http").strip()
        return f"{scheme}://{host}" if host else ""

    # --- MCP Streamable HTTP & Discovery Endpoints ---

    @routes.post("/xcn_every_prompt/mcp")
    async def ep_mcp_post(request):
        try:
            raw_text = await request.text()
            payload = json.loads(raw_text) if raw_text.strip() else {}
        except Exception as exc:
            return web.json_response(
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
                status=400,
            )

        resp_obj = await handle_mcp_jsonrpc(
            payload,
            is_loopback=_is_loopback_request(request),
            authenticated_role=request.get("xcn_mcp_role"),
            base_url=_base_url(request),
            broadcast_fn=broadcast_event,
            dispatch_remote_run_fn=lambda _rid, data: broadcast_event("xcn.remote_run", data),
            has_active_frontend_fn=_has_active_frontend,
            get_focused_tab_id_fn=get_focused_tab_id,
        )
        if resp_obj is None:
            return web.Response(status=202)
        return web.json_response(resp_obj)

    @routes.get("/xcn_every_prompt/llms.txt")
    async def ep_llms_txt(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        txt = build_llms_txt(base_url=_base_url(request))
        return web.Response(text=txt, content_type="text/plain", charset="utf-8")

    @routes.get("/xcn_every_prompt/llms-full.txt")
    async def ep_llms_full_txt(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        txt = build_llms_full_txt(base_url=_base_url(request))
        return web.Response(text=txt, content_type="text/plain", charset="utf-8")

    @routes.get("/xcn_every_prompt/sessions/{id_or_alias}/context.md")
    async def ep_session_context_md(request):
        sid = _resolve_sid(request.match_info.get("id_or_alias", ""))
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        include_muted = request.query.get("include_muted", "").lower() in ("1", "true", "yes")
        try:
            md = build_session_context_md(sid, include_muted=include_muted, base_url=_base_url(request))
            return web.Response(text=md, content_type="text/markdown", charset="utf-8")
        except PrivacyFinalOnlyError as exc:
            return web.json_response({"ok": False, "code": "PRIVACY_FINAL_ONLY", "error": str(exc)}, status=403)
        except KeyError:
            return web.json_response({"ok": False, "code": "SESSION_NOT_FOUND", "error": f"Session not found: {sid}"}, status=404)

    # --- SSE Live Events & Remote Run Callback ---

    @routes.get("/xcn_every_prompt/events")
    async def ep_events_sse(request):
        q: asyncio.Queue = asyncio.Queue(maxsize=128)
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        await resp.prepare(request)
        sse_clients[q] = (_is_local_host_client(request), _remote_can_read_post(request))
        try:
            await resp.write(b'event: connected\ndata: {"ok": true}\n\n')
            while True:
                try:
                    event_name, payload = await asyncio.wait_for(q.get(), timeout=20.0)
                    msg = f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    await resp.write(msg)
                except asyncio.TimeoutError:
                    await resp.write(b": keepalive\n\n")
        except (asyncio.CancelledError, ConnectionResetError, Exception):
            pass
        finally:
            sse_clients.pop(q, None)
        return resp

    @routes.post("/xcn_every_prompt/remote_run/complete")
    @routes.post("/xcn_every_prompt/composer/run_complete")
    async def ep_remote_run_complete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        run_id = str(body.get("run_id") or "").strip()
        if not run_id:
            return _json_err("Missing run_id", status=400)
        resolved = resolve_remote_run(run_id, body)
        return web.json_response({"ok": True, "resolved": resolved, "run_id": run_id})

    def _redact_lifecycle_for_client(status: Dict[str, Any], *, is_local: bool) -> Dict[str, Any]:
        if is_local or not isinstance(status, dict):
            return status
        out = dict(status)
        warm = out.get("ram_warm_models")
        if isinstance(warm, list):
            out["ram_warm_models"] = [
                {k: v for k, v in item.items() if k != "path"} if isinstance(item, dict) else item
                for item in warm
            ]
        return out

    # --- System Status & VRAM Lifecycle ---

    @routes.get("/xcn_every_prompt/status")
    async def ep_status(request):
        cfg_mgr = get_config_manager()
        db = get_database()
        lc = get_lifecycle_manager()
        td = get_tag_dictionary()
        wc = get_wildcard_engine()
        is_local = _is_local_host_client(request)

        def _collect():
            db_stats = db.stats()
            tag_stats = td.stats()
            if not is_local:
                db_stats = {
                    k: v for k, v in db_stats.items() if k not in ("db_path", "rules_dir", "prompts_dir")
                }
                tag_stats = {
                    k: v for k, v in tag_stats.items() if k not in ("db_path", "tags_dir", "custom_tags_file", "sources")
                }
            return {
                "ok": True,
                "lifecycle": _redact_lifecycle_for_client(lc.status(), is_local=is_local),
                "db": db_stats,
                "tags": tag_stats,
                "wildcards_count": len(wc.scan()),
                "tagger_models_count": len(cfg_mgr.discover_tagger_models()),
                "llm_models_count": len(cfg_mgr.discover_llm_models()),
                "comfy_root": str(cfg_mgr.comfy_root) if (is_local and cfg_mgr.comfy_root) else "",
                "directories": cfg_mgr.get_directories_summary() if is_local else {},
                "active_frontends": _active_frontend_count(),
            }

        return web.json_response(await asyncio.to_thread(_collect))

    @routes.post("/xcn_every_prompt/vram/unload")
    async def ep_vram_unload(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        include_comfy = bool(body.get("include_comfy", True))
        clear_ram = bool(body.get("clear_ram", False))
        status = await asyncio.to_thread(
            get_lifecycle_manager().unload_all,
            include_comfy=include_comfy,
            clear_ram=clear_ram,
        )
        return web.json_response({"ok": True, "lifecycle": status})

    async def _run_sse_stream(
        request: web.Request,
        *,
        stream_token: str,
        worker_fn: Callable[[Callable[[Dict[str, Any]], None], threading.Event], Tuple[str, Dict[str, Any]]],
    ) -> web.StreamResponse:
        if stream_token in active_streams:
            return web.json_response(
                {"ok": False, "code": "STREAM_TOKEN_IN_USE", "error": "stream_token is already active"},
                status=409,
            )
        resp = web.StreamResponse(
            status=200,
            reason="OK",
            headers={
                "Content-Type": "text/event-stream; charset=utf-8",
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
        # Reserve before the first await so a second request cannot steal this token.
        cancel_event = threading.Event()
        active_streams[stream_token] = cancel_event
        try:
            await resp.prepare(request)
        except BaseException:
            active_streams.pop(stream_token, None)
            raise
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def _push(kind: str, payload: Dict[str, Any]) -> None:
            if not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(q.put_nowait, (kind, payload))
                except RuntimeError:
                    pass

        def _on_stream(ev: Dict[str, Any]) -> None:
            _push("event", ev)

        def _worker() -> None:
            try:
                final_kind, final_payload = worker_fn(_on_stream, cancel_event)
                _push(final_kind, final_payload)
            except ReplayContractError as e:
                _push("error", {"status": 422, **e.diagnostic})
            except Exception as e:
                logger.exception("SSE streaming worker failed")
                _push("error", {
                    "ok": False,
                    "error": str(e),
                    "status": 400 if isinstance(e, ValueError) else 500,
                })

        worker_task = asyncio.create_task(asyncio.to_thread(_worker))
        last_write = time.monotonic()
        try:
            ready_frame = f"event: ready\ndata: {json.dumps({'stream_token': stream_token}, ensure_ascii=False)}\n\n".encode("utf-8")
            await resp.write(ready_frame)
            last_write = time.monotonic()
            while True:
                try:
                    kind, payload = await asyncio.wait_for(q.get(), timeout=0.5)
                except asyncio.TimeoutError:
                    transport = request.transport
                    if transport is None or transport.is_closing():
                        cancel_event.set()
                        break
                    if time.monotonic() - last_write >= 15.0:
                        await resp.write(b": keepalive\n\n")
                        last_write = time.monotonic()
                    continue
                if kind == "event":
                    ev_name = str(payload.get("type") or "message")
                    frame = f"event: {ev_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    await resp.write(frame)
                    last_write = time.monotonic()
                else:
                    frame = f"event: {kind}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8")
                    await resp.write(frame)
                    break
        except (asyncio.CancelledError, ConnectionResetError, Exception):
            cancel_event.set()
        finally:
            if active_streams.get(stream_token) is cancel_event:
                active_streams.pop(stream_token, None)
            if not worker_task.done():
                cancel_event.set()
                try:
                    await asyncio.wait_for(asyncio.shield(worker_task), timeout=5.0)
                except Exception:
                    pass
            try:
                await resp.write_eof()
            except Exception:
                pass
        return resp

    @routes.post("/xcn_every_prompt/stream/cancel")
    async def ep_stream_cancel(request):
        denied = _check_remote_capability(request, "allow_run")
        if denied is not None:
            return denied
        body = await _read_json(request)
        token = str(body.get("stream_token") or "").strip()
        ev = active_streams.get(token) if token else None
        if ev is not None:
            ev.set()
            return web.json_response({"ok": True, "cancelled": True})
        return web.json_response({"ok": True, "cancelled": False})

    # --- Config & Model Discovery ---

    def _config_response(cfg_mgr, cfg, *, is_loopback: bool):
        return web.json_response({
            "ok": True,
            "config": _redact_config_for_response(cfg, is_loopback=is_loopback, is_authenticated=True),
            "directories": cfg_mgr.get_directories_summary() if is_loopback else {},
            "llama_server": (
                cfg_mgr.get_llama_server_status()
                if is_loopback
                else {"found": bool(cfg_mgr.get_llama_server_status().get("found"))}
            ),
            "skills": _redact_local_items(
                cfg_mgr.list_skills(),
                is_loopback=is_loopback,
                path_keys=("file_path",),
            ),
            "processors": list_active_processors(cfg_mgr, db=get_database()),
            "mcp_roles": _redact_mcp_roles(cfg_mgr.list_mcp_roles(), is_loopback=is_loopback),
            "mcp_tools": list_mcp_tools_status(cfg_mgr),
            "custom_python_processors": _redact_local_items(
                list_custom_python_processors(cfg_mgr),
                is_loopback=is_loopback,
                path_keys=("path", "file", "source_path"),
            ),
            "llm_models": _redact_local_items(
                cfg_mgr.discover_llm_models(),
                is_loopback=is_loopback,
                path_keys=("path", "mmproj_path"),
            ),
            "tagger_models": _redact_local_items(
                cfg_mgr.discover_tagger_models(),
                is_loopback=is_loopback,
                path_keys=("path", "csv_path", "config_path"),
            ),
        })

    @routes.get("/xcn_every_prompt/config")
    async def ep_get_config(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        is_lb = _is_local_host_client(request)
        payload = await asyncio.to_thread(
            lambda: {
                "ok": True,
                "config": _redact_config_for_response(cfg_mgr.get(), is_loopback=is_lb, is_authenticated=True),
                "directories": cfg_mgr.get_directories_summary() if is_lb else {},
                "llama_server": (
                    cfg_mgr.get_llama_server_status()
                    if is_lb
                    else {"found": bool(cfg_mgr.get_llama_server_status().get("found"))}
                ),
                "skills": _redact_local_items(
                    cfg_mgr.list_skills(),
                    is_loopback=is_lb,
                    path_keys=("file_path",),
                ),
                "processors": list_active_processors(cfg_mgr, db=get_database()),
                "mcp_roles": _redact_mcp_roles(cfg_mgr.list_mcp_roles(), is_loopback=is_lb),
                "mcp_tools": list_mcp_tools_status(cfg_mgr),
                "custom_python_processors": _redact_local_items(
                    list_custom_python_processors(cfg_mgr),
                    is_loopback=is_lb,
                    path_keys=("path", "file", "source_path"),
                ),
                "llm_models": _redact_local_items(
                    cfg_mgr.discover_llm_models(),
                    is_loopback=is_lb,
                    path_keys=("path", "mmproj_path"),
                ),
                "tagger_models": _redact_local_items(
                    cfg_mgr.discover_tagger_models(),
                    is_loopback=is_lb,
                    path_keys=("path", "csv_path", "config_path"),
                ),
            }
        )
        return web.json_response(payload)

    @routes.post("/xcn_every_prompt/config")
    async def ep_post_config(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        raw_patch = body.get("config") if isinstance(body.get("config"), dict) else body
        patch = json.loads(json.dumps(raw_patch)) if isinstance(raw_patch, dict) else {}

        regen_token = bool(body.get("regenerate_bearer_token"))
        if isinstance(patch.get("external_access"), dict) and "regenerate_bearer_token" in patch["external_access"]:
            regen_token = regen_token or bool(patch["external_access"].pop("regenerate_bearer_token"))
        if "regenerate_bearer_token" in patch:
            patch.pop("regenerate_bearer_token", None)

        cfg_mgr = get_config_manager()
        try:
            updated = cfg_mgr.update(patch)
        except ValueError as exc:
            return _json_err(str(exc), status=400)
        if regen_token:
            cfg_mgr.ensure_bearer_token(force_regenerate=True)
            updated = cfg_mgr.get()
        if "paths" in patch:
            get_wildcard_engine().scan(force=True)
        return _config_response(cfg_mgr, updated, is_loopback=_is_loopback_request(request))

    # --- MCP Role & Tool Management ---

    @routes.get("/xcn_every_prompt/mcp_tools")
    async def ep_mcp_tools_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        return web.json_response({"ok": True, "items": list_mcp_tools_status(cfg_mgr)})

    @routes.get("/xcn_every_prompt/plugin/update_status")
    async def ep_plugin_update_status(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        check_remote = str(request.query.get("check_remote") or "").strip().lower() in ("1", "true", "yes")
        info = await asyncio.to_thread(get_plugin_git_status, check_remote=check_remote)
        return web.json_response(info)

    @routes.post("/xcn_every_prompt/plugin/update")
    async def ep_plugin_update(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        result = await asyncio.to_thread(sync_plugin_update)
        status_code = 200 if result.get("ok") else 400
        return web.json_response(result, status=status_code)

    @routes.get("/xcn_every_prompt/mcp_roles")
    async def ep_mcp_roles_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        return web.json_response({
            "ok": True,
            "items": _redact_mcp_roles(cfg_mgr.list_mcp_roles(), is_loopback=_is_local_host_client(request)),
        })

    @routes.post("/xcn_every_prompt/mcp_roles")
    async def ep_mcp_roles_create(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        cfg_mgr = get_config_manager()
        try:
            role = cfg_mgr.create_mcp_role(
                name=body.get("name", ""),
                role_id=body.get("id") or body.get("role_id", ""),
                allow_remote=body.get("allow_remote", False),
                allow_read_post=body.get("allow_read_post", True),
                allow_map=body.get("allow_map", True),
                allow_run=body.get("allow_run", False),
                enabled=body.get("enabled", True),
                description=body.get("description", ""),
            )
        except ValueError as exc:
            return _json_err(str(exc), status=400)
        return web.json_response({"ok": True, "item": role, "items": cfg_mgr.list_mcp_roles()})

    @routes.put("/xcn_every_prompt/mcp_roles/{id}")
    async def ep_mcp_roles_update(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        cfg_mgr = get_config_manager()
        try:
            updated = cfg_mgr.update_mcp_role(request.match_info["id"], body)
        except ValueError as exc:
            return _json_err(str(exc), status=400)
        if updated is None:
            return _json_err("MCP role not found", status=404)
        return web.json_response({"ok": True, "item": updated, "items": cfg_mgr.list_mcp_roles()})

    @routes.post("/xcn_every_prompt/mcp_roles/{id}/rotate")
    async def ep_mcp_roles_rotate(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        updated = cfg_mgr.rotate_mcp_role_secret(request.match_info["id"])
        if updated is None:
            return _json_err("MCP role not found", status=404)
        return web.json_response({"ok": True, "item": updated, "items": cfg_mgr.list_mcp_roles()})

    @routes.delete("/xcn_every_prompt/mcp_roles/{id}")
    async def ep_mcp_roles_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        deleted = cfg_mgr.delete_mcp_role(request.match_info["id"])
        return web.json_response({"ok": True, "deleted": deleted, "items": cfg_mgr.list_mcp_roles()})

    # --- Skill Management ---

    @routes.get("/xcn_every_prompt/skills")
    async def ep_skills_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        is_lb = _is_local_host_client(request)
        return web.json_response({
            "ok": True,
            "items": _redact_local_items(cfg_mgr.list_skills(), is_loopback=is_lb, path_keys=("file_path",)),
            "skills_dir": str(cfg_mgr.skills_dir) if is_lb else "",
        })

    @routes.post("/xcn_every_prompt/skills")
    async def ep_skills_upsert(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        cfg_mgr = get_config_manager()
        try:
            item = cfg_mgr.upsert_skill(
                skill_id=body.get("id", ""),
                label=body.get("label", ""),
                description=body.get("description", ""),
                instruction=body.get("instruction", ""),
            )
        except ValueError as exc:
            return _json_err(str(exc), status=400)
        return web.json_response({"ok": True, "item": item, "items": cfg_mgr.list_skills()})

    @routes.post("/xcn_every_prompt/skills/{id}/reset")
    async def ep_skills_reset(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        item = cfg_mgr.reset_skill(request.match_info["id"])
        if item is None:
            return _json_err("Skill not found", status=404)
        return web.json_response({"ok": True, "item": item, "items": cfg_mgr.list_skills()})

    @routes.delete("/xcn_every_prompt/skills/{id}")
    async def ep_skills_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        try:
            deleted = cfg_mgr.delete_skill(request.match_info["id"])
        except ValueError as exc:
            return _json_err(str(exc), status=400)
        return web.json_response({"ok": True, "deleted": deleted, "items": cfg_mgr.list_skills()})

    @routes.get("/xcn_every_prompt/models/llm")
    async def ep_models_llm(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        cfg = cfg_mgr.get()
        models = await asyncio.to_thread(cfg_mgr.discover_llm_models)
        return web.json_response({
            "ok": True,
            "models": models,
            "profiles": _redact_profiles_for_response(cfg["llm"]["profiles"], is_loopback=_is_local_host_client(request)),
            "default_profile": cfg["llm"]["default_profile"],
        })

    @routes.get("/xcn_every_prompt/models/tagger")
    async def ep_models_tagger(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        models = await asyncio.to_thread(cfg_mgr.discover_tagger_models)
        return web.json_response({
            "ok": True,
            "models": models,
            "settings": cfg_mgr.get()["tagger"],
        })

    # --- Attachments (Image paste/drop/upload for Composer) ---

    @routes.post("/xcn_every_prompt/attachments/upload")
    async def ep_attachment_upload(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        from PIL import Image

        store = get_pipeline().attachments
        ctype = (request.content_type or "").lower()
        try:
            if "multipart/" in ctype:
                reader = await request.multipart()
                field = await reader.next()
                if field is None:
                    return _json_err("No file part found")
                fname = field.filename or "pasted.png"
                buf = bytearray()
                while True:
                    chunk = await field.read_chunk(65536)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > MAX_IMAGE_BYTES:
                        return _json_err("Image exceeds 20 MB limit", status=413)
                data = bytes(buf)
                if not data:
                    return _json_err("Empty file")
            else:
                body = await _read_json(request)
                b64 = str(body.get("data_url") or body.get("base64") or "")
                fname = str(body.get("filename") or "pasted.png")
                if "," in b64 and b64.startswith("data:"):
                    b64 = b64.split(",", 1)[1]
                if not b64:
                    return _json_err("Missing image data")
                if len(b64) > (MAX_IMAGE_BYTES * 4 // 3) + 1024:
                    return _json_err("Image exceeds 20 MB limit", status=413)
                data = base64.b64decode(b64)
            if len(data) > MAX_IMAGE_BYTES:
                return _json_err("Image exceeds 20 MB limit", status=413)
            with Image.open(io.BytesIO(data)) as im:
                fmt = (im.format or "").upper()
                im.verify()
            if fmt not in ALLOWED_PIL_FORMATS:
                return _json_err(f"Unsupported image format: {fmt}", status=400)
            req_sid = str(request.query.get("session_id") or "").strip()
            meta = store.save_bytes(data, fname, temporary=is_temp_session_id(req_sid))
            return web.json_response({"ok": True, "attachment": meta})
        except Exception as e:
            return _json_err(f"Attachment upload failed: {e}")

    @routes.get("/xcn_every_prompt/attachments/{filename}")
    async def ep_attachment_get(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        fname = request.match_info.get("filename", "")
        target = get_pipeline().attachments.resolve_safe(fname)
        if target is None:
            return web.Response(status=404, text="Not found")
        if not _is_local_host_client(request):
            owners = get_database().find_sessions_for_attachment(target.name)
            if any(_is_session_final_only(s) for s in owners):
                return web.json_response(
                    {"ok": False, "code": "PRIVACY_FINAL_ONLY", "error": "该图片归属于 final_only 隐私会话。"},
                    status=403,
                )
        return web.FileResponse(str(target))

    @routes.delete("/xcn_every_prompt/attachments/{filename}")
    async def ep_attachment_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        fname = request.match_info.get("filename", "")
        deleted = get_pipeline().attachments.delete(fname)
        return web.json_response({"ok": True, "deleted": deleted})

    @routes.post("/xcn_every_prompt/attachments/from_comfy_input")
    async def ep_attachment_from_comfy_input(request):
        """Copy an image currently selected in a wired ComfyUI LoadImage node into our attachment store."""
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        from PIL import Image

        body = await _read_json(request)
        raw_name = str(body.get("filename") or "").strip().replace("\\", "/")
        if not raw_name or "\x00" in raw_name or raw_name.startswith("/") or Path(raw_name).is_absolute():
            return _json_err("Invalid filename", status=400)
        rel_parts = [p for p in raw_name.split("/") if p]
        if not rel_parts or any(p == ".." for p in rel_parts):
            return _json_err("Path traversal rejected", status=403)
        if any(p == "." for p in rel_parts):
            return _json_err("Invalid filename", status=400)
        rel_path = Path(*rel_parts)

        # Authoritative input directory for the current runtime mode (never falls back to data/comfy_input)
        base_dirs: List[Path] = []
        if injected_input_dirs:
            base_dirs.extend(injected_input_dirs)
        else:
            try:
                import folder_paths  # type: ignore

                base_dirs.append(Path(folder_paths.get_input_directory()))
            except Exception:
                cfg_mgr = get_config_manager()
                if cfg_mgr.comfy_root:
                    base_dirs.append(cfg_mgr.comfy_root / "input")

        src: Optional[Path] = None
        for bdir in base_dirs:
            try:
                resolved_base = bdir.resolve()
                resolved_cand = (bdir / rel_path).resolve()
            except Exception:
                continue
            if not resolved_cand.is_relative_to(resolved_base):
                return _json_err("Path traversal rejected", status=403)
            if resolved_cand.is_file():
                src = resolved_cand
                break

        if src is None:
            return _json_err(f"Cannot locate ComfyUI input image: {raw_name}", status=404)
        if src.suffix.lower() not in ALLOWED_IMAGE_EXTS:
            return _json_err(f"Unsupported image extension: {src.suffix}", status=400)
        try:
            if src.stat().st_size > MAX_IMAGE_BYTES:
                return _json_err("Image exceeds 20 MB limit", status=413)
            raw_bytes = src.read_bytes()
            with Image.open(io.BytesIO(raw_bytes)) as im:
                fmt = (im.format or "").upper()
                im.verify()
            if fmt not in ALLOWED_PIL_FORMATS:
                return _json_err(f"Unsupported image format: {fmt}", status=400)
        except Exception as exc:
            return _json_err(f"Invalid image file: {exc}", status=400)

        req_sid = str(body.get("session_id") or request.query.get("session_id") or "").strip()
        meta = get_pipeline().attachments.save_bytes(raw_bytes, src.name, temporary=is_temp_session_id(req_sid))
        return web.json_response({"ok": True, "attachment": meta})

    # --- ComfyUI Persisted Workflows & XCN Workflow Projects (Persistent ⊆ isPersisted; Ephemeral in-memory) ---

    def _enrich_project_item(request: web.Request, proj: Dict[str, Any]) -> Dict[str, Any]:
        item = dict(proj)
        if item.get("is_temporary"):
            item["workflow_exists"] = False
            item["disconnected"] = False
            return item
        exists, norm_key, _ = resolve_workflow_file(
            str(item.get("workflow_key") or ""),
            request=request,
            workflows_dir=injected_workflows_dir,
        )
        if norm_key:
            item["workflow_key"] = norm_key
        item["workflow_exists"] = bool(exists)
        item["disconnected"] = not bool(exists)
        return item

    @routes.get("/xcn_every_prompt/comfy/workflows")
    async def ep_comfy_workflows_list(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        wf_root, wf_items = list_persisted_workflows(request=request, workflows_dir=injected_workflows_dir)
        db = get_database()
        projects = db.list_projects(include_temporary=False, include_archived=True)
        by_key = {str(p.get("workflow_key") or "").lower(): p for p in projects if p.get("workflow_key")}
        out: List[Dict[str, Any]] = []
        for wf in wf_items:
            bound = by_key.get(str(wf["workflow_key"]).lower())
            out.append(
                {
                    **wf,
                    "bound_project_id": bound["id"] if bound else "",
                    "bound_project_name": bound["name"] if bound else "",
                }
            )
        return web.json_response(
            {
                "ok": True,
                "workflows_dir": str(wf_root) if wf_root is not None else "",
                "items": out,
            }
        )

    @routes.get("/xcn_every_prompt/projects")
    async def ep_projects_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        include_temp = str(request.query.get("include_temporary") or "1").strip().lower() not in ("0", "false", "no")
        include_arch = str(request.query.get("include_archived") or "1").strip().lower() not in ("0", "false", "no")
        db = get_database()
        raw_items = db.list_projects(include_temporary=include_temp, include_archived=include_arch)
        items = [_enrich_project_item(request, p) for p in raw_items]
        orphans = db.list_sessions(limit=500, orphan_only=True, include_temporary=False, include_archived=True)
        wf_root = resolve_comfy_workflows_dir(request=request, override_dir=injected_workflows_dir)
        return web.json_response(
            {
                "ok": True,
                "items": items,
                "orphan_session_count": len(orphans),
                "workflows_dir": str(wf_root) if wf_root is not None else "",
            }
        )

    @routes.post("/xcn_every_prompt/projects")
    async def ep_projects_create(request):
        """Create a persistent XCN Project strictly bound to an existing ComfyUI persisted workflow."""
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        raw_key = str(body.get("workflow_key") or "").strip()
        exists, norm_key, _ = resolve_workflow_file(
            raw_key, request=request, workflows_dir=injected_workflows_dir
        )
        if not exists or not norm_key:
            return web.json_response(
                {
                    "ok": False,
                    "code": "WORKFLOW_NOT_PERSISTED",
                    "error": f"找不到已保存的 ComfyUI 工作流文件「{raw_key or '(空)'}」。持久项目必须强归属 isPersisted=true 的工作流。",
                },
                status=400,
            )
        db = get_database()
        try:
            proj = db.create_project(
                workflow_key=norm_key,
                name=str(body.get("name") or "").strip(),
                source_type=str(body.get("source_type") or "canvas"),
                cached_api_prompt=body.get("cached_api_prompt") if isinstance(body.get("cached_api_prompt"), dict) else None,
            )
            created_sess = None
            if bool(body.get("create_initial_session", False)):
                existing_sessions = db.list_sessions(limit=5, project_id=proj["id"], include_temporary=False)
                if not existing_sessions:
                    created_sess = db.create_session(
                        title=str(body.get("initial_session_title") or "会话 #1"),
                        project_id=proj["id"],
                    )
            enriched = _enrich_project_item(request, proj)
            broadcast_event("xcn.projects_updated", {"project_id": proj["id"], "reason": "create_project"})
            return web.json_response({"ok": True, "project": enriched, "session": created_sess})
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.post("/xcn_every_prompt/projects/temporary")
    async def ep_projects_create_temp(request):
        """Create or reuse a pure in-memory temporary project (never written to SQLite; lost on restart)."""
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        db = get_database()
        pipe = get_pipeline()
        name = str(body.get("name") or "").strip()
        source_type = str(body.get("source_type") or "canvas_draft").strip() or "canvas_draft"
        tab_key = str(body.get("tab_key") or "").strip()
        cached_api = body.get("cached_api_prompt") if isinstance(body.get("cached_api_prompt"), dict) else None

        proj = db.create_temp_project(
            name=name,
            source_type=source_type,
            tab_key=tab_key,
            cached_api_prompt=cached_api,
        )
        session_obj = None
        restored_action = ""
        embedded_snap = body.get("embedded_snapshot")
        final_snap = body.get("final_snapshot")
        existing_temp_sessions = db.list_sessions(limit=20, project_id=proj["id"], include_temporary=True)

        if existing_temp_sessions:
            session_obj = existing_temp_sessions[0]
            restored_action = "reused_temp"
        elif isinstance(embedded_snap, dict):
            res = restore_session_snapshot(
                pipe,
                embedded_snap,
                force_new_session=True,
                target_project_id=proj["id"],
            )
            session_obj = res.get("session")
            restored_action = str(res.get("action") or "restored_temp")
        elif isinstance(final_snap, dict) and str(final_snap.get("prompt") or "").strip():
            session_obj = db.create_session(title=f"{proj['name']} (终稿复原)", project_id=proj["id"])
            prompt_txt = str(final_snap.get("prompt") or "").strip()
            db.add_message(
                session_id=session_obj["id"],
                kind="user",
                actor=db._default_user_actor(),
                raw_text=prompt_txt,
                rendered_text=prompt_txt,
                text=prompt_txt,
                locked=True,
                pin_immediately=True,
                meta={"source": "final_snapshot_restore", "replayable": False},
            )
            session_obj = db.get_session(session_obj["id"])
            restored_action = "restored_final_temp"
        elif bool(body.get("create_initial_session", True)):
            session_obj = db.create_session(title="会话 #1", project_id=proj["id"])
            restored_action = "created_temp"

        proj_refreshed = _enrich_project_item(request, db.get_project(proj["id"]) or proj)
        broadcast_event("xcn.projects_updated", {"project_id": proj["id"], "reason": "create_temp_project"})
        return web.json_response(
            {
                "ok": True,
                "project": proj_refreshed,
                "session": session_obj,
                "action": restored_action,
            }
        )

    @routes.post("/xcn_every_prompt/projects/resolve_canvas")
    async def ep_projects_resolve_canvas(request):
        """Authoritative canvas lifecycle resolver enforcing:
          - isPersisted===true & disk file exists -> bind/register persistent project; NEVER auto-resurrect deleted sessions or fork snapshots.
          - Otherwise -> isolate inside an in-memory temporary project (auto-restoring imported PNG/workflow snapshots safely inside it).
        """
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        is_persisted_flag = bool(body.get("is_persisted", False))
        is_temporary_flag = bool(body.get("is_temporary", not is_persisted_flag))
        raw_wf_key = str(body.get("workflow_key") or "").strip()
        wf_name = str(body.get("workflow_name") or "").strip()
        tab_key = str(body.get("tab_key") or "").strip()
        req_sid = str(body.get("session_id") or "").strip()
        embedded_snap = body.get("embedded_snapshot")
        final_snap = body.get("final_snapshot")
        cached_api = body.get("cached_api_prompt") if isinstance(body.get("cached_api_prompt"), dict) else None

        db = get_database()
        pipe = get_pipeline()

        def sync_verified_prompt(project):
            try:
                return db.update_project(project["id"], {"cached_api_prompt": cached_api}) or project
            except ValueError as exc:
                logger.warning("Ignoring stale canvas export: %s", exc)
                return project

        # Case 1: Persisted ComfyUI workflow (verified on disk!)
        if is_persisted_flag and not is_temporary_flag and raw_wf_key:
            exists, norm_key, _ = resolve_workflow_file(
                raw_wf_key, request=request, workflows_dir=injected_workflows_dir
            )
            if exists and norm_key:
                proj = db.get_project_by_workflow_key(norm_key)
                if proj is None:
                    proj = db.create_project(
                        workflow_key=norm_key,
                        name=wf_name or workflow_display_name(norm_key),
                        source_type="canvas",
                        cached_api_prompt=cached_api,
                    )
                    broadcast_event("xcn.projects_updated", {"project_id": proj["id"], "reason": "bind_canvas_project"})
                elif cached_api is not None:
                    proj = sync_verified_prompt(proj)

                proj_sessions = db.list_sessions_with_focus(
                    limit=200, project_id=proj["id"], include_temporary=False, include_archived=True
                )
                selected_sess = None
                if req_sid and not is_temp_session_id(req_sid) and not _is_recently_deleted(req_sid):
                    cand = db.get_session(req_sid)
                    if cand is not None:
                        if cand.get("project_id") == proj["id"]:
                            selected_sess = cand
                        elif not cand.get("project_id"):
                            # Legacy orphan session referenced by a persisted workflow -> keep readable without duplicating
                            selected_sess = cand
                if selected_sess is None and proj_sessions:
                    non_arch = [s for s in proj_sessions if not s.get("archived")]
                    selected_sess = non_arch[0] if non_arch else proj_sessions[0]

                return web.json_response(
                    {
                        "ok": True,
                        "mode": "persisted",
                        "project": _enrich_project_item(request, db.get_project(proj["id"]) or proj),
                        "session": selected_sess,
                        "sessions": proj_sessions,
                        "action": "bound_persisted" if selected_sess else "bound_persisted_empty",
                    }
                )

        # Case 2: Non-persisted / temporary workflow tab (e.g. PNG drag-drop, JSON import, unsaved draft)
        source_type = (
            "png_import"
            if (isinstance(embedded_snap, dict) or isinstance(final_snap, dict))
            else "canvas_draft"
        )
        existing_temp = db.get_temp_project_by_tab_key(tab_key) if tab_key else None
        if existing_temp is not None:
            proj = existing_temp
            if cached_api is not None:
                proj = sync_verified_prompt(proj)
            temp_sessions = db.list_sessions_with_focus(
                limit=50, project_id=proj["id"], include_temporary=True, include_archived=True
            )
            selected_sess = None
            if req_sid and is_temp_session_id(req_sid) and not _is_recently_deleted(req_sid):
                cand = db.get_session(req_sid)
                if cand is not None and cand.get("project_id") == proj["id"]:
                    selected_sess = cand
            if selected_sess is None and temp_sessions:
                selected_sess = temp_sessions[0]
            return web.json_response(
                {
                    "ok": True,
                    "mode": "temporary",
                    "project": _enrich_project_item(request, proj),
                    "session": selected_sess,
                    "sessions": temp_sessions,
                    "action": "reused_temp",
                }
            )

        proj = db.create_temp_project(
            name=wf_name or "",
            source_type=source_type,
            tab_key=tab_key,
            cached_api_prompt=cached_api,
        )
        selected_sess = None
        action = "created_temp"
        if isinstance(embedded_snap, dict):
            res = restore_session_snapshot(
                pipe,
                embedded_snap,
                force_new_session=True,
                target_project_id=proj["id"],
            )
            selected_sess = res.get("session")
            action = "restored_temp_from_import"
        elif isinstance(final_snap, dict) and str(final_snap.get("prompt") or "").strip():
            selected_sess = db.create_session(title=f"{proj['name']} (复原)", project_id=proj["id"])
            ptxt = str(final_snap.get("prompt") or "").strip()
            db.add_message(
                session_id=selected_sess["id"],
                kind="user",
                actor=db._default_user_actor(),
                raw_text=ptxt,
                rendered_text=ptxt,
                text=ptxt,
                locked=True,
                pin_immediately=True,
                meta={"source": "final_snapshot_restore", "replayable": False},
            )
            selected_sess = db.get_session(selected_sess["id"])
            action = "restored_temp_final_only"
        else:
            selected_sess = db.create_session(title="会话 #1", project_id=proj["id"])
            action = "created_temp_draft"

        temp_sessions = db.list_sessions_with_focus(
            limit=50, project_id=proj["id"], include_temporary=True, include_archived=True
        )
        broadcast_event("xcn.projects_updated", {"project_id": proj["id"], "reason": action})
        return web.json_response(
            {
                "ok": True,
                "mode": "temporary",
                "project": _enrich_project_item(request, db.get_project(proj["id"]) or proj),
                "session": selected_sess,
                "sessions": temp_sessions,
                "action": action,
            }
        )

    @routes.delete("/xcn_every_prompt/projects/temporary")
    async def ep_projects_clear_temp(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        db = get_database()
        res = db.clear_temp_projects()
        get_pipeline().attachments.reset_tmp_dir()
        for sid in res.get("deleted_session_ids") or []:
            recently_deleted_sessions[sid] = time.time()
            _focused_tab_by_session.pop(sid, None)
            ws_focus_sessions.pop(sid, None)
        broadcast_event("xcn.projects_updated", {"reason": "clear_temp_projects", **res})
        return web.json_response({"ok": True, **res})

    @routes.get("/xcn_every_prompt/projects/{project_id}")
    async def ep_project_get(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        pid = str(request.match_info["project_id"] or "").strip()
        db = get_database()
        proj = db.get_project(pid)
        if proj is None:
            return _json_err("Project not found", status=404)
        enriched = _enrich_project_item(request, proj)
        include_api = str(request.query.get("include_api_prompt") or "0").strip().lower() in ("1", "true", "yes")
        if include_api and _is_local_host_client(request):
            enriched["cached_api_prompt"] = db.get_project_cached_api_prompt(pid)
            enriched["has_cached_api_prompt"] = bool(enriched["cached_api_prompt"])
        sessions = db.list_sessions_with_focus(limit=200, project_id=pid, include_temporary=True, include_archived=True)
        return web.json_response({"ok": True, "project": enriched, "sessions": sessions})

    @routes.patch("/xcn_every_prompt/projects/{project_id}")
    @routes.put("/xcn_every_prompt/projects/{project_id}")
    async def ep_project_update(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        pid = str(request.match_info["project_id"] or "").strip()
        body = await _read_json(request)
        db = get_database()
        if "workflow_key" in body and not is_temp_project_id(pid):
            exists, norm_key, _ = resolve_workflow_file(
                str(body.get("workflow_key") or ""),
                request=request,
                workflows_dir=injected_workflows_dir,
            )
            if not exists or not norm_key:
                return web.json_response(
                    {
                        "ok": False,
                        "code": "WORKFLOW_NOT_PERSISTED",
                        "error": f"目标工作流文件不存在: {body.get('workflow_key') or '(空)'}",
                    },
                    status=400,
                )
            body = {**body, "workflow_key": norm_key}
        try:
            updated = db.update_project(pid, body)
        except ValueError as e:
            return _json_err(str(e), status=400)
        if updated is None:
            return _json_err("Project not found", status=404)
        broadcast_event("xcn.projects_updated", {"project_id": pid, "reason": "update_project"})
        return web.json_response({"ok": True, "project": _enrich_project_item(request, updated)})

    @routes.post("/xcn_every_prompt/projects/{project_id}/promote")
    async def ep_project_promote(request):
        """Strict persistence gate: ONLY promote an in-memory temporary project when ComfyUI reports
        `isPersisted === true` AND backend verifies the workflow file exists on disk."""
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        pid = str(request.match_info["project_id"] or "").strip()
        body = await _read_json(request)
        if not bool(body.get("is_persisted", False)):
            return web.json_response(
                {
                    "ok": False,
                    "code": "WORKFLOW_NOT_PERSISTED",
                    "error": "只有当工作流在 ComfyUI 中保存为持久工作流 (isPersisted=true) 后，才允许持久化所属临时项目。",
                },
                status=400,
            )
        raw_key = str(body.get("workflow_key") or "").strip()
        exists, norm_key, _ = resolve_workflow_file(
            raw_key, request=request, workflows_dir=injected_workflows_dir
        )
        if not exists or not norm_key:
            return web.json_response(
                {
                    "ok": False,
                    "code": "WORKFLOW_NOT_PERSISTED",
                    "error": f"服务端校验未在 ComfyUI workflows 目录找到已保存的工作流「{raw_key or '(空)'}」，拒绝持久化。",
                },
                status=400,
            )
        db = get_database()
        pipe = get_pipeline()
        try:
            res = db.promote_temp_project(
                pid,
                norm_key,
                name=str(body.get("name") or "").strip(),
                attachment_promoter=pipe.attachments.promote_attachment,
            )
            enriched = _enrich_project_item(request, res["project"])
            broadcast_event(
                "xcn.projects_updated",
                {
                    "project_id": enriched["id"],
                    "old_project_id": pid,
                    "session_id_map": res["session_id_map"],
                    "reason": "promote_temp_project",
                },
            )
            return web.json_response({"ok": True, **res, "project": enriched})
        except KeyError as e:
            return _json_err(str(e), status=404)
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.delete("/xcn_every_prompt/projects/{project_id}")
    async def ep_project_delete(request):
        """Delete an XCN project and cascade-delete its sessions/snapshots (never deletes ComfyUI .json)."""
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        pid = str(request.match_info["project_id"] or "").strip()
        db = get_database()
        res = db.delete_project(pid)
        if not res["deleted"]:
            return _json_err("Project not found", status=404)
        for sid in res.get("deleted_session_ids") or []:
            recently_deleted_sessions[sid] = time.time()
            _focused_tab_by_session.pop(sid, None)
            ws_focus_sessions.pop(sid, None)
        broadcast_event(
            "xcn.projects_updated",
            {"project_id": pid, "deleted_session_ids": res["deleted_session_ids"], "reason": "delete_project"},
        )
        return web.json_response({"ok": True, **res})

    # --- Unified Q -> Process -> A Chat Sessions, Atomic Messages & Turns ---

    @routes.get("/xcn_every_prompt/sessions")
    async def ep_sessions_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        q_pid = request.query.get("project_id")
        orphan_only = str(request.query.get("orphan_only") or "").strip().lower() in ("1", "true", "yes")
        include_temp = str(request.query.get("include_temporary") or "1").strip().lower() not in ("0", "false", "no")
        include_arch = str(request.query.get("include_archived") or "1").strip().lower() not in ("0", "false", "no")
        try:
            limit = max(1, min(500, int(request.query.get("limit", "200"))))
        except (TypeError, ValueError):
            limit = 200
        sessions = get_database().list_sessions_with_focus(
            limit=limit,
            project_id=q_pid if q_pid is not None else None,
            include_temporary=include_temp,
            include_archived=include_arch,
            orphan_only=orphan_only,
            ensure_default=False,
        )
        if not _is_local_host_client(request):
            redacted_list: List[Dict[str, Any]] = []
            for s in sessions:
                if _is_session_final_only(s):
                    redacted_list.append({
                        "id": s["id"],
                        "alias": s.get("alias") or "",
                        "title": s.get("title") or s["id"],
                        "project_id": s.get("project_id") or "",
                        "project_name": s.get("project_name") or "",
                        "is_temporary": bool(s.get("is_temporary", False)),
                        "focused": bool(s.get("focused", False)),
                        "focused_node_id": s.get("focused_node_id") or "",
                        "focused_node_title": s.get("focused_node_title") or "",
                        "privacy_mode": "final_only",
                        "message_count": s.get("message_count", 0),
                        "snapshot_count": s.get("snapshot_count", 0),
                        "outputs": [
                            {"id": o.get("id"), "name": o.get("name"), "kind": o.get("kind"), "redacted": True}
                            for o in (s.get("outputs") or [])
                            if isinstance(o, dict)
                        ],
                        "assembly_items": [],
                        "redacted": True,
                        "updated_at": s.get("updated_at"),
                    })
                else:
                    redacted_list.append(s)
            sessions = redacted_list
        return web.json_response({"ok": True, "items": sessions})

    @routes.post("/xcn_every_prompt/sessions")
    async def ep_sessions_create(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        body = await _read_json(request)
        pid = str(body.get("project_id") or "").strip()
        try:
            sess = get_database().create_session(
                title=str(body.get("title") or ""),
                alias=str(body.get("alias") or ""),
                project_id=pid,
            )
            broadcast_event(
                "xcn.session_updated",
                {"session_id": sess["id"], "project_id": pid, "reason": "create_session"},
            )
            return web.json_response({"ok": True, "session": sess})
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.post("/xcn_every_prompt/sessions/{session_id}/move")
    async def ep_session_move(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        body = await _read_json(request)
        target_pid = str(body.get("project_id") or "").strip()
        try:
            updated = get_database().move_session_to_project(sid, target_pid)
            broadcast_event(
                "xcn.session_updated",
                {"session_id": sid, "project_id": target_pid, "reason": "move_session"},
            )
            broadcast_event("xcn.projects_updated", {"project_id": target_pid, "reason": "move_session"})
            return web.json_response({"ok": True, "session": updated})
        except KeyError as e:
            return _json_err(str(e), status=404)
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.post("/xcn_every_prompt/sessions/{session_id}/fork")
    async def ep_session_fork(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        body = await _read_json(request)
        up_to_mid = body.get("up_to_message_id")
        from_snap_id = body.get("from_snapshot_id")
        target_pid = body.get("target_project_id")
        try:
            forked = get_database().fork_session(
                sid,
                title=str(body.get("title") or ""),
                up_to_message_id=int(up_to_mid) if up_to_mid is not None else None,
                from_snapshot_id=int(from_snap_id) if from_snap_id is not None else None,
                target_project_id=str(target_pid).strip() if target_pid is not None else None,
            )
            broadcast_event(
                "xcn.session_updated",
                {"session_id": forked["id"], "project_id": forked.get("project_id") or "", "reason": "fork_session"},
            )
            return web.json_response({"ok": True, "session": forked})
        except KeyError as e:
            return _json_err(str(e), status=404)
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.post("/xcn_every_prompt/sessions/restore_snapshot")
    async def ep_session_restore_snapshot(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        snapshot = body.get("snapshot")
        if not isinstance(snapshot, dict):
            return _json_err("Missing snapshot object")
        try:
            res = restore_session_snapshot(
                get_pipeline(),
                snapshot,
                force_new_session=bool(body.get("force_new_session", False)),
            )
            if res.get("session_id"):
                broadcast_event("xcn.session_updated", {"session_id": res["session_id"], "reason": "restore_snapshot"})
            return web.json_response({"ok": True, **res})
        except ValueError as e:
            return _json_err(str(e), status=400)
        except Exception as e:
            logger.exception("Restore session snapshot failed")
            return _json_err(str(e), status=500)

    @routes.post("/xcn_every_prompt/sessions/import_handoff")
    async def ep_session_import_handoff(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        max_upload_bytes = 105 * 1024 * 1024
        try:
            ctype = (request.content_type or "").lower()
            chunks = bytearray()
            if "multipart/" in ctype:
                reader = await request.multipart()
                while True:
                    field = await reader.next()
                    if field is None:
                        break
                    if field.name == "file" or field.filename:
                        while True:
                            chunk = await field.read_chunk(1024 * 1024)
                            if not chunk:
                                break
                            chunks.extend(chunk)
                            if len(chunks) > max_upload_bytes:
                                return _json_err("上传的交接包体积超过 100MB 限制。", status=413)
                        break
            else:
                async for chunk in request.content.iter_chunked(1024 * 1024):
                    chunks.extend(chunk)
                    if len(chunks) > max_upload_bytes:
                        return _json_err("上传的交接包体积超过 100MB 限制。", status=413)
            zip_bytes = bytes(chunks)
            if not zip_bytes:
                return _json_err("请上传有效的 .xcn-session.zip 会话交接包。", status=400)
            res = await asyncio.to_thread(import_session_handoff_zip, get_pipeline(), zip_bytes)
            if res.get("session_id"):
                broadcast_event("xcn.session_updated", {"session_id": res["session_id"], "reason": "import_handoff"})
            return web.json_response({"ok": True, **res})
        except ValueError as e:
            return _json_err(str(e), status=400)
        except Exception as e:
            logger.exception("Import session handoff ZIP failed")
            return _json_err(str(e), status=500)

    @routes.get("/xcn_every_prompt/sessions/{session_id}/snapshot")
    async def ep_session_snapshot(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        try:
            max_turns_raw = request.query.get("max_turns")
            max_turns = int(max_turns_raw) if (max_turns_raw and max_turns_raw.isdigit() and int(max_turns_raw) > 0) else None
            snap = build_session_snapshot(get_pipeline(), sid, max_turns=max_turns)
            return web.json_response({"ok": True, "snapshot": snap})
        except Exception as e:
            return _json_err(str(e), status=500)

    @routes.get("/xcn_every_prompt/sessions/{session_id}/export_handoff")
    async def ep_session_export_handoff(request):
        from urllib.parse import quote

        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        try:
            zip_bytes, filename = await asyncio.to_thread(
                export_session_handoff_zip, get_pipeline(), sid
            )
            ascii_name = "".join(ch if (32 <= ord(ch) < 127 and ch not in '"\\;') else "_" for ch in filename)
            if not ascii_name.endswith(".xcn-session.zip"):
                ascii_name = f"{sid}.xcn-session.zip"
            encoded = quote(filename, safe="")
            return web.Response(
                body=zip_bytes,
                content_type="application/zip",
                headers={
                    "Content-Disposition": f'attachment; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded}',
                    "Cache-Control": "no-store",
                },
            )
        except Exception as e:
            logger.exception("Export session handoff ZIP failed")
            return _json_err(str(e), status=500)

    @routes.post("/xcn_every_prompt/sessions/{session_id}/focus")
    async def ep_session_focus(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        body = await _read_json(request)
        node_id = str(body.get("node_id") or "")
        node_title = str(body.get("node_title") or "")
        tab_id = str(body.get("tab_id") or "").strip()
        snapshot_mode = body.get("snapshot_mode")
        if snapshot_mode is not None and not _is_local_host_client(request):
            return _json_err("Remote callers cannot alter privacy_mode", status=403)
        eff_snapshot_mode = str(snapshot_mode).strip().lower() if snapshot_mode is not None else None
        existing = db.get_session(sid)
        if existing is None:
            return web.json_response(
                {"ok": False, "code": "SESSION_NOT_FOUND", "error": "会话不存在或已被删除"},
                status=404,
            )
        if (
            _is_session_final_only(existing)
            and eff_snapshot_mode == "session"
            and not bool(body.get("explicit", False))
        ):
            eff_snapshot_mode = None
        sess = db.set_session_focus(
            sid,
            node_id=node_id,
            node_title=node_title,
            snapshot_mode=eff_snapshot_mode,
        )
        if tab_id:
            _focused_tab_by_session[sid] = tab_id
        ws_focus_sessions[node_id or sid] = {"session_id": sid, "node_id": node_id, "tab_id": tab_id, "ts": time.time()}
        return web.json_response({"ok": True, "session": sess})

    @routes.get("/xcn_every_prompt/sessions/{session_id}/messages")
    async def ep_session_messages_list(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        allow_create = request.query.get("create", "1").strip().lower() not in ("0", "false", "no")
        if allow_create and not _is_recently_deleted(sid):
            sess = db.ensure_session(sid)
        else:
            sess = db.get_session(sid)
            if sess is None:
                return web.json_response(
                    {"ok": False, "code": "SESSION_NOT_FOUND", "error": "会话不存在或已被删除"},
                    status=404,
                )
        messages = db.list_messages(sid)
        turns = db.list_turns(sid)
        images = db.list_session_images(sid)
        pipe = get_pipeline()
        assembled = pipe.assemble_session_output(sid, overlay_latest_snapshot=True)
        get_diag_fn = getattr(pipe, "get_last_diagnostic", None)
        last_diag = get_diag_fn(sid) if callable(get_diag_fn) else None
        return web.json_response({
            "ok": True,
            "session": sess,
            "messages": messages,
            "turns": turns,
            "images": images,
            "assembled": assembled,
            "last_diagnostic": last_diag,
        })

    @routes.post("/xcn_every_prompt/sessions/{session_id}/messages")
    async def ep_session_messages_create(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        body = await _read_json(request)
        pin_immediately = bool(body.get("pin_immediately", False))
        if pin_immediately:
            denied = _check_remote_capability(request, "allow_map")
            if denied is not None:
                return denied
        state = parse_composer_state(body.get("composer_state"))
        binding = body.get("input_binding")
        raw_engines = body.get("engines")
        engines = [str(e) for e in raw_engines] if isinstance(raw_engines, list) else None
        req_engines = [str(e).strip() for e in (engines or []) if str(e).strip()] or [
            str(body.get("engine") or "direct").strip() or "direct"
        ]
        _SPEAK_ONLY_ENGINES = {"direct", "template", "external", "random_wildcard", "random_library"}
        if any(e not in _SPEAK_ONLY_ENGINES for e in req_engines):
            run_denied = _check_remote_capability(request, "allow_run")
            if run_denied is not None:
                return run_denied
        try:
            priv = _check_attachment_privacy(
                request, sid, body.get("attachments"), state.get("attachments"), input_binding=binding,
            )
            if priv is not None:
                return priv
            res = await asyncio.to_thread(
                get_pipeline().execute_chat_messages,
                session_id=sid,
                engines=engines,
                engine=str(body.get("engine") or "direct"),
                text=str(body.get("text") or ""),
                attachments=body.get("attachments"),
                llm_task=str(body.get("llm_task") or "auto"),
                use_context=bool(body.get("use_context", True)),
                context_turn_ids=body.get("context_turn_ids"),
                context_message_ids=body.get("context_message_ids"),
                input_binding=binding if isinstance(binding, dict) else None,
                seed=int(body.get("seed") or 0),
                composer_state=state,
                external_text=body.get("external_text"),
                auto_archive=False,
                pin_immediately=pin_immediately,
                raise_on_error=bool(body.get("raise_on_error", False)),
                actor=_request_actor(request),
            )
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "add_messages"})
            return web.json_response({
                "ok": True,
                **res,
                "turns": db.list_turns(sid),
                "images": db.list_session_images(sid),
                "lifecycle": get_lifecycle_manager().status(),
            })
        except ReplayContractError as e:
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "add_messages_error"})
            return web.json_response(e.diagnostic, status=422)
        except Exception as e:
            logger.exception("Chat messages execution failed")
            return _json_err(str(e), status=400 if isinstance(e, ValueError) else 500)

    @routes.post("/xcn_every_prompt/sessions/{session_id}/messages/stream")
    async def ep_session_messages_create_stream(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        body = await _read_json(request)
        pin_immediately = bool(body.get("pin_immediately", False))
        if pin_immediately:
            denied = _check_remote_capability(request, "allow_map")
            if denied is not None:
                return denied
        state = parse_composer_state(body.get("composer_state"))
        binding = body.get("input_binding")
        raw_engines = body.get("engines")
        engines = [str(e) for e in raw_engines] if isinstance(raw_engines, list) else None
        req_engines = [str(e).strip() for e in (engines or []) if str(e).strip()] or [
            str(body.get("engine") or "direct").strip() or "direct"
        ]
        _SPEAK_ONLY_ENGINES = {"direct", "template", "external", "random_wildcard", "random_library"}
        if any(e not in _SPEAK_ONLY_ENGINES for e in req_engines):
            run_denied = _check_remote_capability(request, "allow_run")
            if run_denied is not None:
                return run_denied
        priv = _check_attachment_privacy(
            request, sid, body.get("attachments"), state.get("attachments"), input_binding=binding,
        )
        if priv is not None:
            return priv

        stream_token = str(body.get("stream_token") or "").strip()[:64] or uuid.uuid4().hex
        req_actor = _request_actor(request)
        is_local = _is_local_host_client(request)

        def _worker(on_stream: Callable[[Dict[str, Any]], None], cancel_event: threading.Event) -> Tuple[str, Dict[str, Any]]:
            try:
                res = get_pipeline().execute_chat_messages(
                    session_id=sid,
                    engines=engines,
                    engine=str(body.get("engine") or "direct"),
                    text=str(body.get("text") or ""),
                    attachments=body.get("attachments"),
                    llm_task=str(body.get("llm_task") or "auto"),
                    use_context=bool(body.get("use_context", True)),
                    context_turn_ids=body.get("context_turn_ids"),
                    context_message_ids=body.get("context_message_ids"),
                    input_binding=binding if isinstance(binding, dict) else None,
                    seed=int(body.get("seed") or 0),
                    composer_state=state,
                    external_text=body.get("external_text"),
                    auto_archive=False,
                    pin_immediately=pin_immediately,
                    raise_on_error=bool(body.get("raise_on_error", False)),
                    actor=req_actor,
                    on_stream=on_stream,
                    cancel_event=cancel_event,
                )
                broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "add_messages"})
                return "complete", {
                    "ok": True,
                    **res,
                    "turns": db.list_turns(sid),
                    "images": db.list_session_images(sid),
                    "lifecycle": _redact_lifecycle_for_client(get_lifecycle_manager().status(), is_local=is_local),
                }
            except ReplayContractError as e:
                broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "add_messages_error"})
                return "error", {"status": 422, **e.diagnostic}

        return await _run_sse_stream(request, stream_token=stream_token, worker_fn=_worker)

    @routes.post("/xcn_every_prompt/sessions/{session_id}/lock_all")
    async def ep_session_lock_all(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        db = get_database()
        if _is_local_host_client(request) and isinstance(body.get("commit_messages"), list):
            for entry in body["commit_messages"]:
                if not isinstance(entry, dict) or entry.get("id") is None:
                    continue
                try:
                    mid = int(entry["id"])
                except (TypeError, ValueError):
                    continue
                existing = db.get_message(mid)
                if not existing or existing.get("session_id") != sid or existing.get("locked", True):
                    continue
                patch: Dict[str, Any] = {}
                if entry.get("text") is not None:
                    patch["text"] = str(entry["text"])
                if entry.get("rendered_text") is not None:
                    patch["rendered_text"] = str(entry["rendered_text"])
                if isinstance(entry.get("meta"), dict):
                    patch["meta"] = entry["meta"]
                if patch:
                    try:
                        db.update_message(mid, patch, mark_edited=False)
                    except ValueError:
                        pass
        msgs = db.lock_all_messages(sid)
        assembled = get_pipeline().assemble_session_output(sid, overlay_latest_snapshot=True)
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "lock_all"})
        return web.json_response({
            "ok": True,
            "session_id": sid,
            "session": db.ensure_session(sid),
            "messages": msgs,
            "turns": db.list_turns(sid),
            "assembled": assembled,
        })

    @routes.post("/xcn_every_prompt/sessions/{session_id}/replay")
    async def ep_session_replay(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_run")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        pipe = get_pipeline()
        body = await _read_json(request)
        commit_flag = bool(body.get("commit", False))
        req_seed = int(body.get("seed") or 0)
        ext_txt = str(body.get("external_text") or "")
        cstate_body = body.get("composer_state")
        rules_flag = True
        if isinstance(cstate_body, dict) and "rules_enabled" in cstate_body:
            rules_flag = bool(cstate_body.get("rules_enabled", True))
        try:
            res = await asyncio.to_thread(
                pipe.replay_session_pipeline,
                sid,
                seed=req_seed,
                external_text=ext_txt,
                composer_state=cstate_body,
                fallback_policy_default=body.get("fallback_policy_default"),
                max_images_override=body.get("max_images_override"),
                commit_to_session=commit_flag,
            )
            trial_rev = ""
            if not commit_flag:
                trial_rev = db.compute_session_revision(sid)
                db.set_session_trial(
                    sid,
                    seed=req_seed,
                    revision=trial_rev,
                    result=res,
                    external_text=ext_txt,
                    rules_enabled=rules_flag,
                    uses_wired_image=False,
                )
                if isinstance(res.get("assembled"), dict):
                    res["assembled"] = {
                        **res["assembled"],
                        "trial_cached": True,
                        "trial_seed": req_seed,
                    }
            else:
                db.clear_session_trial(sid)
                broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "replay"})
            if not _remote_can_read_post(request):
                return web.json_response({
                    "ok": True,
                    "replayed_seqs": res.get("replayed_seqs", []),
                    "redacted": True,
                })
            return web.json_response({
                "ok": True,
                **res,
                "trial_cached": not commit_flag,
                "trial_seed": req_seed,
                "trial_revision": trial_rev,
                "turns": db.list_turns(sid),
                "images": db.list_session_images(sid),
                "lifecycle": get_lifecycle_manager().status(),
            })
        except ReplayContractError as e:
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "replay_error"})
            if not _remote_can_read_post(request):
                diag = e.diagnostic
                return web.json_response({
                    "ok": False,
                    "failed_step": diag.get("failed_step"),
                    "code": diag.get("code"),
                    "redacted": True,
                    "available_images": [],
                }, status=422)
            return web.json_response(e.diagnostic, status=422)
        except Exception as e:
            logger.exception("Session replay failed")
            return _json_err(str(e), status=400 if isinstance(e, ValueError) else 500)

    @routes.get("/xcn_every_prompt/sessions/{session_id}/run_snapshots")
    async def ep_session_run_snapshots(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        try:
            limit = max(1, min(100, int(request.query.get("limit", "30"))))
        except (TypeError, ValueError):
            limit = 30
        is_local = _is_local_host_client(request)
        items = db.list_run_snapshots(sid, limit=limit, exclude_final_only=not is_local)
        return web.json_response({"ok": True, "items": items})

    @routes.post("/xcn_every_prompt/sessions/{session_id}/run_snapshots/prune")
    async def ep_session_run_snapshots_prune(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        body = await _read_json(request)
        keep_latest = int(body.get("keep_latest") or 0)
        deleted_cnt = get_database().prune_unpinned_run_snapshots(sid, keep_latest=keep_latest)
        broadcast_event("xcn.snapshot_updated", {"session_id": sid, "reason": "prune"})
        return web.json_response({"ok": True, "deleted_count": deleted_cnt})

    @routes.patch("/xcn_every_prompt/run_snapshots/{snapshot_id}")
    async def ep_run_snapshot_update(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            snap_id = int(request.match_info["snapshot_id"])
        except ValueError:
            return _json_err("Invalid snapshot id", status=400)
        body = await _read_json(request)
        if "pinned" not in body:
            return _json_err("Missing pinned field", status=400)
        updated = get_database().set_run_snapshot_pinned(snap_id, bool(body["pinned"]))
        if updated is None:
            return _json_err("Snapshot not found", status=404)
        broadcast_event(
            "xcn.snapshot_updated",
            {"session_id": updated["session_id"], "snapshot_id": snap_id, "reason": "pin"},
        )
        return web.json_response({"ok": True, "snapshot": updated})

    @routes.delete("/xcn_every_prompt/run_snapshots/{snapshot_id}")
    async def ep_run_snapshot_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            snap_id = int(request.match_info["snapshot_id"])
        except ValueError:
            return _json_err("Invalid snapshot id", status=400)
        db = get_database()
        existing = db.get_run_snapshot(snap_id)
        if existing is None:
            return _json_err("Snapshot not found", status=404)
        deleted = db.delete_run_snapshot(snap_id)
        if deleted:
            broadcast_event(
                "xcn.snapshot_updated",
                {"session_id": existing["session_id"], "snapshot_id": snap_id, "reason": "delete"},
            )
        return web.json_response({"ok": True, "deleted": deleted})

    @routes.post("/xcn_every_prompt/run_snapshots/{snapshot_id}/apply")
    async def ep_run_snapshot_apply(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            snap_id = int(request.match_info["snapshot_id"])
        except ValueError:
            return _json_err("Invalid snapshot id", status=400)
        db = get_database()
        pipe = get_pipeline()
        try:
            res = db.apply_run_snapshot_to_session(snap_id)
            sid = res["session_id"]
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "apply_snapshot", "snapshot_id": snap_id})
            return web.json_response(
                {
                    "ok": True,
                    **res,
                    "session": db.get_session(sid),
                    "messages": db.list_messages(sid),
                    "turns": db.list_turns(sid),
                    "assembled": pipe.assemble_session_output(sid),
                }
            )
        except KeyError as e:
            return _json_err(str(e), status=404)
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.post("/xcn_every_prompt/run_snapshots/{snapshot_id}/pin_echo")
    async def ep_run_snapshot_pin_echo(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            snap_id = int(request.match_info["snapshot_id"])
        except ValueError:
            return _json_err("Invalid snapshot id", status=400)
        body = await _read_json(request)
        media_idx = body.get("media_index")
        db = get_database()
        pipe = get_pipeline()
        try:
            res = db.pin_snapshot_echo_to_session(
                snap_id,
                media_index=int(media_idx) if media_idx is not None else None,
            )
            sid = res["session_id"]
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "pin_echo", "snapshot_id": snap_id})
            return web.json_response(
                {
                    "ok": True,
                    **res,
                    "session": db.get_session(sid),
                    "messages": db.list_messages(sid),
                    "turns": db.list_turns(sid),
                    "images": db.list_session_images(sid),
                    "assembled": pipe.assemble_session_output(sid),
                }
            )
        except KeyError as e:
            return _json_err(str(e), status=404)
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.put("/xcn_every_prompt/messages/{message_id}")
    @routes.patch("/xcn_every_prompt/sessions/{session_id}/messages/{message_id}")
    async def ep_message_update(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        try:
            mid = int(request.match_info["message_id"])
        except ValueError:
            return _json_err("Invalid message id")
        db = get_database()
        existing = db.get_message(mid)
        if not existing:
            return _json_err("Message not found", status=404)
        raw_sid = request.match_info.get("session_id")
        sid = _resolve_sid(raw_sid) if raw_sid is not None else existing["session_id"]
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        denied = _check_message_actor(request, existing, sid)
        if denied is not None:
            return denied
        body = await _read_json(request)
        if "pinned" in body or "pinned_order" in body:
            map_denied = _check_remote_capability(request, "allow_map")
            if map_denied is not None:
                return map_denied
        is_local_client = _is_local_host_client(request)
        if not is_local_client:
            if "text" not in body:
                return _json_err("External clients may only update text")
            body = {"text": body["text"]}
        mark_edited_flag = bool(body.get("mark_edited", True)) if is_local_client else True
        try:
            updated = db.update_message(mid, body, mark_edited=mark_edited_flag)
        except ValueError as e:
            return _json_err(str(e), status=400)
        if not updated:
            return _json_err("Message not found", status=404)
        sid = updated["session_id"]
        assembled = get_pipeline().assemble_session_output(
            sid,
            composer_state=body.get("composer_state"),
            overlay_latest_snapshot=True,
        )
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "update_message", "message_id": mid})
        return web.json_response({
            "ok": True,
            "message": updated,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "assembled": assembled,
        })

    @routes.delete("/xcn_every_prompt/messages/{message_id}")
    @routes.delete("/xcn_every_prompt/sessions/{session_id}/messages/{message_id}")
    async def ep_message_delete(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        try:
            mid = int(request.match_info["message_id"])
        except ValueError:
            return _json_err("Invalid message id")
        db = get_database()
        msg = db.get_message(mid)
        if not msg:
            return _json_err("Message not found", status=404)
        raw_sid = request.match_info.get("session_id")
        sid = _resolve_sid(raw_sid) if raw_sid is not None else msg["session_id"]
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        denied = _check_message_actor(request, msg, sid)
        if denied is not None:
            return denied
        body = await _read_json(request)
        if not _is_local_host_client(request):
            body = {}
        try:
            seed_val = int(body.get("seed") or 0)
        except (TypeError, ValueError):
            return _json_err("Invalid seed", status=400)
        if not db.delete_message(mid):
            return _json_err("Message not found", status=404)
        clean_cstate = body.get("composer_state")
        if isinstance(clean_cstate, dict):
            clean_cstate = {**clean_cstate, "cached_output_snapshot": None}
        assembled = get_pipeline().assemble_session_output(
            sid,
            composer_state=clean_cstate,
            draft_prompt=str(body.get("draft_prompt") or ""),
            seed=seed_val,
            overlay_latest_snapshot=True,
        )
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "delete_message", "message_id": mid})
        return web.json_response({
            "ok": True,
            "deleted": True,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "images": db.list_session_images(sid),
            "assembled": assembled,
        })

    @routes.post("/xcn_every_prompt/messages/{message_id}/star")
    async def ep_message_star(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            mid = int(request.match_info["message_id"])
        except ValueError:
            return _json_err("Invalid message id")
        db = get_database()
        msg = db.get_message(mid)
        if not msg:
            return _json_err("Message not found or empty", status=404)
        priv = _check_remote_privacy(request, msg["session_id"])
        if priv is not None:
            return priv
        body = await _read_json(request)
        res = db.star_message_to_library(
            mid,
            title=str(body.get("title") or ""),
            kind=str(body.get("kind") or "full"),
            folder=str(body.get("folder") or "From Chat"),
        )
        if not res:
            return _json_err("Message not found or empty", status=404)
        sid = res["message"]["session_id"]
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "star_message", "message_id": mid})
        return web.json_response({"ok": True, **res})

    @routes.post("/xcn_every_prompt/messages/{message_id}/retry")
    async def ep_message_retry(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        run_denied = _check_remote_capability(request, "allow_run")
        if run_denied is not None:
            return run_denied
        try:
            mid = int(request.match_info["message_id"])
        except ValueError:
            return _json_err("Invalid message id")
        msg = get_database().get_message(mid)
        if msg:
            priv = _check_remote_privacy(request, msg["session_id"])
            if priv is not None:
                return priv
        body = await _read_json(request)
        res, status = await asyncio.to_thread(_retry_failed_agent_message, get_pipeline(), mid, body)
        sid = res.get("session_id")
        if sid:
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "retry_message", "message_id": mid})
        if status == 200:
            res["lifecycle"] = get_lifecycle_manager().status()
        return web.json_response(res, status=status)

    @routes.post("/xcn_every_prompt/messages/{message_id}/retry/stream")
    async def ep_message_retry_stream(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        run_denied = _check_remote_capability(request, "allow_run")
        if run_denied is not None:
            return run_denied
        try:
            mid = int(request.match_info["message_id"])
        except ValueError:
            return _json_err("Invalid message id")
        msg = get_database().get_message(mid)
        if msg:
            priv = _check_remote_privacy(request, msg["session_id"])
            if priv is not None:
                return priv
        body = await _read_json(request)
        stream_token = str(body.get("stream_token") or "").strip()[:64] or uuid.uuid4().hex
        is_local = _is_local_host_client(request)

        def _worker(on_stream: Callable[[Dict[str, Any]], None], cancel_event: threading.Event) -> Tuple[str, Dict[str, Any]]:
            res, status = _rerun_single_message(
                get_pipeline(),
                mid,
                body,
                on_stream=on_stream,
                cancel_event=cancel_event,
            )
            sid = res.get("session_id")
            if sid:
                broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "retry_message", "message_id": mid})
            if status == 200:
                res["lifecycle"] = _redact_lifecycle_for_client(get_lifecycle_manager().status(), is_local=is_local)
                return "complete", res
            return "error", {"status": status, **res}

        return await _run_sse_stream(request, stream_token=stream_token, worker_fn=_worker)

    @routes.get("/xcn_every_prompt/sessions/{session_id}")
    async def ep_session_get(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        db = get_database()
        allow_create = request.query.get("create", "1").strip().lower() not in ("0", "false", "no")
        if allow_create and not _is_recently_deleted(sid):
            sess = db.ensure_session(sid)
        else:
            sess = db.get_session(sid)
            if sess is None:
                return web.json_response(
                    {"ok": False, "code": "SESSION_NOT_FOUND", "error": "会话不存在或已被删除"},
                    status=404,
                )
        messages = db.list_messages(sid)
        turns = db.list_turns(sid)
        images = db.list_session_images(sid)
        pipe = get_pipeline()
        assembled = pipe.assemble_session_output(sid, overlay_latest_snapshot=True)
        get_diag_fn = getattr(pipe, "get_last_diagnostic", None)
        last_diag = get_diag_fn(sid) if callable(get_diag_fn) else None
        return web.json_response({
            "ok": True,
            "session": sess,
            "messages": messages,
            "turns": turns,
            "images": images,
            "assembled": assembled,
            "last_diagnostic": last_diag,
        })

    @routes.put("/xcn_every_prompt/sessions/{session_id}")
    @routes.patch("/xcn_every_prompt/sessions/{session_id}")
    async def ep_session_update(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_map")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        if "outputs" in body and not isinstance(body["outputs"], list):
            return _json_err("outputs must be a list", status=400)
        db = get_database()
        if not _is_local_host_client(request):
            if "snapshot_mode" in body or "privacy_mode" in body or "replay_config" in body:
                sm_cand = str(body.get("snapshot_mode") or body.get("privacy_mode") or "").strip().lower()
                rcfg_cand = body.get("replay_config") if isinstance(body.get("replay_config"), dict) else {}
                if sm_cand == "final_only" or str(rcfg_cand.get("privacy_mode") or "").lower() == "final_only":
                    return _json_err("Remote callers cannot alter privacy_mode", status=403)
            if "outputs" in body:
                existing_sess = db.get_session(sid)
                existing_outputs = (existing_sess.get("outputs") or []) if existing_sess else []
                ok_mut, mut_err = db.validate_outputs_mutation(existing_outputs, body["outputs"])
                if not ok_mut:
                    return web.json_response({"ok": False, "code": "ANTI_DISCONNECT", "error": mut_err}, status=400)
                priv = _check_attachment_privacy(request, sid, [
                    out for out in body["outputs"]
                    if isinstance(out, dict) and str(out.get("kind") or "").strip().lower() == "image"
                ])
                if priv is not None:
                    return priv

        if isinstance(body.get("assembly_items"), list):
            for item in body["assembly_items"]:
                if (
                    isinstance(item, dict)
                    and str(item.get("type") or "").lower() == "text"
                    and item.get("source_turn_id") is None
                    and item.get("source_message_id") is None
                ):
                    try:
                        validate_prompt_template(str(item.get("content") or ""))
                    except ValueError as e:
                        return _json_err(str(e), status=400)
        if isinstance(body.get("outputs"), list):
            for out_spec in body["outputs"]:
                if isinstance(out_spec, dict) and str(out_spec.get("kind") or "string").lower() == "string":
                    for item in out_spec.get("items") or []:
                        if (
                            isinstance(item, dict)
                            and str(item.get("type") or "").lower() == "text"
                            and item.get("source_turn_id") is None
                            and item.get("source_message_id") is None
                        ):
                            try:
                                validate_prompt_template(str(item.get("content") or ""))
                            except ValueError as e:
                                return _json_err(str(e), status=400)
        try:
            seed_val = int(body.get("seed") or 0)
        except (TypeError, ValueError):
            return _json_err("Invalid seed", status=400)
        try:
            sess = db.update_session(sid, body)
        except ValueError as e:
            return _json_err(str(e), status=400)
        if not _remote_can_read_post(request):
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "update_session"})
            return web.json_response({"ok": True, "session": {"id": sid, "redacted": True}})
        try:
            assembled = get_pipeline().assemble_session_output(
                sid,
                composer_state=body.get("composer_state"),
                draft_prompt=str(body.get("draft_prompt") or ""),
                seed=seed_val,
                external_text=str(body.get("external_text") or ""),
                overlay_latest_snapshot=True,
            )
        except ValueError as e:
            return _json_err(str(e), status=400)
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "update_session"})
        return web.json_response({
            "ok": True,
            "session": sess,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "images": db.list_session_images(sid),
            "assembled": assembled,
        })

    @routes.delete("/xcn_every_prompt/sessions/{session_id}")
    async def ep_session_delete(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        db = get_database()
        prev_sess = db.get_session(sid)
        prev_pid = str((prev_sess or {}).get("project_id") or "")
        private = _is_session_final_only(prev_sess)
        deleted = db.delete_session(sid)
        _focused_tab_by_session.pop(sid, None)
        for fk in [k for k, v in ws_focus_sessions.items() if isinstance(v, dict) and v.get("session_id") == sid]:
            ws_focus_sessions.pop(fk, None)
        if deleted:
            recently_deleted_sessions[sid] = time.time()
        same_proj = (
            db.list_sessions(project_id=prev_pid, include_temporary=True, include_archived=False)
            if prev_pid
            else []
        )
        if not prev_pid:
            same_proj = [s for s in db.list_sessions(ensure_default=False) if not s.get("project_id")]
        next_sid = str(same_proj[0]["id"]) if same_proj else ""
        if deleted:
            broadcast_event(
                "xcn.session_updated",
                {
                    "session_id": sid,
                    "project_id": prev_pid,
                    "reason": "delete_session",
                    "next_session_id": next_sid,
                },
                private_session=private,
            )
        return web.json_response({
            "ok": True,
            "deleted": deleted,
            "project_id": prev_pid,
            "next_session_id": next_sid,
            "items": same_proj,
        })

    @routes.post("/xcn_every_prompt/sessions/{session_id}/assemble")
    async def ep_session_assemble(request):
        sid = _resolve_sid(request.match_info["session_id"])
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        db = get_database()
        if db.get_session(sid) is None and (
            _is_recently_deleted(sid)
            or body.get("create") is False
            or request.query.get("create", "1").strip().lower() in ("0", "false", "no")
        ):
            return web.json_response(
                {"ok": False, "code": "SESSION_NOT_FOUND", "error": "会话不存在或已被删除"},
                status=404,
            )
        try:
            assembled = get_pipeline().assemble_session_output(
                sid,
                composer_state=body.get("composer_state"),
                draft_prompt=str(body.get("draft_prompt") or ""),
                seed=int(body.get("seed") or 0),
                external_text=str(body.get("external_text") or ""),
                use_trial_cache=True,
                overlay_latest_snapshot=True,
            )
            return web.json_response({"ok": True, "assembled": assembled})
        except ValueError as e:
            return _json_err(str(e), status=400)

    @routes.post("/xcn_every_prompt/sessions/{session_id}/clear_pins")
    async def ep_session_clear_pins(request):
        denied = _check_remote_capability(request, "allow_map")
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        db = get_database()
        db.clear_pins(sid)
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "clear_pins"})
        if not _remote_can_read_post(request):
            return web.json_response({"ok": True, "session": {"id": sid, "redacted": True}})
        turns = db.list_turns(sid)
        messages = db.list_messages(sid)
        assembled = get_pipeline().assemble_session_output(
            sid,
            composer_state=body.get("composer_state"),
            draft_prompt=str(body.get("draft_prompt") or ""),
            seed=int(body.get("seed") or 0),
            overlay_latest_snapshot=True,
        )
        return web.json_response({
            "ok": True,
            "session": db.ensure_session(sid),
            "messages": messages,
            "turns": turns,
            "assembled": assembled,
        })

    @routes.post("/xcn_every_prompt/sessions/{session_id}/reorder_pins")
    async def ep_session_reorder_pins(request):
        denied = _check_remote_capability(request, "allow_map")
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        turn_ids = body.get("turn_ids")
        if not isinstance(turn_ids, list):
            return _json_err("turn_ids must be a list")
        db = get_database()
        turns = db.reorder_pins(sid, turn_ids)
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "reorder_pins"})
        if not _remote_can_read_post(request):
            return web.json_response({"ok": True, "session": {"id": sid, "redacted": True}})
        messages = db.list_messages(sid)
        assembled = get_pipeline().assemble_session_output(
            sid,
            composer_state=body.get("composer_state"),
            overlay_latest_snapshot=True,
        )
        return web.json_response({"ok": True, "messages": messages, "turns": turns, "assembled": assembled})

    @routes.post("/xcn_every_prompt/sessions/{session_id}/turns")
    async def ep_session_add_turn(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info["session_id"])
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        pin_immediately = bool(body.get("pin_immediately", False))
        if pin_immediately:
            denied = _check_remote_capability(request, "allow_map")
            if denied is not None:
                return denied
        turn_engine = str(body.get("engine") or "direct").strip() or "direct"
        if turn_engine not in {"direct", "template", "external", "random_wildcard", "random_library"}:
            run_denied = _check_remote_capability(request, "allow_run")
            if run_denied is not None:
                return run_denied
        state = parse_composer_state(body.get("composer_state"))
        try:
            priv = _check_attachment_privacy(request, sid, body.get("attachments"), state.get("attachments"))
            if priv is not None:
                return priv
            res = await asyncio.to_thread(
                get_pipeline().execute_chat_turn,
                session_id=sid,
                engine=str(body.get("engine") or "direct"),
                text=str(body.get("text") or ""),
                attachments=body.get("attachments"),
                llm_task=str(body.get("llm_task") or "auto"),
                use_context=bool(body.get("use_context", True)),
                context_turn_ids=body.get("context_turn_ids"),
                seed=int(body.get("seed") or 0),
                composer_state=state,
                external_text=str(body.get("external_text") or ""),
                auto_archive=False,
                pin_immediately=pin_immediately,
                actor=_request_actor(request),
            )
            db = get_database()
            broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "add_turn"})
            return web.json_response({
                "ok": True,
                **res,
                "messages": db.list_messages(sid),
                "turns": db.list_turns(sid),
                "images": db.list_session_images(sid),
                "lifecycle": get_lifecycle_manager().status(),
            })
        except ReplayContractError as e:
            return web.json_response(e.diagnostic, status=422)
        except Exception as e:
            logger.exception("Chat turn execution failed")
            return _json_err(str(e), status=400 if isinstance(e, ValueError) else 500)

    @routes.put("/xcn_every_prompt/turns/{turn_id}")
    async def ep_turn_update(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        try:
            tid = int(request.match_info["turn_id"])
        except ValueError:
            return _json_err("Invalid turn id")
        db = get_database()
        existing = db.get_message(tid)
        if not existing:
            return _json_err("Turn not found", status=404)
        priv = _check_remote_privacy(request, existing["session_id"])
        if priv is not None:
            return priv
        denied = _check_message_actor(request, existing, existing["session_id"])
        if denied is not None:
            return denied
        body = await _read_json(request)
        if "pinned" in body or "pinned_order" in body:
            map_denied = _check_remote_capability(request, "allow_map")
            if map_denied is not None:
                return map_denied
        if not _is_local_host_client(request):
            if "response_text" not in body:
                return _json_err("External clients may only update text")
            body = {"response_text": body["response_text"]}
        try:
            updated = db.update_turn(tid, body)
        except ValueError as e:
            return _json_err(str(e), status=400)
        if not updated:
            return _json_err("Turn not found", status=404)
        sid = updated["session_id"]
        assembled = get_pipeline().assemble_session_output(sid, composer_state=body.get("composer_state"))
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "update_turn", "turn_id": tid})
        return web.json_response({
            "ok": True,
            "turn": updated,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "assembled": assembled,
        })

    @routes.post("/xcn_every_prompt/turns/{turn_id}/star")
    async def ep_turn_star(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            tid = int(request.match_info["turn_id"])
        except ValueError:
            return _json_err("Invalid turn id")
        db = get_database()
        existing = db.get_message(tid)
        if not existing:
            return _json_err("Turn not found or empty", status=404)
        priv = _check_remote_privacy(request, existing["session_id"])
        if priv is not None:
            return priv
        body = await _read_json(request)
        res = db.star_turn_to_library(
            tid,
            title=str(body.get("title") or ""),
            kind=str(body.get("kind") or "full"),
            folder=str(body.get("folder") or "From Chat"),
        )
        if not res:
            return _json_err("Turn not found or empty", status=404)
        sid = res["turn"]["session_id"]
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "star_turn", "turn_id": tid})
        return web.json_response({"ok": True, **res})

    @routes.delete("/xcn_every_prompt/turns/{turn_id}")
    async def ep_turn_delete(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        try:
            tid = int(request.match_info["turn_id"])
        except ValueError:
            return _json_err("Invalid turn id")
        db = get_database()
        msg = db.get_message(tid)
        if not msg:
            return _json_err("Turn not found", status=404)
        sid = msg["session_id"]
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        denied = _check_message_actor(request, msg, sid)
        if denied is not None:
            return denied
        body = await _read_json(request)
        if _is_local_host_client(request):
            db.delete_turn(tid)
        else:
            db.delete_message(tid)
            body = {}
        clean_cstate = body.get("composer_state")
        if isinstance(clean_cstate, dict):
            clean_cstate = {**clean_cstate, "cached_output_snapshot": None}
        assembled = get_pipeline().assemble_session_output(
            sid,
            composer_state=clean_cstate,
            draft_prompt=str(body.get("draft_prompt") or ""),
            seed=int(body.get("seed") or 0),
        )
        broadcast_event("xcn.session_updated", {"session_id": sid, "reason": "delete_turn", "turn_id": tid})
        return web.json_response({
            "ok": True,
            "deleted": True,
            "messages": db.list_messages(sid),
            "turns": db.list_turns(sid),
            "images": db.list_session_images(sid),
            "assembled": assembled,
        })

    # --- Composer Execution & Preview ---

    @routes.post("/xcn_every_prompt/composer/preview")
    async def ep_composer_preview(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        body = await _read_json(request)
        cstate = parse_composer_state(body.get("composer_state"))
        if str(cstate.get("session_id") or "").strip():
            cstate["session_id"] = _resolve_sid(cstate["session_id"])
            priv = _check_remote_privacy(request, cstate["session_id"])
            if priv is not None:
                return priv
        try:
            res = get_pipeline().preview_cpu_only(
                prompt=str(body.get("prompt") or ""),
                engine=str(body.get("engine") or "direct"),
                seed=int(body.get("seed") or 0),
                composer_state=cstate,
            )
            return web.json_response({"ok": True, **res})
        except Exception as e:
            return _json_err(str(e))

    @routes.post("/xcn_every_prompt/composer/run")
    async def ep_composer_run(request):
        denied = _check_remote_capability(request, "allow_run")
        if denied is not None:
            return denied
        body = await _read_json(request)
        cstate = parse_composer_state(body.get("composer_state"))
        sid = None
        if "session_id" in cstate or "session_id" in body:
            sid = _resolve_sid(cstate.get("session_id", body.get("session_id")))
            cstate["session_id"] = sid
            priv = _check_remote_privacy(request, sid)
            if priv is not None:
                return priv
        can_read_post = _remote_can_read_post(request)
        try:
            priv = _check_attachment_privacy(
                request, sid, body.get("attachments"), cstate.get("attachments"),
                input_binding=body.get("input_binding"),
            )
            if priv is not None:
                return priv
            if "attachments" in body:
                cstate.setdefault("attachments", body["attachments"])
            res = await asyncio.to_thread(
                get_pipeline().run,
                prompt=str(body.get("prompt") or ""),
                engine=str(body.get("engine") or "direct"),
                llm_task=str(body.get("llm_task") or "auto"),
                seed=int(body.get("seed") or 0),
                auto_archive=bool(body.get("auto_archive", False)),
                composer_state=cstate,
                external_text=str(body.get("external_text") or ""),
                record_history=bool(body.get("record_history", False)),
                actor=_request_actor(request),
            )
            if not can_read_post:
                return web.json_response({"ok": True, "redacted": True})
            return web.json_response({"ok": True, **res, "lifecycle": get_lifecycle_manager().status()})
        except ReplayContractError as e:
            if not can_read_post:
                return web.json_response({"ok": False, "code": e.diagnostic.get("code"), "redacted": True}, status=422)
            return web.json_response(e.diagnostic, status=422)
        except Exception as e:
            logger.exception("Composer run failed")
            status = 400 if isinstance(e, ValueError) else 500
            if not can_read_post:
                return web.json_response({"ok": False, "code": "EXECUTION_ERROR", "redacted": True}, status=status)
            return _json_err(str(e), status=status)

    # --- Prompt Library CRUD & Workflow Importer ---

    @routes.get("/xcn_every_prompt/library")
    async def ep_library_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        q = request.query.get("q", "")
        kind = request.query.get("kind", "")
        folder = request.query.get("folder", "")
        fav = request.query.get("favorite", "").lower() in ("1", "true", "yes")
        limit = int(request.query.get("limit", "200"))
        offset = int(request.query.get("offset", "0"))
        db = get_database()
        items = db.search_prompts(query=q, kind=kind, folder=folder, favorite_only=fav, limit=limit, offset=offset)
        folders = db.list_folders(kind=kind or None)
        is_lb = _is_local_host_client(request)
        return web.json_response({
            "ok": True,
            "items": items,
            "folders": folders,
            "prompts_dir": str(db.prompts_dir) if is_lb else "",
        })

    @routes.post("/xcn_every_prompt/library")
    async def ep_library_create(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        content = str(body.get("content") or "").strip()
        if not content:
            return _json_err("Prompt content cannot be empty")
        item = get_database().create_prompt(
            title=str(body.get("title") or ""),
            content=content,
            kind=str(body.get("kind") or "full"),
            folder=str(body.get("folder") or "Default"),
            tags=body.get("tags") if isinstance(body.get("tags"), list) else [],
            notes=str(body.get("notes") or ""),
            favorite=bool(body.get("favorite", False)),
        )
        return web.json_response({"ok": True, "item": item})

    @routes.put("/xcn_every_prompt/library/{id}")
    async def ep_library_update(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            pid = int(request.match_info["id"])
        except ValueError:
            return _json_err("Invalid prompt id")
        body = await _read_json(request)
        updated = get_database().update_prompt(pid, body)
        if not updated:
            return _json_err("Prompt not found", status=404)
        return web.json_response({"ok": True, "item": updated})

    @routes.delete("/xcn_every_prompt/library/{id}")
    async def ep_library_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            pid = int(request.match_info["id"])
        except ValueError:
            return _json_err("Invalid prompt id")
        ok = get_database().delete_prompt(pid)
        return web.json_response({"ok": True, "deleted": ok})

    @routes.post("/xcn_every_prompt/library/roll")
    async def ep_library_roll(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        seed = body.get("seed")
        item = get_database().roll_random_prompt(
            kind=str(body.get("kind") or "full"),
            folder=str(body.get("folder") or ""),
            favorite_only=bool(body.get("favorite_only", False)),
            query=str(body.get("query") or ""),
            seed=int(seed) if seed is not None else None,
        )
        return web.json_response({"ok": True, "item": item})

    @routes.get("/xcn_every_prompt/library/export")
    async def ep_library_export(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        return web.json_response({"ok": True, "data": get_database().export_library()})

    @routes.post("/xcn_every_prompt/library/import")
    async def ep_library_import(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        payload = body.get("data") if isinstance(body.get("data"), dict) else body
        summary = get_database().import_library(payload)
        return web.json_response({"ok": True, **summary})

    @routes.post("/xcn_every_prompt/library/import_workflow")
    async def ep_library_import_workflow(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        workflow = body.get("workflow")
        source_name = str(body.get("source_name") or "Workflow")
        commit = bool(body.get("commit", False))
        if isinstance(workflow, str):
            try:
                workflow = json.loads(workflow)
            except Exception as e:
                return _json_err(f"Invalid workflow JSON: {e}")
        if not isinstance(workflow, dict):
            return _json_err("Missing workflow object")
        extracted = extract_prompts_from_workflow(workflow, source_name=source_name)
        if commit:
            summary = get_database().import_library({"prompts": extracted})
            return web.json_response({"ok": True, "items": extracted, **summary})
        return web.json_response({"ok": True, "items": extracted})

    # --- Auto-History Archive ---

    @routes.get("/xcn_every_prompt/history")
    async def ep_history_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        q = request.query.get("q", "")
        fav = request.query.get("favorite", "").lower() in ("1", "true", "yes")
        source_mode = request.query.get("source_mode", "")
        limit = int(request.query.get("limit", "100"))
        offset = int(request.query.get("offset", "0"))
        items = get_database().list_history(
            query=q, favorite_only=fav, source_mode=source_mode, limit=limit, offset=offset
        )
        return web.json_response({"ok": True, "items": items})

    @routes.get("/xcn_every_prompt/run_snapshots")
    async def ep_run_snapshots_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        session_id = request.query.get("session_id", "").strip()
        is_local = _is_local_host_client(request)
        if session_id:
            session_id = _resolve_sid(session_id)
            denied = _check_remote_privacy(request, session_id)
            if denied is not None:
                return denied
        try:
            limit = max(1, min(200, int(request.query.get("limit", "50"))))
        except ValueError:
            limit = 50

        db = get_database()
        items = db.list_all_run_snapshots(session_id=session_id, limit=limit, exclude_final_only=not is_local)
        return web.json_response({"ok": True, "items": items})

    @routes.post("/xcn_every_prompt/history/{id}/favorite")
    async def ep_history_favorite(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            hid = int(request.match_info["id"])
        except ValueError:
            return _json_err("Invalid history id")
        body = await _read_json(request)
        item = get_database().set_history_favorite(
            hid,
            bool(body.get("favorite", True)),
            notes=body.get("notes"),
        )
        if not item:
            return _json_err("History entry not found", status=404)
        return web.json_response({"ok": True, "item": item})

    @routes.post("/xcn_every_prompt/history/{id}/promote")
    async def ep_history_promote(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            hid = int(request.match_info["id"])
        except ValueError:
            return _json_err("Invalid history id")
        body = await _read_json(request)
        created = get_database().promote_history_to_library(
            hid,
            title=str(body.get("title") or ""),
            kind=str(body.get("kind") or "full"),
            folder=str(body.get("folder") or "From History"),
            use_raw=bool(body.get("use_raw", False)),
        )
        if not created:
            return _json_err("History entry not found", status=404)
        return web.json_response({"ok": True, "item": created})

    @routes.delete("/xcn_every_prompt/history/{id}")
    async def ep_history_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            hid = int(request.match_info["id"])
        except ValueError:
            return _json_err("Invalid history id")
        return web.json_response({"ok": True, "deleted": get_database().delete_history(hid)})

    @routes.post("/xcn_every_prompt/history/clear")
    async def ep_history_clear(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        removed = get_database().clear_unstarred_history()
        return web.json_response({"ok": True, "removed": removed})

    # --- Tag Dictionary (Danbooru + ZH + @artist) ---

    @routes.get("/xcn_every_prompt/tags/search")
    async def ep_tags_search(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        q = request.query.get("q", "")
        category = request.query.get("category", "all")
        limit = int(request.query.get("limit", "30"))
        items = await asyncio.to_thread(get_tag_dictionary().search, q, category=category, limit=limit)
        return web.json_response({"ok": True, "items": items})

    @routes.post("/xcn_every_prompt/tags/rebuild")
    async def ep_tags_rebuild(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        info = await asyncio.to_thread(get_tag_dictionary().rebuild)
        return web.json_response({"ok": True, **info})

    @routes.get("/xcn_every_prompt/tags/repos")
    async def ep_tags_repos(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        status = await asyncio.to_thread(get_upstream_repos_status, get_config_manager())
        return web.json_response({"ok": True, **status})

    @routes.post("/xcn_every_prompt/tags/sync")
    async def ep_tags_sync(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        include_dbr = bool(body.get("include_dbr", True)) if isinstance(body, dict) else True
        force_rebuild = bool(body.get("force_rebuild", False)) if isinstance(body, dict) else False
        result = await asyncio.to_thread(
            sync_upstream_tag_repos,
            config_manager=get_config_manager(),
            tag_dict=get_tag_dictionary(),
            include_dbr=include_dbr,
            force_rebuild=force_rebuild,
        )
        if result.get("ok"):
            return web.json_response(result)
        status_code = 409 if result.get("busy") else 502
        return web.json_response(result, status=status_code)

    @routes.get("/xcn_every_prompt/tags/custom")
    async def ep_tags_custom_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        q = request.query.get("q", "")
        try:
            limit = int(request.query.get("limit", "200"))
        except ValueError:
            limit = 200
        items = await asyncio.to_thread(get_tag_dictionary().list_custom_tags, query=q, limit=limit)
        return web.json_response({"ok": True, "items": items})

    @routes.post("/xcn_every_prompt/tags/custom")
    async def ep_tags_custom_upsert(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        try:
            item = await asyncio.to_thread(
                get_tag_dictionary().upsert_custom_tag,
                name=body.get("name", ""),
                category=body.get("category", 0),
                zh=body.get("zh", ""),
                aliases=body.get("aliases", ""),
                post_count=body.get("post_count", 1000),
            )
        except ValueError as e:
            return _json_err(str(e))
        return web.json_response({"ok": True, "item": item})

    @routes.delete("/xcn_every_prompt/tags/custom")
    async def ep_tags_custom_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        name = request.query.get("name") or str((await _read_json(request)).get("name") or "")
        deleted = await asyncio.to_thread(get_tag_dictionary().delete_custom_tag, name)
        return web.json_response({"ok": True, "deleted": deleted})

    # --- Wildcards (O(1) Indexed) ---

    @routes.get("/xcn_every_prompt/wildcards")
    async def ep_wildcards_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        q = request.query.get("q", "")
        limit = int(request.query.get("limit", "150"))
        counts = request.query.get("counts", "").lower() in ("1", "true", "yes")
        force = request.query.get("refresh", "").lower() in ("1", "true", "yes")
        writable_only = request.query.get("writable_only", "").lower() in ("1", "true", "yes")
        wc = get_wildcard_engine()
        if force:
            wc.scan(force=True)
        items = await asyncio.to_thread(
            wc.list_wildcards, q, limit=limit, include_line_counts=counts, writable_only=writable_only,
        )
        return web.json_response({"ok": True, "items": items, "writable_dir": str(wc.get_writable_dir())})

    @routes.get("/xcn_every_prompt/wildcards/content")
    async def ep_wildcards_content(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        name = request.query.get("name", "").strip()
        if not name:
            return _json_err("Missing wildcard name")
        try:
            preview_lines = max(1, min(200, int(request.query.get("preview_lines", "40"))))
        except ValueError:
            preview_lines = 40
        try:
            info = await asyncio.to_thread(
                get_wildcard_engine().read_wildcard_content, name, preview_lines=preview_lines,
            )
        except FileNotFoundError as e:
            return _json_err(str(e), status=404)
        return web.json_response({"ok": True, **info})

    @routes.post("/xcn_every_prompt/wildcards")
    async def ep_wildcards_save(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        name = str(body.get("name") or "")
        content = body.get("content")
        overwrite = body.get("overwrite", True)
        if not isinstance(content, str):
            return _json_err("Wildcard content must be a string")
        if not isinstance(overwrite, bool):
            return _json_err("overwrite must be a boolean")
        try:
            saved = await asyncio.to_thread(
                get_wildcard_engine().save_local_wildcard, name, content, overwrite=overwrite,
            )
        except ValueError as e:
            return _json_err(str(e))
        except FileExistsError as e:
            return _json_err(str(e), status=409)
        except PermissionError as e:
            return _json_err(str(e), status=403)
        return web.json_response({"ok": True, "item": saved})

    @routes.post("/xcn_every_prompt/wildcards/clone")
    async def ep_wildcards_clone(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        source_name = str(body.get("source_name") or "")
        new_name = str(body.get("new_name") or "")
        try:
            cloned = await asyncio.to_thread(
                get_wildcard_engine().clone_to_local, source_name, new_name=new_name,
            )
        except FileNotFoundError as e:
            return _json_err(str(e), status=404)
        except ValueError as e:
            return _json_err(str(e))
        except FileExistsError as e:
            return _json_err(str(e), status=409)
        return web.json_response({"ok": True, "item": cloned})

    @routes.delete("/xcn_every_prompt/wildcards")
    async def ep_wildcards_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        name = (request.query.get("name") or str((await _read_json(request)).get("name") or "")).strip()
        if not name:
            return _json_err("Missing wildcard name")
        try:
            deleted = await asyncio.to_thread(get_wildcard_engine().delete_local_wildcard, name)
        except FileNotFoundError as e:
            return _json_err(str(e), status=404)
        except PermissionError as e:
            return _json_err(str(e), status=403)
        except ValueError as e:
            return _json_err(str(e))
        return web.json_response({"ok": True, "deleted": deleted})

    @routes.post("/xcn_every_prompt/wildcards/roll")
    async def ep_wildcards_roll(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        body = await _read_json(request)
        template = str(body.get("template") or "")
        seed = body.get("seed")
        resolved = await asyncio.to_thread(
            get_wildcard_engine().resolve_text,
            template,
            int(seed) if seed is not None else None,
        )
        return web.json_response({"ok": True, "result": resolved})

    # --- Rule Sets ("正义塑炼" / Tag-Aware Cleanup) ---

    @routes.get("/xcn_every_prompt/rules")
    async def ep_rules_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        db = get_database()
        is_lb = _is_local_host_client(request)
        return web.json_response({
            "ok": True,
            "items": db.list_rule_sets(),
            "rules_dir": str(db.rules_dir) if is_lb else "",
        })

    @routes.post("/xcn_every_prompt/rules")
    async def ep_rules_upsert(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        fields = {
            key: coerce(body[key])
            for key, coerce in (
                ("name", str), ("description", str), ("deduplicate", bool),
                ("normalize_commas", bool), ("expose_as_role", bool),
            )
            if body.get(key) is not None
        }
        if body.get("rules") is not None:
            if not isinstance(body["rules"], list):
                return _json_err("rules must be a list")
            fields["rules"] = body["rules"]
        try:
            rs = get_database().upsert_rule_set(rule_set_id=body.get("id"), **fields)
        except (TypeError, ValueError) as exc:
            return _json_err(str(exc))
        return web.json_response({"ok": True, "item": rs})

    @routes.delete("/xcn_every_prompt/rules/{id}")
    async def ep_rules_delete(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        try:
            rid = int(request.match_info["id"])
        except ValueError:
            return _json_err("Invalid rule set id")
        return web.json_response({"ok": True, "deleted": get_database().delete_rule_set(rid)})

    # --- Pure Function Processors ---

    @routes.get("/xcn_every_prompt/processors")
    async def ep_processors_list(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        return web.json_response({
            "ok": True,
            "items": list_active_processors(cfg_mgr, db=get_database()),
            "custom_python_processors": list_custom_python_processors(cfg_mgr),
            "disabled_fn_ids": list((cfg_mgr.get().get("roles") or {}).get("disabled_fn_ids") or []),
            "processors_dir": str(cfg_mgr.get_custom_processors_dir()),
        })

    @routes.post("/xcn_every_prompt/processors/test")
    async def ep_processors_test(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        fn_id = body.get("fn_id")
        if not isinstance(fn_id, str) or not fn_id.startswith("fn:"):
            return _json_err("仅支持试跑 fn:* 纯函数处理器")
        text = body.get("text", "")
        if not isinstance(text, str):
            return _json_err("text 必须为字符串")
        try:
            res = await asyncio.to_thread(
                test_fn_processor,
                fn_id,
                text,
                config_manager=get_config_manager(),
                db=get_database(),
                allow_disabled=True,
            )
        except ValueError as exc:
            return _json_err(str(exc))
        except Exception as exc:
            return _json_err(str(exc), status=422)
        return web.json_response({"ok": True, **res})

    # --- Direct LLM Test & Direct WD14 Tagging Endpoints ---

    @routes.post("/xcn_every_prompt/llm/test")
    async def ep_llm_test(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        profile = body.get("profile")
        if not isinstance(profile, dict):
            profile = get_config_manager().get_llm_profile(str(body.get("profile_id") or "default"))
        try:
            res = await asyncio.to_thread(get_llm_engine().test_profile, profile)
            return web.json_response(res)
        except Exception as e:
            return _json_err(str(e))

    @routes.post("/xcn_every_prompt/llm/preload")
    async def ep_llm_preload(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        profile_id = str(body.get("profile_id") or "").strip() or None
        profile_override = body.get("profile") if isinstance(body.get("profile"), dict) else None
        target = str(body.get("target") or "ram").strip().lower()
        if target not in ("ram", "vram"):
            return _json_err("target must be 'ram' or 'vram'", status=400)
        try:
            llm_eng = get_llm_engine()
            preload_fn = getattr(llm_eng, "preload_profile", None)
            if not callable(preload_fn):
                return _json_err("Current LLM engine does not support preloading", status=400)
            res = await asyncio.to_thread(
                preload_fn,
                profile_id=profile_id,
                profile_override=profile_override,
                target=target,
            )
            return web.json_response(res, status=200 if res.get("ok") else 400)
        except Exception as e:
            logger.exception("LLM preload failed")
            return _json_err(str(e), status=400 if isinstance(e, ValueError) else 500)

    @routes.get("/xcn_every_prompt/llm/runtime_status")
    async def ep_llm_runtime_status(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        cfg_mgr = get_config_manager()
        is_lb = _is_local_host_client(request)
        status = await asyncio.to_thread(cfg_mgr.get_llama_server_status)
        install_state = get_llama_install_state()
        return web.json_response({
            "ok": True,
            "llama_server": status if is_lb else {"found": bool(status.get("found")), "tag": status.get("tag", ""), "backend": status.get("backend", "")},
            "install_state": install_state if is_lb else {
                "installing": bool(install_state.get("installing")),
                "stage": install_state.get("stage", "idle"),
                "percent": int(install_state.get("percent") or 0),
            },
        })

    @routes.post("/xcn_every_prompt/llm/install_runtime")
    async def ep_llm_install_runtime(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        backend = str(body.get("backend") or "auto").strip().lower()
        if backend not in ("auto", "cuda", "vulkan", "cpu"):
            return _json_err("backend must be 'auto', 'cuda', 'vulkan', or 'cpu'", status=400)
        force = bool(body.get("force", False))
        cfg_mgr = get_config_manager()
        try:
            res = await asyncio.to_thread(
                install_llama_server,
                cfg_mgr,
                backend=backend,
                force=force,
                before_swap=get_llm_engine().unload,
            )
            status = await asyncio.to_thread(cfg_mgr.get_llama_server_status)
            return web.json_response({
                **res,
                "llama_server": status,
                "install_state": get_llama_install_state(),
            })
        except Exception as e:
            logger.exception("llama-server auto-install failed")
            return _json_err(str(e), status=500)

    @routes.post("/xcn_every_prompt/tagger/tag")
    async def ep_tagger_tag(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        body = await _read_json(request)
        fnames = body.get("attachments") or []
        if isinstance(fnames, str):
            fnames = [fnames]
        store = get_pipeline().attachments
        paths = []
        for item in fnames:
            fn = item.get("filename") if isinstance(item, dict) else str(item)
            p = store.resolve_safe(fn)
            if p is not None:
                paths.append(p)
        if not paths:
            return _json_err("No valid image attachments provided")
        overrides = body.get("overrides") if isinstance(body.get("overrides"), dict) else None
        try:
            res = await asyncio.to_thread(get_wd14_engine().tag_images, paths, overrides=overrides)
            return web.json_response({"ok": True, **res, "lifecycle": get_lifecycle_manager().status()})
        except Exception as e:
            logger.exception("WD14 tagging failed")
            return _json_err(str(e), status=500)

    # --- Standalone WebUI & Session Echo Endpoints ---

    def _render_webapp_html() -> str:
        js_path = _WEBAPP_DIR / "xcn_webapp.js"
        css_path = _WEBAPP_DIR / "webapp.css"
        v = int(js_path.stat().st_mtime) if js_path.is_file() else int(time.time())
        css_link = (
            f'<link rel="stylesheet" href="/xcn_every_prompt/webapp/webapp.css?v={v}" />'
            if css_path.is_file()
            else '<link rel="stylesheet" href="/extensions/xcn-every-prompt/css/studio.css" />'
        )
        return (
            "<!doctype html>\n"
            '<html lang="zh-CN" class="dark">\n'
            "<head>\n"
            '  <meta charset="utf-8" />\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1" />\n'
            "  <title>XCN Every Prompt · 独立工作台</title>\n"
            f"  {css_link}\n"
            "  <style>html,body,#xcn-webapp-root{margin:0;padding:0;height:100%;width:100%;background:#09090b;color:#fafafa;overflow:hidden;}</style>\n"
            "</head>\n"
            "<body>\n"
            '  <div id="xcn-webapp-root" class="xcn-scope"></div>\n'
            f'  <script type="module" src="/xcn_every_prompt/webapp/xcn_webapp.js?v={v}"></script>\n'
            "</body>\n"
            "</html>\n"
        )

    @routes.get("/xcn")
    @routes.get("/xcn/")
    @routes.get("/xcn_every_prompt/app")
    async def ep_webapp_index(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        if not (_WEBAPP_DIR / "xcn_webapp.js").is_file():
            return web.Response(
                text="XCN WebApp bundle not built yet. Run `npm run build` in frontend/.",
                status=503,
                content_type="text/plain",
                charset="utf-8",
            )
        return web.Response(
            text=_render_webapp_html(),
            content_type="text/html",
            charset="utf-8",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @routes.get("/xcn_every_prompt/webapp/{tail:.*}")
    async def ep_webapp_asset(request):
        denied = _deny_remote_admin(request)
        if denied is not None:
            return denied
        raw_tail = str(request.match_info.get("tail") or "").strip().lstrip("/")
        if not raw_tail or ".." in Path(raw_tail).parts:
            return web.Response(status=404, text="Not found")
        try:
            root_resolved = _WEBAPP_DIR.resolve()
            target = (root_resolved / raw_tail).resolve()
            target.relative_to(root_resolved)
        except (ValueError, OSError):
            return web.Response(status=404, text="Not found")
        if not target.is_file():
            return web.Response(status=404, text="Not found")
        return web.FileResponse(
            str(target),
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    def _resolve_copy_image_path(
        source: str,
        filename: str,
        *,
        subfolder: str = "",
        comfy_type: str = "output",
    ) -> Optional[Path]:
        src_kind = str(source or "").strip().lower()
        raw_fname = str(filename or "").strip()
        if not raw_fname or "\x00" in raw_fname:
            return None
        if src_kind == "attachment":
            return get_pipeline().attachments.resolve_safe(raw_fname)
        if src_kind == "comfy":
            if "/" in raw_fname or "\\" in raw_fname or raw_fname in (".", ".."):
                return None
            ctype = str(comfy_type or "output").strip().lower() or "output"
            if ctype not in ("output", "temp", "input"):
                return None
            raw_sub = str(subfolder or "").strip().replace("\\", "/")
            sub_parts = [p for p in raw_sub.split("/") if p]
            if any(p in (".", "..") or ":" in p for p in sub_parts):
                return None
            base_dirs: List[Path] = []
            if ctype == "input" and injected_input_dirs:
                base_dirs.extend(injected_input_dirs)
            comfy_dirs = _get_comfy_dirs()
            if ctype in comfy_dirs:
                base_dirs.append(comfy_dirs[ctype])
            else:
                cfg_mgr = get_config_manager()
                if cfg_mgr.comfy_root:
                    base_dirs.append(cfg_mgr.comfy_root / ctype)
            for bdir in base_dirs:
                try:
                    resolved_base = bdir.resolve()
                    cand = (resolved_base / Path(*sub_parts) / raw_fname).resolve() if sub_parts else (resolved_base / raw_fname).resolve()
                except Exception:
                    continue
                if cand.is_relative_to(resolved_base) and cand.is_file():
                    return cand
        return None

    @routes.get("/xcn_every_prompt/images/export")
    async def ep_image_export(request):
        """Stream a PNG with guaranteed `XCN_Every_Prompt` plugin metadata (and optional ComfyUI generation metadata)."""
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        source = str(request.query.get("source") or "comfy").strip().lower()
        filename = str(request.query.get("filename") or "").strip()
        subfolder = str(request.query.get("subfolder") or "").strip()
        comfy_type = str(request.query.get("type") or "output").strip().lower() or "output"
        include_meta = str(request.query.get("include_metadata") or "").strip().lower() in ("1", "true", "yes")
        fb_filename = str(request.query.get("comfy_filename") or "").strip()
        fb_subfolder = str(request.query.get("comfy_subfolder") or subfolder).strip()
        fb_type = str(request.query.get("comfy_type") or "output").strip().lower() or "output"

        target = _resolve_copy_image_path(source, filename, subfolder=subfolder, comfy_type=comfy_type)
        if target is None:
            return _json_err("Image not found", status=404)
        if source == "attachment" and not _is_local_host_client(request):
            owners = get_database().find_sessions_for_attachment(target.name)
            if any(_is_session_final_only(s) for s in owners):
                return web.json_response(
                    {"ok": False, "code": "PRIVACY_FINAL_ONLY", "error": "该图片归属于 final_only 隐私会话。"},
                    status=403,
                )
        fb_path = (
            _resolve_copy_image_path("comfy", fb_filename, subfolder=fb_subfolder, comfy_type=fb_type)
            if (source == "attachment" and include_meta and fb_filename)
            else None
        )
        try:
            png_bytes, _info = await asyncio.to_thread(
                encode_image_for_copy,
                target,
                include_generation_metadata=include_meta,
                fallback_metadata_path=fb_path,
            )
            return web.Response(
                body=png_bytes,
                content_type="image/png",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
            )
        except Exception as exc:
            logger.exception("Image export failed")
            return _json_err(f"图片导出失败：{exc}", status=500)

    @routes.post("/xcn_every_prompt/images/copy")
    async def ep_image_copy(request):
        """Prepare PNG with `XCN_Every_Prompt` metadata (clean or full) and copy directly to OS clipboard on localhost."""
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        body = await _read_json(request)
        source = str(body.get("source") or "comfy").strip().lower()
        filename = str(body.get("filename") or "").strip()
        subfolder = str(body.get("subfolder") or "").strip()
        comfy_type = str(body.get("type") or "output").strip().lower() or "output"
        include_meta = bool(body.get("include_metadata", False))
        fb_filename = str(body.get("comfy_filename") or "").strip()
        fb_subfolder = str(body.get("comfy_subfolder") or subfolder).strip()
        fb_type = str(body.get("comfy_type") or "output").strip().lower() or "output"

        target = _resolve_copy_image_path(source, filename, subfolder=subfolder, comfy_type=comfy_type)
        if target is None:
            return _json_err("找不到要复制的图片文件", status=404)
        is_local = _is_local_host_client(request)
        if source == "attachment" and not is_local:
            owners = get_database().find_sessions_for_attachment(target.name)
            if any(_is_session_final_only(s) for s in owners):
                return web.json_response(
                    {"ok": False, "code": "PRIVACY_FINAL_ONLY", "error": "该图片归属于 final_only 隐私会话。"},
                    status=403,
                )
        fb_path = (
            _resolve_copy_image_path("comfy", fb_filename, subfolder=fb_subfolder, comfy_type=fb_type)
            if (source == "attachment" and include_meta and fb_filename)
            else None
        )
        try:
            png_bytes, meta_info = await asyncio.to_thread(
                encode_image_for_copy,
                target,
                include_generation_metadata=include_meta,
                fallback_metadata_path=fb_path,
            )
        except Exception as exc:
            logger.exception("Image copy encoding failed")
            return _json_err(f"图片处理失败：{exc}", status=500)

        from urllib.parse import urlencode

        q_params: Dict[str, str] = {
            "source": source,
            "filename": filename,
            "include_metadata": "1" if include_meta else "0",
        }
        if source == "comfy":
            q_params["type"] = comfy_type
            if subfolder:
                q_params["subfolder"] = subfolder
        elif fb_filename:
            q_params["comfy_filename"] = fb_filename
            q_params["comfy_type"] = fb_type
            if fb_subfolder:
                q_params["comfy_subfolder"] = fb_subfolder
        export_url = f"/xcn_every_prompt/images/export?{urlencode(q_params)}"

        if is_local:
            ok_clip, clip_reason = await asyncio.to_thread(copy_png_bytes_to_windows_clipboard, png_bytes)
            if ok_clip:
                return web.json_response({
                    "ok": True,
                    "copied_via": "os_clipboard",
                    "export_url": export_url,
                    **meta_info,
                })
            logger.debug("OS clipboard copy fallback (%s), returning export_url", clip_reason)

        return web.json_response({
            "ok": True,
            "copied_via": "browser_fallback",
            "export_url": export_url,
            **meta_info,
        })

    @routes.post("/xcn_every_prompt/sessions/{id_or_alias}/echo")
    async def ep_session_echo(request):
        denied = _check_remote_capability(request, "allow_read_post")
        if denied is not None:
            return denied
        sid = _resolve_sid(request.match_info.get("id_or_alias", ""))
        priv = _check_remote_privacy(request, sid)
        if priv is not None:
            return priv
        body = await _read_json(request)
        role_name = str(body.get("role_name") or "工作流回流").strip() or "工作流回流"
        caption = str(body.get("caption") or "").strip()
        raw_atts = body.get("attachments")
        if not isinstance(raw_atts, list):
            raw_atts = []
        safe_atts: List[Dict[str, Any]] = []
        for item in raw_atts:
            if isinstance(item, dict) and str(item.get("filename") or "").strip():
                safe_atts.append({
                    "filename": str(item.get("filename") or "").strip(),
                    "subfolder": str(item.get("subfolder") or "").strip(),
                    "type": str(item.get("type") or item.get("comfy_type") or "output").strip(),
                    "name": str(item.get("name") or item.get("filename") or "").strip(),
                    "media_type": str(item.get("media_type") or "").strip(),
                    "mime": str(item.get("mime") or "").strip(),
                    "url": str(item.get("url") or "").strip(),
                })
        if not safe_atts and not caption:
            return _json_err("Echo requires at least one attachment or non-empty caption", status=400)
        target_mode = str(body.get("target_mode") or "message").strip().lower()
        if target_mode not in ("message", "snapshot"):
            target_mode = "message"
        try:
            res = await asyncio.to_thread(
                record_echo_message,
                session_id=sid,
                role_name=role_name,
                attachments=safe_atts,
                caption=caption,
                node_id=str(body.get("node_id") or ""),
                prompt_id=str(body.get("prompt_id") or ""),
                target_mode=target_mode,
                pipeline=get_pipeline(),
                emit_event=True,
            )
            db = get_database()
            pipe = get_pipeline()
            actual_sid = res["session_id"]
            assembled = pipe.assemble_session_output(actual_sid)
            return web.json_response({
                "ok": True,
                "session_id": actual_sid,
                "snapshot": res.get("snapshot"),
                "message": res["message"],
                "actor": res["actor"],
                "messages": db.list_messages(actual_sid),
                "turns": db.list_turns(actual_sid),
                "images": db.list_session_images(actual_sid),
                "assembled": assembled,
            })
        except Exception as e:
            logger.exception("Session echo failed")
            return _json_err(str(e), status=500)

    _ROUTES_REGISTERED = True
    logger.info("[XCN Every Prompt] Registered REST/MCP/SSE/WebApp endpoints under /xcn_every_prompt/* and /xcn")
    return True
