"""ComfyUI node definition for XCN Every Prompt (Q->Process->A Chat Timeline & Studio Node)."""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Dict, List, Optional

from .config import get_config_manager
from .database import get_database
from .echo import is_echo_actor, record_echo_message, resolve_echo_session_id
from .handoff import build_session_snapshot
from .lifecycle import get_lifecycle_manager
from .pipeline import PromptPipeline, ReplayContractError, get_pipeline, parse_composer_state
from .processors import resolve_processor
from .run_lifecycle import get_run_lifecycle_manager
from .template_engine import template_uses_external, template_uses_skill

LLM_TASK_CHOICES = [
    "auto",
    "expand_nl",
    "brainstorm",
    "refine_tags",
    "zh_to_prompt",
    "describe_image",
    "custom",
]

QUEUE_MODE_CHOICES = [
    "frozen",
    "live",
]


_UNWIRED = object()


class FlexibleOutputTuple(tuple):
    """Tuple exposing default base outputs to /object_info while accepting dynamic ComfyUI slot indices."""

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, int) and index >= len(self):
            return "*"
        return super().__getitem__(index)


class XCN_EveryPrompt:
    """All-in-One Multimodal Chat Timeline & Dynamic Multi-Output Workbench node.

    Output slot contract:
      - Slot 0: primary `prompt` (STRING, dynamic output #0)
      - Slot 1: fixed `session_id` (STRING, empty in `final_only` mode)
      - Slot 2: fixed `seed` (INT)
      - Slot 3+: additional dynamic outputs (STRING / IMAGE, corresponding to outputs[1..N-1])
    """

    CATEGORY = "XCN/Prompt"
    FIXED_META_SLOT_COUNT = 2
    RETURN_TYPES = FlexibleOutputTuple(("STRING", "STRING", "INT"))
    RETURN_NAMES = ("prompt", "session_id", "seed")
    FUNCTION = "execute"
    OUTPUT_NODE = False

    def __init__(self, pipeline: Optional[PromptPipeline] = None) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> PromptPipeline:
        return self._pipeline if self._pipeline is not None else get_pipeline()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                # multiline=False intentionally prevents ComfyUI 1.43 from spawning a second
                # invisible multiline DOM textarea overlay that blocks canvas dragging below the node!
                "prompt": ("STRING", {"default": "", "multiline": False}),
                "engine": (
                    "STRING",
                    {
                        "default": "direct",
                        "tooltip": "direct | fn:tag_cleanup | fn:extract_tags | tagger | llm:<profile> | random_library | random_wildcard | external",
                    },
                ),
                "llm_task": (
                    LLM_TASK_CHOICES,
                    {
                        "default": "auto",
                        "tooltip": "LLM/VLM 任务模式",
                    },
                ),
                "queue_mode": (
                    QUEUE_MODE_CHOICES,
                    {
                        "default": "frozen",
                        "tooltip": "兼容旧工作流模式：若会话存在未锁定气泡则优先按序重放；否则 frozen=0ms复用 | live=追加一轮",
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 0xFFFFFFFFFFFFFFFF,
                        "control_after_generate": True,
                    },
                ),
                "auto_archive": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "每次执行自动去重存档到 SQLite 历史记录",
                    },
                ),
                "composer_state": ("STRING", {"default": "{}", "multiline": False}),
            },
            "optional": {
                "image": (
                    "IMAGE",
                    {
                        "lazy": True,
                        "tooltip": "可选常驻连接 LoadImage；仅在存在需图的未锁定步骤、连线透传或 legacy live 时触发求值",
                    },
                ),
                "external_text": (
                    "STRING",
                    {
                        "forceInput": True,
                        "lazy": True,
                        "tooltip": "可选外部文本输入；仅在存在需外部文本的未锁定步骤、输出映射或 legacy live 时触发求值",
                    },
                ),
            },
            "hidden": {
                "_xcn_prompt_graph": "PROMPT",
                "_xcn_extra_pnginfo": "EXTRA_PNGINFO",
                "_xcn_unique_id": "UNIQUE_ID",
            },
        }

    def check_lazy_status(
        self,
        prompt: str = "",
        engine: str = "direct",
        llm_task: str = "auto",
        queue_mode: str = "frozen",
        seed: int = 0,
        auto_archive: bool = True,
        composer_state: str = "{}",
        image: Any = _UNWIRED,
        external_text: Any = _UNWIRED,
        _xcn_prompt_graph: Any = None,
        _xcn_extra_pnginfo: Any = None,
        _xcn_unique_id: Any = None,
        **_kwargs: Any,
    ) -> List[str]:
        """ComfyUI lazy evaluation hook per SPEC §4.2.5: skips upstream nodes whenever unused."""
        needed: List[str] = []
        eng = (engine or "direct").strip()
        state = parse_composer_state(composer_state)
        if (
            str(state.get("snapshot_mode") or "").strip().lower() == "final_only"
            and not str(state.get("session_id") or "").strip()
            and isinstance(state.get("final_snapshot"), dict)
        ):
            return needed
        is_live = (queue_mode or "frozen").strip().lower() == "live"
        sid = str(state.get("session_id") or "default").strip() or "default"

        if (state.get("project_id") or state.get("workflow_key")) and not self.pipeline.db.get_session(sid):
            return needed

        # Snapshot Fix mode: 0ms skip all upstream LLM/WD14/external_text evaluation unless a fixed image output is wired
        try:
            fixed_snap, _unlock_seed, _req_ref = self.pipeline.db.resolve_active_fixed_snapshot(sid, state)
            if fixed_snap is not None:
                fixed_outputs = fixed_snap.get("outputs") or []
                if image is None and any(
                    isinstance(o, dict) and o.get("kind") == "image" and o.get("source") == "wired"
                    for o in fixed_outputs
                ):
                    needed.append("image")
                return needed
        except Exception:
            pass

        outputs_list: List[dict] = []
        messages_list: List[dict] = []
        turns_list: List[dict] = []
        try:
            messages_list = self.pipeline.db.list_messages(sid)
            turns_list = self.pipeline.db.project_turns_from_messages(messages_list)
            outputs_list = self.pipeline.db.get_effective_outputs(sid, turns=turns_list, messages=messages_list)
        except Exception:
            outputs_list = []

        unlocked_replayable = [
            m
            for m in messages_list
            if not m.get("locked", True)
            and (m.get("meta") or {}).get("replayable", True) is not False
            and not (m.get("meta") or {}).get("edited")
            and not (
                (m.get("meta") or {}).get("status") == "error"
                and (m.get("meta") or {}).get("fanout_error")
            )
            and (m.get("actor") or {}).get("origin") not in ("mcp", "echo")
            and (m.get("actor") or {}).get("protocol") not in ("MCP", "ECHO")
        ]
        has_unlocked = len(unlocked_replayable) > 0
        msgs_by_id = {int(m["id"]): m for m in messages_list}
        use_wired = state.get("use_wired_image", True)

        # (a) Unlocked replayable steps needing external_text / image
        needs_ext_from_unlocked = False
        needs_img_from_unlocked = False
        for m in unlocked_replayable:
            ib = m.get("input_binding") or {}
            tf = ib.get("text_from")
            if isinstance(tf, dict) and tf.get("type") == "external":
                needs_ext_from_unlocked = True
            if m.get("kind") == "user" and template_uses_external(str(m.get("raw_text") or "")):
                needs_ext_from_unlocked = True
            imgs_from = ib.get("images_from") or []
            if any(isinstance(imf, dict) and imf.get("type") == "wired" for imf in imgs_from):
                needs_img_from_unlocked = True
            elif m.get("kind") == "agent" and not imgs_from and use_wired:
                parent = msgs_by_id.get(int(m["reply_to"])) if m.get("reply_to") is not None else None
                parent_has_atts = bool(parent and (parent.get("attachments") or []))
                if not parent_has_atts:
                    m_meta = m.get("meta") or {}
                    p_meta = (parent.get("meta") or {}) if parent else {}
                    m_eng = str(m_meta.get("engine") or (m.get("actor") or {}).get("id") or "")
                    wants_describe = (
                        m_meta.get("task") == "describe_image"
                        or p_meta.get("task") == "describe_image"
                        or template_uses_skill(str(m.get("raw_text") or ""), "describe_image")
                        or (parent is not None and template_uses_skill(str(parent.get("raw_text") or ""), "describe_image"))
                    )
                    try:
                        proc = resolve_processor(
                            m_eng or "llm:default",
                            self.pipeline.config_manager,
                            wd14=self.pipeline.wd14,
                            llm=self.pipeline.llm,
                            db=self.pipeline.db,
                        )
                        if proc.spec.image_input == "required" or (
                            proc.spec.image_input == "optional"
                            and (wants_describe or "toriigate" in proc.spec.id.lower())
                        ):
                            needs_img_from_unlocked = True
                    except Exception:
                        if m_eng in ("tagger", "tagger_merge") or m_eng.startswith("tagger:"):
                            needs_img_from_unlocked = True

        # (b) Output mapping F explicitly passes through external / wired image, or empty-session draft uses {{ external }}
        if external_text is None:
            needs_ext = needs_ext_from_unlocked
            if not needs_ext:
                try:
                    all_str_items = [
                        it
                        for o in outputs_list
                        if o.get("kind") == "string"
                        for it in (o.get("items") or [])
                    ]
                    primary_str = next((o for o in outputs_list if o.get("kind") == "string"), None)
                    primary_has_content = any(
                        i.get("type") != "separator"
                        for i in ((primary_str or {}).get("items") or [])
                    )
                    if any(i.get("type") == "external" for i in all_str_items) or any(
                        i.get("type") == "text"
                        and i.get("source_turn_id") is None
                        and i.get("source_message_id") is None
                        and template_uses_external(str(i.get("content") or ""))
                        for i in all_str_items
                    ):
                        needs_ext = True
                    elif not is_live and not has_unlocked and not primary_has_content and template_uses_external(prompt):
                        if not any(str(t.get("response_text") or "").strip() for t in turns_list):
                            needs_ext = True
                except Exception:
                    pass
            # (c) Legacy queue_mode == "live" when no unlocked steps exist
            if not has_unlocked and is_live and (eng == "external" or template_uses_external(prompt)):
                needs_ext = True
            if needs_ext:
                needed.append("external_text")

        if image is None:
            needs_img = needs_img_from_unlocked or any(
                o.get("kind") == "image" and o.get("source") == "wired" for o in outputs_list
            )
            if not needs_img and not has_unlocked and is_live and use_wired:
                if eng in ("tagger", "tagger_merge") or eng.startswith("tagger:"):
                    needs_img = True
                elif (eng == "llm" or eng.startswith("llm:")) and (
                    state.get("llm_use_wired_image", False)
                    or llm_task == "describe_image"
                    or template_uses_skill(prompt, "describe_image")
                ):
                    needs_img = True
            if needs_img:
                needed.append("image")

        return needed

    @staticmethod
    def _collect_connected_output_slots(prompt_graph: Any, unique_id: Any) -> Optional[set]:
        uid_key = str(unique_id) if unique_id is not None else ""
        if not isinstance(prompt_graph, dict) or not uid_key:
            return None
        connected: set = set()
        for node_spec in prompt_graph.values():
            if not isinstance(node_spec, dict):
                continue
            node_inputs = node_spec.get("inputs")
            if not isinstance(node_inputs, dict):
                continue
            for val in node_inputs.values():
                if isinstance(val, list) and len(val) == 2 and str(val[0]) == uid_key:
                    try:
                        connected.add(int(val[1]))
                    except (TypeError, ValueError):
                        pass
        return connected

    @staticmethod
    def _wired_image_signature(image: Any) -> str:
        if image is None:
            return "none"
        try:
            if hasattr(image, "shape"):
                shape_txt = str(tuple(int(x) for x in image.shape))
                if hasattr(image, "detach"):
                    arr = image.detach().cpu().numpy()
                else:
                    arr = image
                sample = arr.tobytes()[:4096]
                return f"tensor:{shape_txt}:{hashlib.sha256(sample).hexdigest()[:12]}"
            if hasattr(image, "size"):
                return f"pil:{image.size}:{hashlib.sha256(image.tobytes()[:4096]).hexdigest()[:12]}"
        except Exception:
            pass
        return f"obj:{id(image)}"

    @staticmethod
    def _build_assembled_from_fixed_snapshot(fixed_snap: Dict[str, Any]) -> Dict[str, Any]:
        """Build an `assembled`-shaped payload directly from a frozen run/preview snapshot without re-running steps."""
        raw_outputs = [dict(o) for o in (fixed_snap.get("outputs") or []) if isinstance(o, dict)]
        first_prompt = ""
        first_raw = ""
        neg_prompt = ""
        found_first_str = False
        for o in raw_outputs:
            kind = str(o.get("kind") or "string").lower()
            if kind != "string":
                continue
            val = str(o.get("value") or "")
            rval = str(o.get("raw_value") if o.get("raw_value") is not None else val)
            if not found_first_str:
                first_prompt = val
                first_raw = rval
                found_first_str = True
            elif not neg_prompt and str(o.get("name") or "").strip().lower() in ("negative", "neg", "negative_prompt"):
                neg_prompt = val
        return {
            "prompt": first_prompt,
            "negative": neg_prompt,
            "raw_prompt": first_raw,
            "outputs": raw_outputs,
        }

    @classmethod
    def IS_CHANGED(
        cls,
        prompt: str = "",
        engine: str = "direct",
        llm_task: str = "auto",
        queue_mode: str = "frozen",
        seed: int = 0,
        auto_archive: bool = True,
        composer_state: str = "{}",
        image: Any = None,
        external_text: Optional[str] = None,
        _xcn_prompt_graph: Any = None,
        _xcn_extra_pnginfo: Any = None,
        _xcn_unique_id: Any = None,
        **_kwargs: Any,
    ) -> str:
        """Invalidate ComfyUI cache whenever session messages, locks, bindings, outputs, or upstream inputs change."""
        state = parse_composer_state(composer_state)
        is_final_only_mode = str(state.get("snapshot_mode") or "").strip().lower() == "final_only"
        has_sid = bool(str(state.get("session_id") or "").strip())
        is_pure_final = (
            is_final_only_mode
            and not has_sid
            and isinstance(state.get("final_snapshot"), dict)
        )
        if is_final_only_mode and has_sid:
            return f"final_only_scrub:{time.time_ns()}"
        sid = str(state.get("session_id") or "default").strip() or "default"
        sess_sig = "final_snapshot" if is_pure_final else ""
        has_unlocked_replayable = False
        uses_wired_image = False

        if not is_pure_final:
            try:
                db = get_database()
                fixed_snap, unlock_seed, req_ref = db.resolve_active_fixed_snapshot(sid, state)
                if fixed_snap is not None:
                    fixed_outputs = fixed_snap.get("outputs") or []
                    fixed_uses_wired = any(
                        isinstance(o, dict) and o.get("kind") == "image" and o.get("source") == "wired"
                        for o in fixed_outputs
                    )
                    effective_seed = int(seed) if unlock_seed else int(fixed_snap.get("seed", 0))
                    connected_slots = cls._collect_connected_output_slots(_xcn_prompt_graph, _xcn_unique_id)
                    connected_sig = (
                        ",".join(str(i) for i in sorted(connected_slots))
                        if connected_slots is not None
                        else ""
                    )
                    wired_img_sig = (
                        cls._wired_image_signature(image)
                        if (image is not None and fixed_uses_wired)
                        else ""
                    )
                    fh = hashlib.sha256()
                    for part in (
                        "snapshot_fix",
                        sid,
                        str(req_ref),
                        str(fixed_snap.get("created_at") or ""),
                        json.dumps(fixed_outputs, ensure_ascii=False, sort_keys=True),
                        "1" if unlock_seed else "0",
                        str(effective_seed),
                        connected_sig,
                        wired_img_sig,
                    ):
                        fh.update(str(part).encode("utf-8", errors="ignore"))
                        fh.update(b"\x00")
                    return fh.hexdigest()

                # Cache probing must not recreate a deleted project session.
                sess = db.get_session(sid) or {}
                messages = db.list_messages(sid)
                outputs = sess.get("outputs") or []
                att_store = get_pipeline().attachments
                img_sig_parts: List[str] = []
                for o in outputs:
                    if isinstance(o, dict) and o.get("kind") == "image":
                        if o.get("source") == "attachment":
                            fn = str(o.get("filename") or "")
                            p = att_store.resolve_safe(fn) if fn else None
                            mtime = p.stat().st_mtime_ns if (p and p.is_file()) else 0
                            img_sig_parts.append(f"{fn}:{mtime}")
                        elif o.get("source") == "wired":
                            uses_wired_image = True

                msg_sig_parts: List[str] = []
                for m in messages:
                    mmeta = m.get("meta") or {}
                    actor = m.get("actor") or {}
                    if is_echo_actor(actor):
                        continue
                    is_rep = mmeta.get("replayable", True) is not False and (
                        actor.get("origin") not in ("mcp", "echo")
                        and actor.get("protocol") not in ("MCP", "ECHO")
                    )
                    if not m.get("locked", True) and is_rep and not mmeta.get("edited"):
                        has_unlocked_replayable = True
                    if any(
                        isinstance(imf, dict) and imf.get("type") == "wired"
                        for imf in ((m.get("input_binding") or {}).get("images_from") or [])
                    ):
                        uses_wired_image = True
                    msg_sig_parts.append(
                        json.dumps(
                            {
                                "id": m["id"],
                                "seq": m["seq"],
                                "locked": m["locked"],
                                "muted": m["muted_from_ctx"],
                                "pin": m["pinned_order"],
                                "upd": m["updated_at"],
                                "ib": m.get("input_binding"),
                                "fp": mmeta.get("fallback_policy"),
                                "mr": mmeta.get("max_retries"),
                                "st": mmeta.get("status"),
                                "ed": mmeta.get("edited"),
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    )

                outputs_sig = json.dumps(outputs, ensure_ascii=False, sort_keys=True)
                rcfg_sig = json.dumps(sess.get("replay_config") or {}, ensure_ascii=False, sort_keys=True)
                trial_sig = ""
                try:
                    rev = db.compute_session_revision(sid)
                    trial_hit = db.get_session_trial(
                        sid,
                        seed=seed,
                        revision=rev,
                        external_text=external_text or "",
                        rules_enabled=bool(state.get("rules_enabled", True)),
                    )
                    if trial_hit is not None:
                        trial_sig = f"trial:{trial_hit.get('seed')}:{trial_hit.get('created_at')}"
                except Exception:
                    trial_sig = ""
                sess_sig = (
                    f"{sess.get('alias', '')}:{rcfg_sig}:{trial_sig}:"
                    f"{sess['join_mode']}:{sess['append_latest']}:{len(outputs)}:{outputs_sig}:"
                    f"{','.join(img_sig_parts)}:{len(msg_sig_parts)}:{'|'.join(msg_sig_parts)}"
                )
            except Exception:
                pass

        cfg_mtime = 0
        try:
            cfg_mgr = get_config_manager()
            if cfg_mgr.config_path.is_file():
                cfg_mtime = cfg_mgr.config_path.stat().st_mtime_ns
        except OSError:
            pass

        connected_slots = cls._collect_connected_output_slots(_xcn_prompt_graph, _xcn_unique_id)
        connected_sig = ",".join(str(i) for i in sorted(connected_slots)) if connected_slots is not None else ""
        wired_img_sig = (
            cls._wired_image_signature(image)
            if (image is not None and (has_unlocked_replayable or uses_wired_image or (queue_mode or "").strip().lower() == "live"))
            else ""
        )

        h = hashlib.sha256()
        for part in (
            prompt,
            engine,
            llm_task,
            queue_mode,
            str(seed),
            str(auto_archive),
            composer_state,
            sess_sig,
            connected_sig,
            str(external_text or ""),
            wired_img_sig,
            str(cfg_mtime),
        ):
            h.update(str(part).encode("utf-8", errors="ignore"))
            h.update(b"\x00")
        return h.hexdigest()

    def execute(
        self,
        prompt: str,
        engine: str,
        llm_task: str,
        queue_mode: str,
        seed: int,
        auto_archive: bool,
        composer_state: str,
        image: Any = None,
        external_text: Optional[str] = None,
        _xcn_prompt_graph: Any = None,
        _xcn_extra_pnginfo: Any = None,
        _xcn_unique_id: Any = None,
    ) -> dict:
        state = parse_composer_state(composer_state)
        sid = str(state.get("session_id") or "default").strip() or "default"
        snapshot_mode_early = str(state.get("snapshot_mode") or "session").strip().lower()
        has_sid_early = bool(str(state.get("session_id") or "").strip())
        is_pure_final_early = (
            snapshot_mode_early == "final_only"
            and not has_sid_early
            and isinstance(state.get("final_snapshot"), dict)
        )

        lifecycle = get_run_lifecycle_manager()
        run_id = lifecycle.get_active_prompt_id(_xcn_prompt_graph, sid)
        if not is_pure_final_early and (
            (not has_sid_early and (state.get("project_id") or state.get("workflow_key")))
            or not lifecycle.binding_matches(self.pipeline.db, sid, state)
            or not lifecycle.accepts_session(run_id, sid)
        ):
            raise ValueError("当前节点的会话与工作流归属不一致，请重新打开对应工作流并选择会话。")

        fixed_snap: Optional[Dict[str, Any]] = None
        unlock_seed = False
        requested_snap_ref: Any = None
        if not is_pure_final_early and snapshot_mode_early != "final_only":
            fixed_snap, unlock_seed, requested_snap_ref = self.pipeline.db.resolve_active_fixed_snapshot(sid, state)
            if requested_snap_ref is not None and fixed_snap is None:
                raise ValueError(
                    f"选中的复现快照「#{requested_snap_ref}」不存在或已失效，请在工作台或节点顶部切回「实时会话」。"
                )

        if fixed_snap is not None:
            assembled = self._build_assembled_from_fixed_snapshot(fixed_snap)
            result = {
                "prompt": assembled["prompt"],
                "negative": assembled["negative"],
                "raw_prompt": assembled["raw_prompt"],
                "assembled": assembled,
                "replayed_seqs": list(fixed_snap.get("replayed_seqs") or []),
                "replayed_messages": list(fixed_snap.get("replayed_messages") or []),
            }
            eff_out_seed = int(seed) if unlock_seed else int(fixed_snap.get("seed", 0))
            eff_trigger_source = "snapshot_fix"
        else:
            try:
                result = self.pipeline.run_node_queue(
                    prompt=prompt,
                    engine=engine,
                    llm_task=llm_task,
                    queue_mode=queue_mode,
                    seed=seed,
                    auto_archive=auto_archive,
                    composer_state=composer_state,
                    wired_image=image,
                    external_text=external_text,
                    commit_to_session=False,
                )
            except ReplayContractError as err:
                self.pipeline.set_last_diagnostic(sid, err.diagnostic)
                raise
            finally:
                try:
                    vram_cfg = self.pipeline.config_manager.get().get("vram", {})
                    if bool(vram_cfg.get("unload_before_comfy_queue", True)):
                        pipe_lc = getattr(getattr(self.pipeline, "llm", None), "lifecycle", None)
                        if pipe_lc is not None and hasattr(pipe_lc, "evict_vram_for_comfy"):
                            pipe_lc.evict_vram_for_comfy()
                        global_lc = get_lifecycle_manager()
                        if global_lc is not pipe_lc:
                            global_lc.evict_vram_for_comfy()
                except Exception:
                    pass
            eff_out_seed = int(seed)
            eff_trigger_source = "comfy_queue"
        final_prompt = result["prompt"]
        negative_prompt = result["negative"]
        raw_prompt = result["raw_prompt"]
        assembled = result.get("assembled") or {}

        uid_key = str(_xcn_unique_id) if _xcn_unique_id is not None else ""
        connected_slots = self._collect_connected_output_slots(_xcn_prompt_graph, _xcn_unique_id)

        dynamic_connected: Optional[set] = None
        if connected_slots is not None:
            dynamic_connected = set()
            for slot_idx in connected_slots:
                if slot_idx == 0:
                    dynamic_connected.add(0)
                elif slot_idx >= 1 + self.FIXED_META_SLOT_COUNT:
                    dynamic_connected.add(slot_idx - self.FIXED_META_SLOT_COUNT)

        dyn_values = self.pipeline.resolve_output_values(
            assembled,
            wired_image=image,
            connected_slots=dynamic_connected,
        )

        if dynamic_connected:
            oob_dyn = sorted(d for d in dynamic_connected if d >= len(dyn_values))
            if oob_dyn:
                first_canvas_slot = oob_dyn[0] + self.FIXED_META_SLOT_COUNT
                raise ValueError(
                    f"画布输出端口 #{first_canvas_slot + 1} 已连线，但当前会话未配置该输出槽位（待绑定）。请先在节点顶部点击「待绑定」认领或断开该连线。"
                )

        state = parse_composer_state(composer_state)
        snapshot_mode = str(state.get("snapshot_mode") or "session").strip().lower()
        has_sid = bool(str(state.get("session_id") or "").strip())
        is_pure_final = snapshot_mode == "final_only" and not has_sid and isinstance(state.get("final_snapshot"), dict)

        first_prompt = dyn_values[0] if dyn_values else final_prompt
        extra_dyn = dyn_values[1:] if len(dyn_values) > 1 else ()
        out_session_id = "" if snapshot_mode == "final_only" else sid
        out_seed = eff_out_seed
        output_tuple = (first_prompt, out_session_id, out_seed, *extra_dyn)

        recorded_snapshot: Optional[Dict[str, Any]] = None
        if not is_pure_final and snapshot_mode != "final_only":
            snap_obj = None
            try:
                if fixed_snap is not None:
                    snap_obj = dict(fixed_snap.get("snapshot") or {})
                    snap_obj["fix_meta"] = {
                        "source_snapshot_id": requested_snap_ref,
                        "seed_unlocked": bool(unlock_seed),
                    }
                else:
                    snap_obj = build_session_snapshot(
                        self.pipeline,
                        sid,
                        composer_state=state,
                        draft_prompt=prompt,
                        seed=out_seed,
                        external_text=external_text or "",
                    )
                sess_obj = self.pipeline.db.get_session(sid)
                eff_project_id = str((sess_obj or {}).get("project_id") or state.get("project_id") or "").strip()
                recorded_snapshot = lifecycle.on_xcn_node_executed(
                    prompt_id=run_id,
                    session_id=sid,
                    project_id=eff_project_id,
                    seed=out_seed,
                    trigger_source=eff_trigger_source,
                    replayed_seqs=result.get("replayed_seqs") or [],
                    replayed_messages=result.get("replayed_messages") or [],
                    outputs=assembled.get("outputs") or [],
                    snapshot=snap_obj,
                    prompt_graph=_xcn_prompt_graph if isinstance(_xcn_prompt_graph, dict) else None,
                    composer_state=state,
                    pipeline=self.pipeline,
                )
            except Exception:
                pass

            # Refresh cached_output_snapshot & session_snapshot inside workflow composer_state after replay/queue
            fresh_outputs = []
            for idx, o in enumerate(assembled.get("outputs") or []):
                if not isinstance(o, dict):
                    continue
                if o.get("kind") == "image":
                    fresh_outputs.append({
                        "id": str(o.get("id") or f"out_img_{idx}"),
                        "name": str(o.get("name") or f"image_{idx + 1}"),
                        "kind": "image",
                        "source": str(o.get("source") or "unbound"),
                        "filename": str(o.get("filename") or ""),
                    })
                else:
                    fresh_outputs.append({
                        "id": str(o.get("id") or f"out_{idx}"),
                        "name": str(o.get("name") or ("prompt" if idx == 0 else f"text_{idx + 1}")),
                        "kind": "string",
                        "value": str(o.get("value") or ""),
                    })
            updated_state = dict(state)
            # Submission-only flags must not pin an imported PNG to a stale run.
            if updated_state.pop("xcn_run_source", None):
                for key in ("active_snapshot_id", "active_snapshot_override", "snapshot_unlock_seed"):
                    updated_state.pop(key, None)
            updated_state["cached_output_snapshot"] = {
                "session_id": sid,
                "prompt": final_prompt,
                "negative": negative_prompt,
                "raw_prompt": raw_prompt,
                "outputs": fresh_outputs,
                "captured_at": time.time(),
            }
            if snap_obj is not None:
                updated_state["session_snapshot"] = snap_obj
            updated_state_json = json.dumps(updated_state, ensure_ascii=False)
            if isinstance(_xcn_prompt_graph, dict) and uid_key and isinstance(_xcn_prompt_graph.get(uid_key), dict):
                node_inputs = _xcn_prompt_graph[uid_key].get("inputs")
                if isinstance(node_inputs, dict):
                    node_inputs["composer_state"] = updated_state_json
            if isinstance(_xcn_extra_pnginfo, dict) and uid_key:
                wf = _xcn_extra_pnginfo.get("workflow")
                if isinstance(wf, dict) and isinstance(wf.get("nodes"), list):
                    for wf_node in wf["nodes"]:
                        if isinstance(wf_node, dict) and str(wf_node.get("id")) == uid_key:
                            wv = wf_node.get("widgets_values")
                            if isinstance(wv, list) and wv:
                                replaced = False
                                for idx in range(len(wv) - 1, -1, -1):
                                    if isinstance(wv[idx], str) and wv[idx].lstrip().startswith("{"):
                                        try:
                                            parsed_wv = json.loads(wv[idx])
                                            if isinstance(parsed_wv, dict):
                                                wv[idx] = updated_state_json
                                                replaced = True
                                                break
                                        except Exception:
                                            pass
                                if not replaced and len(wv) > 6 and isinstance(wv[6], str):
                                    wv[6] = updated_state_json
                            break

        # Zero-leakage scrub for PNG `prompt` (and live `workflow`) metadata when snapshot_mode == "final_only"
        if snapshot_mode == "final_only":
            pure_outputs: List[dict] = []
            for idx, o in enumerate(assembled.get("outputs") or []):
                if not isinstance(o, dict):
                    continue
                if o.get("kind") == "image":
                    pure_outputs.append({
                        "id": str(o.get("id") or f"out_img_{idx}"),
                        "name": str(o.get("name") or f"image_{idx + 1}"),
                        "kind": "image",
                        "unbound_final_only": True,
                    })
                else:
                    pure_outputs.append({
                        "id": str(o.get("id") or f"out_{idx}"),
                        "name": str(o.get("name") or ("prompt" if idx == 0 else f"text_{idx + 1}")),
                        "kind": "string",
                        "value": str(o.get("value") or ""),
                    })
            pure_state = {
                "snapshot_mode": "final_only",
                "final_snapshot": {
                    "prompt": final_prompt,
                    "negative": negative_prompt,
                    "raw_prompt": raw_prompt,
                    "outputs": pure_outputs,
                    "captured_at": time.time(),
                },
            }
            pure_state_json = json.dumps(pure_state, ensure_ascii=False)
            if isinstance(_xcn_prompt_graph, dict) and uid_key and isinstance(_xcn_prompt_graph.get(uid_key), dict):
                node_inputs = _xcn_prompt_graph[uid_key].get("inputs")
                if isinstance(node_inputs, dict):
                    node_inputs["prompt"] = ""
                    node_inputs["composer_state"] = pure_state_json
            if isinstance(_xcn_extra_pnginfo, dict) and uid_key:
                wf = _xcn_extra_pnginfo.get("workflow")
                if isinstance(wf, dict) and isinstance(wf.get("nodes"), list):
                    for wf_node in wf["nodes"]:
                        if isinstance(wf_node, dict) and str(wf_node.get("id")) == uid_key:
                            wv = wf_node.get("widgets_values")
                            if isinstance(wv, list) and wv:
                                wv[0] = ""
                                for idx in range(len(wv) - 1, -1, -1):
                                    if isinstance(wv[idx], str) and '"snapshot_mode"' in wv[idx]:
                                        wv[idx] = pure_state_json
                                        break
                            break

        ui_payload: Dict[str, Any] = {
            "preview_prompt": [final_prompt],
            "engine_used": [result.get("engine_used", engine)],
            "model_used": [result.get("model_used", "")],
            "assembled": [assembled],
            "replayed_seqs": [result.get("replayed_seqs") or []],
            "fallback_seqs": [result.get("fallback_seqs") or []],
        }
        if out_session_id:
            ui_payload["xcn_session_id"] = [out_session_id]
        if recorded_snapshot is not None:
            ui_payload["snapshot_id"] = [recorded_snapshot["id"]]
            ui_payload["snapshot_status"] = [recorded_snapshot.get("status") or "running"]
        if result.get("turn"):
            ui_payload["turn_added"] = [result["turn"]]
        return {
            "ui": ui_payload,
            "result": output_tuple,
        }


class _AnyType(str):
    """Wildcard ComfyUI slot type accepting VIDEO, VHS_FILENAMES, STRING paths, etc."""

    def __ne__(self, _other: object) -> bool:
        return False


_ANY_TYPE = _AnyType("*")


class XCN_Echo:
    """Workflow output echo node: feeds generated images/videos back into a chat session as an ECHO Role."""

    CATEGORY = "XCN/Prompt"
    RETURN_TYPES = ()
    RETURN_NAMES = ()
    FUNCTION = "execute"
    OUTPUT_NODE = True

    def __init__(self, pipeline: Optional[PromptPipeline] = None) -> None:
        self._pipeline = pipeline

    @property
    def pipeline(self) -> PromptPipeline:
        return self._pipeline if self._pipeline is not None else get_pipeline()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "role_name": (
                    "STRING",
                    {
                        "default": "工作流回流",
                        "multiline": False,
                        "tooltip": "产物回流到会话中时显示的角色名称（例如：出图 / 高清放大 / 视频生成）",
                    },
                ),
                "save_to_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "同时保存一份到 ComfyUI output 目录，便于原生历史与预览查看",
                    },
                ),
                "save_metadata_to_output": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "保存到 output 目录的 PNG 是否写入完整 ComfyUI 工作流/提示词元数据（关闭则仅写入轻量 XCN_Every_Prompt 插件信息）",
                    },
                ),
                "path": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "ComfyUI output 下的相对嵌套目录（例如 2026/characters）；留空保存在 output 根目录，支持 %date:yyyy-MM-dd% 占位符",
                    },
                ),
                "filename": (
                    "STRING",
                    {
                        "default": "XCN_Echo",
                        "multiline": False,
                        "tooltip": "输出文件名前缀（自动附加 5 位递增编号防覆盖，支持 %date:yyyy-MM-dd% / %time:HH-mm-ss% 占位符）",
                    },
                ),
            },
            "optional": {
                "images": (
                    "IMAGE",
                    {
                        "tooltip": "可选：回流生成的图片张量（单张或批次）",
                    },
                ),
                "video": (
                    _ANY_TYPE,
                    {
                        "tooltip": "可选：回流视频（支持原生 VIDEO / VHS_FILENAMES / 视频文件路径）",
                    },
                ),
                "session_id": (
                    "STRING",
                    {
                        "default": "",
                        "forceInput": True,
                        "tooltip": "可选：接入 XCN Every Prompt 的 session_id 输出槽；留空/不连线时自动匹配同工作流内的会话",
                    },
                ),
                "caption": (
                    "STRING",
                    {
                        "default": "",
                        "multiline": False,
                        "tooltip": "可选附言；留空则仅以媒体卡片呈现，且不会覆盖主提示词自动输出",
                    },
                ),
            },
            "hidden": {
                "_xcn_prompt_graph": "PROMPT",
                "_xcn_extra_pnginfo": "EXTRA_PNGINFO",
                "_xcn_unique_id": "UNIQUE_ID",
            },
        }

    def execute(
        self,
        role_name: str = "工作流回流",
        save_to_output: bool = True,
        save_metadata_to_output: bool = True,
        path: str = "",
        filename: str = "XCN_Echo",
        images: Any = None,
        video: Any = None,
        session_id: Optional[str] = "",
        caption: str = "",
        _xcn_prompt_graph: Any = None,
        _xcn_extra_pnginfo: Any = None,
        _xcn_unique_id: Any = None,
        **kwargs: Any,
    ) -> dict:
        legacy_prefix = kwargs.get("filename_prefix")
        eff_filename = filename
        if legacy_prefix and (not filename or filename == "XCN_Echo"):
            eff_filename = str(legacy_prefix)
        target_sid = resolve_echo_session_id(
            session_id or "",
            prompt_graph=_xcn_prompt_graph,
            extra_pnginfo=_xcn_extra_pnginfo,
            db=self.pipeline.db,
        )
        lifecycle = get_run_lifecycle_manager()
        run_id = lifecycle.get_active_prompt_id(_xcn_prompt_graph, target_sid)
        if not lifecycle.accepts_session(run_id, target_sid):
            raise ValueError("回流会话不属于本次运行，请检查 XCN Echo 的 session_id 连接。")
        res = record_echo_message(
            prompt_id=run_id,
            session_id=target_sid,
            role_name=role_name,
            images=images,
            video=video,
            caption=caption,
            output_path=path,
            filename=eff_filename,
            save_to_output=bool(save_to_output),
            save_metadata_to_output=bool(save_metadata_to_output),
            prompt_graph=_xcn_prompt_graph,
            extra_pnginfo=_xcn_extra_pnginfo,
            node_id=str(_xcn_unique_id or ""),
            target_mode="snapshot",
            pipeline=self.pipeline,
            emit_event=True,
        )
        ui_payload: Dict[str, Any] = {
            "xcn_echo": [
                {
                    "session_id": res["session_id"],
                    "snapshot_id": res["snapshot"]["id"] if res.get("snapshot") else None,
                    "message_id": res["message"]["id"] if res.get("message") else None,
                    "actor": res["actor"],
                    "count": len(res["attachments"]),
                }
            ]
        }
        if res["ui_images"]:
            ui_payload["images"] = res["ui_images"]
        if res["ui_videos"]:
            ui_payload["videos"] = res["ui_videos"]
        return {"ui": ui_payload, "result": ()}


NODE_CLASS_MAPPINGS = {
    "XCN_EveryPrompt": XCN_EveryPrompt,
    "XCN_Echo": XCN_Echo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "XCN_EveryPrompt": "XCN Every Prompt (All-in-One)",
    "XCN_Echo": "XCN Echo (回流到会话)",
}
