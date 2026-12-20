"""ComfyUI Full-Run Snapshot Lifecycle Manager.

Binds Snapshot lifecycle strictly to a complete ComfyUI execution (`prompt_id`):
  1. ComfyUI execution_start(prompt_id) -> open 'running' snapshot(s) for each XCN session in the graph
  2. XCN_EveryPrompt.execute()          -> read-only replay of static session into the active snapshot
  3. ComfyUI downstream & XCN_Echo      -> attach echoed media to the same `(prompt_id, session_id)` snapshot
  4. execution_success / error / interrupted -> freeze snapshot(s) as immutable terminal state
  5. Snapshot lifecycle ends            -> enforce Option A bounded retention (keep newest N unpinned + all pinned)
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from .database import (
    DEFAULT_SNAPSHOT_RETENTION_LIMIT,
    is_temp_session_id,
    sanitize_api_prompt_graph,
)
from .workflows_fs import normalize_workflow_key

logger = logging.getLogger("xcn_every_prompt.run_lifecycle")


def _parse_state_dict(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return {}


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def extract_xcn_targets_from_prompt_graph(
    prompt_graph: Any,
) -> List[Dict[str, Any]]:
    """Inspect a ComfyUI API prompt graph and extract all XCN_EveryPrompt session bindings."""
    if not isinstance(prompt_graph, dict):
        return []
    targets: List[Dict[str, Any]] = []

    for node_id, spec in prompt_graph.items():
        if not isinstance(spec, dict):
            continue
        if str(spec.get("class_type") or "") != "XCN_EveryPrompt":
            continue
        inputs = spec.get("inputs") if isinstance(spec.get("inputs"), dict) else {}
        cstate = _parse_state_dict(inputs.get("composer_state"))
        snapshot_mode = str(cstate.get("snapshot_mode") or "session").strip().lower()
        sid = str(cstate.get("session_id") or "").strip()
        if snapshot_mode == "final_only":
            continue
        # Keep duplicates through ownership validation. A later node may
        # contradict the first even though both point at the same session.
        if not sid and (cstate.get("project_id") or cstate.get("workflow_key")):
            continue
        sid = sid or "default"
        targets.append(
            {
                "node_id": str(node_id),
                "session_id": sid,
                "project_id": str(cstate.get("project_id") or "").strip(),
                "seed": _safe_int(inputs.get("seed"), 0),
                "snapshot_mode": snapshot_mode,
                "composer_state": cstate,
            }
        )
    return targets


class ComfyRunLifecycleManager:
    """Tracks ComfyUI execution lifecycle events and drives `(prompt_id, session_id)` snapshots."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._installed_servers: set = set()
        self._prompt_graphs: Dict[str, Dict[str, Any]] = {}
        self._cached_graphs: Dict[str, Dict[str, Any]] = {}
        self._active_prompt_sessions: Dict[str, List[str]] = {}

    def get_active_prompt_id(self, prompt_graph=None, session_id: str = "") -> str:
        """Prefer the current Comfy execution context. last_prompt_id survives completion."""
        try:
            from comfy_execution.utils import get_executing_context

            ctx = get_executing_context()
            if ctx and ctx.prompt_id:
                return str(ctx.prompt_id)
        except (ImportError, AttributeError):
            pass
        with self._lock:
            if prompt_graph is not None:
                matches = [pid for pid, graph in self._prompt_graphs.items() if graph is prompt_graph]
                if len(matches) == 1:
                    return matches[0]
            matches = [pid for pid, sids in self._active_prompt_sessions.items()
                       if not session_id or session_id in sids]
            if len(matches) > 1:
                raise ValueError("无法唯一确定当前运行的 prompt_id，已阻止跨运行写入。")
            return matches[0] if matches else ""

    def accepts_session(self, prompt_id: str, session_id: str) -> bool:
        with self._lock:
            return prompt_id not in self._active_prompt_sessions or session_id in self._active_prompt_sessions[prompt_id]

    def _lookup_prompt_graph_from_server(self, prompt_id: str) -> Optional[Dict[str, Any]]:
        if not prompt_id:
            return None
        try:
            from server import PromptServer  # type: ignore

            srv = getattr(PromptServer, "instance", None)
            pq = getattr(srv, "prompt_queue", None) if srv is not None else None
            if pq is not None:
                cur_running = getattr(pq, "currently_running", None)
                if isinstance(cur_running, dict):
                    for item in cur_running.values():
                        if isinstance(item, (list, tuple)) and len(item) >= 3 and str(item[1]) == prompt_id:
                            if isinstance(item[2], dict):
                                return item[2]
                get_q = getattr(pq, "get_current_queue_volatile", None) or getattr(pq, "get_current_queue", None)
                if callable(get_q):
                    q_run, q_pend = get_q()
                    for row in list(q_run or []) + list(q_pend or []):
                        if isinstance(row, (list, tuple)) and len(row) >= 3 and str(row[1]) == prompt_id:
                            if isinstance(row[2], dict):
                                return row[2]
        except Exception:
            pass
        return None

    @staticmethod
    def binding_matches(db, sid: str, state: Optional[Dict[str, Any]], project_id: str = "") -> bool:
        state = state or {}
        session = db.get_session(sid)
        owner = str((session or {}).get("project_id") or "")
        pid = str(state.get("project_id") or "").strip()
        key = str(state.get("workflow_key") or "").strip()
        if state.get("session_id") and str(state["session_id"]).strip() != sid:
            return False
        if owner and state and not (key or pid or project_id):
            return False
        if (project_id and project_id != owner) or (pid and pid != owner):
            return False
        if key:
            project = db.get_project(owner) if owner else None
            expected = str((project or {}).get("workflow_key") or "")
            if not expected or normalize_workflow_key(key).casefold() != expected.casefold():
                return False
        return bool(session) or (not pid and not key and not is_temp_session_id(sid))

    @staticmethod
    def _get_retention_limit(pipeline: Any) -> int:
        try:
            cfg = pipeline.config_manager.get()
            replay_cfg = cfg.get("replay") if isinstance(cfg, dict) else {}
            val = int((replay_cfg or {}).get("snapshot_retention_limit", DEFAULT_SNAPSHOT_RETENTION_LIMIT))
            return max(1, min(val, 500))
        except Exception:
            return DEFAULT_SNAPSHOT_RETENTION_LIMIT

    @staticmethod
    def _emit_snapshot_event(
        *,
        session_id: str,
        project_id: str = "",
        prompt_id: str = "",
        snapshot_id: Optional[int] = None,
        status: str = "",
        reason: str = "",
    ) -> None:
        try:
            from .routes import emit_realtime_event

            payload: Dict[str, Any] = {
                "session_id": session_id,
                "project_id": project_id,
                "prompt_id": prompt_id,
                "status": status,
                "reason": reason,
            }
            if snapshot_id is not None:
                payload["snapshot_id"] = int(snapshot_id)
            emit_realtime_event("xcn.snapshot_updated", payload)
            # Also notify session watchers when Echo media or run completion arrives
            if reason in ("echo", "run_end"):
                emit_realtime_event(
                    "xcn.session_updated",
                    {
                        "session_id": session_id,
                        "project_id": project_id,
                        "prompt_id": prompt_id,
                        "snapshot_id": snapshot_id,
                        "status": status,
                        "reason": f"snapshot_{reason}",
                    },
                )
        except Exception as exc:
            logger.debug("emit_snapshot_event skipped: %s", exc)

    def on_execution_start(
        self,
        prompt_id: str,
        *,
        prompt_graph: Optional[Dict[str, Any]] = None,
        pipeline: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Step 1: ComfyUI execution started -> open 'running' snapshots for every XCN session in the graph."""
        pid_run = str(prompt_id or "").strip()
        if not pid_run:
            return []

        graph = prompt_graph if isinstance(prompt_graph, dict) else self._lookup_prompt_graph_from_server(pid_run)
        if not isinstance(graph, dict):
            return []

        targets = extract_xcn_targets_from_prompt_graph(graph)
        if not targets:
            return []

        if pipeline is None:
            from .pipeline import get_pipeline

            pipeline = get_pipeline()

        from .handoff import build_session_snapshot

        # Reject a mixed graph as a whole before opening any snapshots.
        valid = all(self.binding_matches(pipeline.db, t["session_id"], t["composer_state"]) for t in targets)
        owners = {str((pipeline.db.get_session(t["session_id"]) or {}).get("project_id") or "") for t in targets}
        with self._lock:
            self._prompt_graphs[pid_run] = graph
            if not valid or len(owners) != 1:
                self._active_prompt_sessions[pid_run] = []
                logger.warning("Ignoring conflicting XCN bindings for prompt %s", pid_run)
                return []
            self._active_prompt_sessions[pid_run] = list(dict.fromkeys(t["session_id"] for t in targets))
            # Nodes mutate PROMPT in place to embed PNG snapshots, and ComfyUI attaches
            # runtime-only `is_changed` entries (often `[float("nan")]`) onto queued graphs.
            # Capture a sanitized deep copy now, and publish it only after a successful full run.
            if any(owners) and all(
                t["composer_state"].get("xcn_run_source", "canvas") == "canvas"
                and not t["composer_state"].get("active_snapshot_override")
                for t in targets
            ):
                self._cached_graphs[pid_run] = sanitize_api_prompt_graph(graph)

        opened: List[Dict[str, Any]] = []
        sids: List[str] = []
        for t in targets:
            sid = t["session_id"]
            if sid in sids:
                continue
            sess = pipeline.db.get_session(sid)
            if sess is None:
                if is_temp_session_id(sid):
                    continue
                sess = pipeline.db.ensure_session(sid, project_id=t.get("project_id") or "")
            eff_pid = str(sess.get("project_id") or t.get("project_id") or "").strip()

            # Pre-populate outputs from either active Fixed Snapshot or current static/assembled state
            # so ComfyUI Cache Hit still records accurate prompt/seed/lineage in the new run snapshot.
            prev_outputs: List[Dict[str, Any]] = []
            prev_replayed_seqs: List[int] = []
            prev_replayed_messages: List[Dict[str, Any]] = []
            prev_snap: Dict[str, Any] = {}
            eff_seed = t["seed"]
            eff_trigger_source = "comfy_queue"
            try:
                fixed_snap, unlock_seed, requested_ref = pipeline.db.resolve_active_fixed_snapshot(
                    sid,
                    t.get("composer_state"),
                )
                if fixed_snap is not None:
                    eff_seed = t["seed"] if unlock_seed else int(fixed_snap.get("seed", 0))
                    eff_trigger_source = "snapshot_fix"
                    prev_outputs = list(fixed_snap.get("outputs") or [])
                    prev_replayed_seqs = list(fixed_snap.get("replayed_seqs") or [])
                    prev_replayed_messages = list(fixed_snap.get("replayed_messages") or [])
                    prev_snap = dict(fixed_snap.get("snapshot") or {})
                    prev_snap["fix_meta"] = {
                        "source_snapshot_id": requested_ref,
                        "seed_unlocked": bool(unlock_seed),
                    }
                else:
                    assembled = pipeline.assemble_session_output(
                        sid,
                        composer_state=t.get("composer_state"),
                        seed=t["seed"],
                    )
                    prev_outputs = list(assembled.get("outputs") or [])
                    prev_snap = build_session_snapshot(
                        pipeline,
                        sid,
                        composer_state=t.get("composer_state"),
                        seed=t["seed"],
                    )
            except Exception as exc:
                logger.debug("Pre-populating snapshot outputs for %s failed: %s", sid, exc)

            snap = pipeline.db.begin_run_snapshot(
                prompt_id=pid_run,
                session_id=sid,
                project_id=eff_pid,
                seed=eff_seed,
                trigger_source=eff_trigger_source,
                cached_from_prev=True,
                replayed_seqs=prev_replayed_seqs,
                replayed_messages=prev_replayed_messages,
                outputs=prev_outputs,
                snapshot=prev_snap,
            )
            opened.append(snap)
            sids.append(sid)
            self._emit_snapshot_event(
                session_id=sid,
                project_id=eff_pid,
                prompt_id=pid_run,
                snapshot_id=snap["id"],
                status="running",
                reason="run_start",
            )

        return opened

    def on_xcn_node_executed(
        self,
        *,
        session_id: str,
        project_id: str = "",
        prompt_id: str = "",
        seed: int = 0,
        trigger_source: str = "comfy_queue",
        replayed_seqs: Optional[List[int]] = None,
        replayed_messages: Optional[List[Dict[str, Any]]] = None,
        outputs: Optional[List[Dict[str, Any]]] = None,
        snapshot: Optional[Dict[str, Any]] = None,
        prompt_graph: Optional[Dict[str, Any]] = None,
        composer_state: Optional[Dict[str, Any]] = None,
        pipeline: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Step 2: XCN_EveryPrompt executed -> update active run snapshot with replay outputs (without mutating static session)."""
        if pipeline is None:
            from .pipeline import get_pipeline

            pipeline = get_pipeline()

        pid_run = str(prompt_id or "").strip() or self.get_active_prompt_id(prompt_graph, session_id)
        if not self.accepts_session(pid_run, session_id) or not self.binding_matches(
            pipeline.db, session_id, composer_state, project_id
        ):
            return None
        finalize_now = not bool(pid_run)
        if not pid_run:
            import uuid

            pid_run = f"direct_{uuid.uuid4().hex[:12]}"

        retention = self._get_retention_limit(pipeline)
        snap = pipeline.db.update_run_snapshot_execution(
            prompt_id=pid_run,
            session_id=session_id,
            project_id=project_id,
            seed=seed,
            trigger_source=trigger_source or "comfy_queue",
            replayed_seqs=replayed_seqs or [],
            replayed_messages=replayed_messages or [],
            outputs=outputs or [],
            snapshot=snapshot or {},
            cached_from_prev=False,
            finalize_immediately=finalize_now,
            retention_limit=retention,
        )
        if snap["status"] != "running" and not finalize_now:
            return None
        self._emit_snapshot_event(
            session_id=session_id,
            project_id=str(snap.get("project_id") or project_id or ""),
            prompt_id=pid_run,
            snapshot_id=snap["id"],
            status=str(snap.get("status") or "running"),
            reason="node_executed",
        )
        return snap

    def on_echo_received(
        self,
        *,
        session_id: str,
        media_items: List[Dict[str, Any]],
        prompt_id: str = "",
        role_name: str = "工作流回流",
        caption: str = "",
        node_id: str = "",
        pipeline: Optional[Any] = None,
    ) -> Optional[Dict[str, Any]]:
        """Step 3: XCN_Echo produced outputs -> attach media onto active `(prompt_id, session_id)` snapshot."""
        if pipeline is None:
            from .pipeline import get_pipeline

            pipeline = get_pipeline()

        pid_run = str(prompt_id or "").strip() or self.get_active_prompt_id(session_id=session_id)
        if not self.accepts_session(pid_run, session_id):
            return None
        retention = self._get_retention_limit(pipeline)
        snap = pipeline.db.append_run_snapshot_echo(
            session_id=session_id,
            media_items=media_items,
            prompt_id=pid_run,
            role_name=role_name,
            caption=caption,
            node_id=node_id,
            retention_limit=retention,
        )
        if snap is not None:
            self._emit_snapshot_event(
                session_id=session_id,
                project_id=str(snap.get("project_id") or ""),
                prompt_id=str(snap.get("prompt_id") or pid_run),
                snapshot_id=snap["id"],
                status=str(snap.get("status") or "running"),
                reason="echo",
            )
        return snap

    def on_execution_end(
        self,
        prompt_id: str,
        *,
        status: str = "completed",
        error_node_id: str = "",
        error_message: str = "",
        pipeline: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Steps 4 & 5: ComfyUI execution finished -> freeze snapshots and enforce Option A retention."""
        pid_run = str(prompt_id or "").strip()
        if not pid_run:
            return []

        with self._lock:
            self._prompt_graphs.pop(pid_run, None)
            graph = self._cached_graphs.pop(pid_run, None)
            self._active_prompt_sessions.pop(pid_run, None)

        if pipeline is None:
            from .pipeline import get_pipeline

            pipeline = get_pipeline()

        retention = self._get_retention_limit(pipeline)
        finalized = pipeline.db.finalize_run_snapshots_for_prompt(
            pid_run,
            status=status,
            error_node_id=error_node_id,
            error_message=error_message,
            retention_limit=retention,
        )
        if graph and finalized and status == "completed" and all(
            snap["trigger_source"] != "snapshot_fix" for snap in finalized
        ):
            try:
                pipeline.db.update_project(finalized[0]["project_id"], {"cached_api_prompt": graph})
            except ValueError as exc:
                logger.warning("Skipping unverified workflow cache for %s: %s", pid_run, exc)
        for snap in finalized:
            self._emit_snapshot_event(
                session_id=snap["session_id"],
                project_id=str(snap.get("project_id") or ""),
                prompt_id=pid_run,
                snapshot_id=snap["id"],
                status=str(snap.get("status") or status),
                reason="run_end",
            )
        return finalized

    def _observe_clientless_queue(self, queue: Any) -> None:
        """Comfy omits non-broadcast execution events when client_id is absent."""
        get = getattr(queue, "get", None)
        done = getattr(queue, "task_done", None)
        if not callable(get) or not callable(done):
            return

        def get_item(*args, **kwargs):
            result = get(*args, **kwargs)
            try:
                if result:
                    item, _ = result
                    if item[3].get("client_id") is None:
                        self.on_execution_start(str(item[1]), prompt_graph=item[2])
            except Exception:
                logger.exception("Unable to observe clientless prompt start")
            return result

        def task_done(item_id, history_result, status=None, *args, **kwargs):
            item = getattr(queue, "currently_running", {}).get(item_id)
            result = done(item_id, history_result, status, *args, **kwargs)
            try:
                if item and item[3].get("client_id") is None:
                    pid = str(item[1])
                    completed = getattr(status, "completed", False)
                    self.on_execution_end(pid, status="completed" if completed else "error")
            except Exception:
                logger.exception("Unable to observe clientless prompt completion")
            return result

        queue.get = get_item
        queue.task_done = task_done

    def install_hooks(self, server_inst: Any) -> bool:
        """Safely hook ComfyUI PromptServer.send_sync to observe full-run lifecycle events."""
        if server_inst is None:
            return False
        srv_key = id(server_inst)
        with self._lock:
            if srv_key in self._installed_servers:
                return True
            orig_send_sync = getattr(server_inst, "send_sync", None)
            if not callable(orig_send_sync):
                return False

            manager = self

            def _wrapped_send_sync(event: Any, data: Any, sid: Any = None) -> Any:
                try:
                    ev = str(event or "")
                    if isinstance(data, dict):
                        pid = str(data.get("prompt_id") or "").strip()
                        if ev == "execution_start" and pid:
                            manager.on_execution_start(pid)
                        elif ev == "execution_success" and pid:
                            manager.on_execution_end(pid, status="completed")
                        elif ev == "execution_error" and pid:
                            manager.on_execution_end(
                                pid,
                                status="error",
                                error_node_id=str(data.get("node_id") or ""),
                                error_message=str(data.get("exception_message") or data.get("error") or ""),
                            )
                        elif ev == "execution_interrupted" and pid:
                            manager.on_execution_end(pid, status="interrupted")
                        elif ev == "executing" and data.get("node") is None and pid:
                            manager.on_execution_end(pid, status="completed")
                except Exception as exc:
                    logger.debug("ComfyRunLifecycleManager hook ignored error on %s: %s", event, exc)
                return orig_send_sync(event, data, sid)

            self._observe_clientless_queue(getattr(server_inst, "prompt_queue", None))
            setattr(server_inst, "send_sync", _wrapped_send_sync)
            self._installed_servers.add(srv_key)
            return True


_lifecycle_manager: Optional[ComfyRunLifecycleManager] = None
_lifecycle_lock = threading.Lock()


def get_run_lifecycle_manager() -> ComfyRunLifecycleManager:
    global _lifecycle_manager
    with _lifecycle_lock:
        if _lifecycle_manager is None:
            _lifecycle_manager = ComfyRunLifecycleManager()
        return _lifecycle_manager
