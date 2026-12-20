"""ComfyUI Frontend Dev HMR Server with live CSS HMR, Python auto-restart, and REAL node/model execution.

Defaults to REAL local/API execution (real XCN_EveryPrompt node execution, real local GGUF/Transformers/WD14
models, and auto-detected ComfyUI root). Pass `--mock` only if you want fast offline mock responses.

Usage:
    python dev/dev_server.py --port 8300
    python dev/dev_server.py --port 8300 --clean-data  # reset dev/.dev_data before starting
    python dev/dev_server.py --port 8300 --mock        # use fast mock LLM/WD14 instead of real models
    python dev/dev_server.py --port 8300 --no-watch    # run single process without py auto-restart
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import json
import logging
import os
import subprocess
import sys
import time
import types
import uuid
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
DEV_DIR = Path(__file__).resolve().parent
WEB_DIR = PLUGIN_ROOT / "web"
PY_PKG_DIR = PLUGIN_ROOT / "xcn_every_prompt"

if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))


# ---------------------------------------------------------------------------
# Supervisor Mode (auto-restarts worker in < 0.5s when Python files change)
# ---------------------------------------------------------------------------

def _snapshot_py_mtimes() -> Dict[str, int]:
    out: Dict[str, int] = {}
    if PY_PKG_DIR.is_dir():
        for p in PY_PKG_DIR.rglob("*.py"):
            if "__pycache__" in p.parts:
                continue
            try:
                out[str(p)] = p.stat().st_mtime_ns
            except OSError:
                pass
    # Watch only top-level dev/*.py (never recurse into dev/.venv or dev/.dev_data!)
    if DEV_DIR.is_dir():
        for p in DEV_DIR.glob("*.py"):
            try:
                out[str(p)] = p.stat().st_mtime_ns
            except OSError:
                pass
    init_py = PLUGIN_ROOT / "__init__.py"
    if init_py.is_file():
        out[str(init_py)] = init_py.stat().st_mtime_ns
    return out


def _detect_dev_comfy_root(cli_root: str = "") -> Optional[Path]:
    """Resolve ComfyUI root from CLI arg, env var, parent custom_nodes, or current Python venv ancestor."""
    candidates: List[Path] = []
    if cli_root and cli_root.strip():
        candidates.append(Path(cli_root.strip()))
    env_root = os.environ.get("XCN_COMFY_ROOT", "").strip()
    if env_root:
        candidates.append(Path(env_root))
    if PLUGIN_ROOT.parent.name.lower() == "custom_nodes":
        candidates.append(PLUGIN_ROOT.parent.parent)
    try:
        py_path = Path(sys.executable).resolve()
        for parent in list(py_path.parents)[:5]:
            if (parent / "comfy").is_dir() and ((parent / "main.py").is_file() or (parent / "models").is_dir()):
                candidates.append(parent)
            nested = parent / "ComfyUI"
            if (nested / "comfy").is_dir() and ((nested / "main.py").is_file() or (nested / "models").is_dir()):
                candidates.append(nested)
    except Exception:
        pass
    for cand in candidates:
        try:
            if cand.is_dir():
                return cand.resolve()
        except OSError:
            continue
    return None


def _clean_dev_data_dir() -> None:
    import shutil

    target = DEV_DIR / ".dev_data"
    if target.exists():
        shutil.rmtree(target, ignore_errors=True)


def run_supervisor(args: argparse.Namespace) -> None:
    if getattr(args, "clean_data", False):
        _clean_dev_data_dir()
        print(f"[XCN Dev HMR] Cleaned dev data directory: {DEV_DIR / '.dev_data'}")

    worker_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if getattr(args, "mock", False) and not getattr(args, "real", False):
        worker_cmd.append("--mock")
    elif getattr(args, "real", False):
        worker_cmd.append("--real")
    if args.use_prod_data:
        worker_cmd.append("--use-prod-data")
    if args.comfy_root:
        worker_cmd.extend(["--comfy-root", args.comfy_root])

    print(f"[XCN Dev HMR] Starting ComfyUI Frontend Dev Supervisor on http://{args.host}:{args.port}")
    proc = subprocess.Popen(worker_cmd)
    if args.open:
        time.sleep(0.7)
        webbrowser.open(f"http://{args.host}:{args.port}")

    last_mtimes = _snapshot_py_mtimes()
    try:
        while True:
            time.sleep(0.4)
            if proc.poll() is not None:
                print(f"[XCN Dev HMR] Worker exited (code {proc.returncode}). Waiting for file change to restart...")
                while _snapshot_py_mtimes() == last_mtimes:
                    time.sleep(0.4)
                last_mtimes = _snapshot_py_mtimes()
                proc = subprocess.Popen(worker_cmd)
                continue

            cur_mtimes = _snapshot_py_mtimes()
            if cur_mtimes != last_mtimes:
                changed = [Path(k).name for k in cur_mtimes if cur_mtimes.get(k) != last_mtimes.get(k)]
                print(f"[XCN Dev HMR] Python changed ({', '.join(changed[:4])}) -> restarting worker...")
                last_mtimes = cur_mtimes
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                proc = subprocess.Popen(worker_cmd)
    except KeyboardInterrupt:
        print("\n[XCN Dev HMR] Shutting down...")
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------
# Worker Mode (aiohttp ComfyUI 1.43.0 Mock + Real Plugin API + Live HMR)
# ---------------------------------------------------------------------------

def _locate_comfy_frontend_static() -> tuple[Path, str]:
    try:
        import comfyui_frontend_package  # type: ignore

        static_dir = Path(comfyui_frontend_package.__file__).parent / "static"
        if static_dir.is_dir():
            ver = str(getattr(comfyui_frontend_package, "__version__", "1.43.0") or "1.43.0")
            return static_dir, ver
    except Exception:
        pass
    raise RuntimeError(
        "comfyui_frontend_package is not installed in this Python environment.\n"
        "Run with ComfyUI's venv python, e.g.: <ComfyUI>/venv/Scripts/python.exe dev/dev_server.py"
    )


def _ensure_demo_ref_image(upload_dir: Path) -> Path:
    """Create a pleasing gradient sample PNG for the showcase LoadImage node."""
    target = upload_dir / "demo_ref.png"
    if target.is_file():
        return target
    from PIL import Image, ImageDraw

    w, h = 384, 512
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / max(1, h - 1)
        r = int(28 + 65 * t)
        g = int(34 + 55 * (1 - abs(t - 0.5) * 1.4))
        b = int(68 + 110 * (1 - t * 0.4))
        draw.line([(0, y), (w, y)], fill=(r, g, b))
    draw.rounded_rectangle([28, 36, w - 28, h - 36], radius=22, outline=(120, 180, 255), width=3)
    draw.text((64, 210), "XCN DEV REFERENCE", fill=(235, 242, 255))
    draw.text((64, 242), "Drop / Paste any image", fill=(165, 190, 230))
    draw.text((64, 266), "into the Composer node!", fill=(165, 190, 230))
    img.save(target, format="PNG")
    return target


class DevMockWD14:
    """Fast realistic mock WD14 engine for UI/UX development (swappable to real engine live)."""

    def __init__(self, real_engine, lifecycle):
        self.real_engine = real_engine
        self.lifecycle = lifecycle
        self.mock_enabled = True

    def tag_images(self, images, overrides=None):
        if not self.mock_enabled:
            return self.real_engine.tag_images(images, overrides=overrides)
        self.lifecycle.acquire("wd14", "mock:wd-eva02-tagger-2026-canary", free_comfy_vram=False)
        try:
            time.sleep(0.28)
            tags = [
                "1girl",
                "solo",
                "long hair",
                "twintails",
                "pink hair",
                "blue eyes",
                "school uniform",
                "sailor collar",
                "looking at viewer",
                "blush",
                "smile",
                "strawberry crepe",
                "sunset",
                "golden hour",
                "uncensored",
            ]
            return {
                "model": "mock:wd-eva02-tagger-2026-canary.safetensors",
                "tags_text": ", ".join(tags),
                "tags": tags,
                "scored": [{"tag": t, "score": 0.91 - i * 0.03, "category": "general"} for i, t in enumerate(tags)],
                "image_count": len(images),
            }
        finally:
            self.lifecycle.release("wd14", unload_slot=True)


class DevMockLLM:
    """Fast realistic mock LLM/VLM engine for UI/UX development (swappable to real engine live)."""

    def __init__(self, real_engine, lifecycle):
        self.real_engine = real_engine
        self.lifecycle = lifecycle
        self.mock_enabled = True

    def profile_supports_vision(self, profile):
        if isinstance(profile, dict):
            if profile.get("provider") == "openai_api":
                return bool(profile.get("supports_vision", True))
            if "mmproj_path" in profile:
                return bool(str(profile.get("mmproj_path") or "").strip())
        return self.real_engine.profile_supports_vision(profile)

    def test_profile(self, profile):
        return self.real_engine.test_profile(profile)

    def preload_profile(
        self,
        *,
        profile_id: Optional[str] = None,
        profile_override: Optional[Dict[str, Any]] = None,
        target: str = "ram",
    ) -> Dict[str, Any]:
        if not self.mock_enabled:
            return self.real_engine.preload_profile(
                profile_id=profile_id,
                profile_override=profile_override,
                target=target,
            )
        label = str((profile_override or {}).get("name") or profile_id or "default")
        fake_path = str((profile_override or {}).get("model_path") or f"mock://{label}")
        if target == "ram":
            self.lifecycle.mark_ram_warm(fake_path, label, 4096.0)
            return {
                "ok": True,
                "tier": "ram_warm",
                "elapsed_ms": 120,
                "size_mb": 4096.0,
                "message": f"[Mock] 已将 {label} 预热至运存页缓存（0 MB 显存占用）",
                "lifecycle": self.lifecycle.status(),
            }
        self.lifecycle.acquire("llm", f"mock:{label}", free_comfy_vram=False)
        self.lifecycle.mark_ram_warm(fake_path, label, 4096.0)
        self.lifecycle.release("llm", unload_slot=False, keep_alive_sec=300.0)
        return {
            "ok": True,
            "tier": "vram_hot",
            "elapsed_ms": 260,
            "cached_in_vram": False,
            "message": f"[Mock] 已将 {label} 载入显存热驻留",
            "lifecycle": self.lifecycle.status(),
        }

    @staticmethod
    def _infer_effective_task(task: str, custom_system_prompt: str) -> str:
        sys_low = (custom_system_prompt or "").strip().lower()
        if sys_low:
            if any(k in sys_low for k in ("visual captioner", "attached image(s)", "describe_image")):
                return "describe_image"
            if any(k in sys_low for k in ("bilingual prompt translator", "chinese description", "zh_to_prompt")):
                return "zh_to_prompt"
            if any(k in sys_low for k in ("natural-language visual description", "vivid, cohesive english", "expand_nl")):
                return "expand_nl"
            if any(k in sys_low for k in ("danbooru tag specialist", "refine, deduplicate", "refine_tags")):
                return "refine_tags"
            if any(k in sys_low for k in ("creative anime illustration prompt designer", "brainstorm")):
                return "brainstorm"
            return "custom"
        return task or "auto"

    def generate(
        self,
        *,
        user_text: str,
        task: str = "auto",
        profile_id: Optional[str] = None,
        profile_override: Optional[Dict[str, Any]] = None,
        image_paths: Optional[List[str]] = None,
        history_messages: Optional[List[Dict[str, str]]] = None,
        custom_system_prompt: str = "",
        seed: Optional[int] = None,
        on_stream: Any = None,
        cancel_event: Any = None,
        evict_after: bool = False,
    ) -> Dict[str, Any]:
        if not self.mock_enabled:
            return self.real_engine.generate(
                user_text=user_text,
                task=task,
                profile_id=profile_id,
                profile_override=profile_override,
                image_paths=image_paths,
                history_messages=history_messages,
                custom_system_prompt=custom_system_prompt,
                seed=seed,
                on_stream=on_stream,
                cancel_event=cancel_event,
                evict_after=evict_after,
            )

        override_path = str((profile_override or {}).get("model_path") or "").strip()
        model_label = Path(override_path).stem if override_path else (profile_id or "default")
        was_hot = self.lifecycle.status().get("tier") == "vram_hot"
        self.lifecycle.acquire("llm", f"mock:{model_label}", free_comfy_vram=False)
        try:
            t0 = time.perf_counter()
            if callable(on_stream):
                if not was_hot:
                    on_stream({"type": "stage", "stage": "loading_vram", "cached_in_vram": False})
                    time.sleep(0.12)
                on_stream({"type": "stage", "stage": "prefill", "cached_in_vram": was_hot})
                time.sleep(0.06)
            load_ms = 0 if was_hot else 120
            has_img = bool(image_paths)
            base = (user_text or "").strip()
            hist = history_messages or []
            ctx_count = len(hist)
            ctx_hint = f" [ctx:{ctx_count}条]" if ctx_count > 0 else ""
            effective_task = self._infer_effective_task(task, custom_system_prompt)
            if has_img:
                out = (
                    f"1girl, solo, upper body, expressive eyes, detailed outfit, soft rim lighting, bokeh background\n\n"
                    f"Based on the attached reference image"
                    + (f" and your note ({base})" if base else "")
                    + f"{ctx_hint}, she stands in luminous twilight with crisp anime cel-shading and rich atmospheric depth."
                )
            elif effective_task == "describe_image":
                out = (
                    f"[No reference image attached — captioning fallback from text{ctx_hint}] "
                    "1girl, solo, upper body, expressive eyes, detailed outfit, soft rim lighting\n\n"
                    + (f"Following your note ({base}), " if base else "")
                    + "she stands in luminous twilight with crisp anime cel-shading and rich atmospheric depth."
                )
            elif effective_task == "refine_tags":
                seed_tags = base or "1girl, solo, silver hair"
                out = (
                    f"{seed_tags}, masterpiece, best quality, expressive eyes, dynamic lighting, "
                    "intricate clothing details, soft rim light, depth of field"
                    + ctx_hint
                )
            elif effective_task == "zh_to_prompt":
                out = (
                    "1girl, cyberpunk street, neon lights, rain, wet reflections, holding transparent umbrella, "
                    "cinematic angle, glowing cyan and magenta highlights\n\n"
                    f"Translated & expanded from 「{base or '灵感随机'}」{ctx_hint}: A luminous rain-soaked anime night scene "
                    "with expressive rim light and shallow depth of field."
                )
            elif effective_task == "expand_nl":
                lead = f"Expanding ({base}){ctx_hint}: " if base else ""
                out = (
                    f"{lead}Bathed in warm golden-hour light streaming across the frame, fine dust motes drift gently in the air. "
                    "Crisp anime linework blends with painterly soft shadows and rich atmospheric depth."
                )
            elif effective_task == "custom" and custom_system_prompt.strip():
                out = (
                    f"[Custom Skill{ctx_hint}] {base or 'Ready.'} — responded following your custom instructions."
                )
            elif effective_task == "brainstorm":
                out = (
                    "1girl, solo, silver hair, windswept bangs, starlight hair ornament, cozy rooftop at dusk, "
                    "glowing city skyline, looking back over shoulder, gentle smile, cinematic lighting"
                )
            else:
                # Neutral direct response without injecting hardcoded anime prompts
                out = f"{base or 'Hello!'}{ctx_hint} — (Mock direct reply without forced system prompt.)"

            reasoning = f"Analyzing user input ({len(base)} chars) with task={effective_task}, custom_sys={'yes' if custom_system_prompt.strip() else 'no'}."
            emitted_parts: List[str] = []
            cancelled = False
            if callable(on_stream):
                on_stream({"type": "stage", "stage": "thinking"})
                on_stream({"type": "delta", "content": "", "reasoning": reasoning})
                time.sleep(0.05)
                on_stream({"type": "stage", "stage": "generating"})
                step = 10
                for idx in range(0, len(out), step):
                    if cancel_event is not None and cancel_event.is_set():
                        cancelled = True
                        break
                    chunk = out[idx : idx + step]
                    emitted_parts.append(chunk)
                    on_stream({"type": "delta", "content": chunk, "reasoning": ""})
                    time.sleep(0.02)
                final_text = "".join(emitted_parts)
            else:
                time.sleep(0.18)
                final_text = out

            gen_ms = round((time.perf_counter() - t0) * 1000)
            return {
                "ok": True,
                "text": final_text,
                "reasoning": reasoning,
                "used_vision": has_img,
                "provider": "mock",
                "model": f"mock-{'vlm' if has_img else 'llm'} ({model_label})",
                "task": effective_task,
                "load_ms": load_ms,
                "gen_ms": gen_ms,
                "cached_in_vram": was_hot,
                "cancelled": cancelled,
            }
        finally:
            self.lifecycle.release("llm", unload_slot=bool(evict_after), keep_alive_sec=0.0 if evict_after else 300.0)


def run_worker(args: argparse.Namespace) -> None:
    from aiohttp import web

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("xcn_dev")

    if getattr(args, "clean_data", False):
        _clean_dev_data_dir()
        logger.info("[XCN Dev] Cleaned dev data directory: %s", DEV_DIR / ".dev_data")

    frontend_static, frontend_version = _locate_comfy_frontend_static()

    # Auto-detect ComfyUI root for discovering real tags/wildcards/models/input images
    comfy_root_path = _detect_dev_comfy_root(getattr(args, "comfy_root", "") or "")
    if comfy_root_path is not None:
        os.environ["XCN_COMFY_ROOT"] = str(comfy_root_path)

    # Always write dev state to isolated dev/.dev_data/ so dev experiments never pollute production resources/ or runtime/.
    # If --use-prod-data is passed, snapshot production runtime/ into an isolated copy under dev/.dev_data/prod_copy/.
    if args.use_prod_data:
        import shutil
        from xcn_every_prompt.paths import copy_sqlite_db_safe

        dev_data_dir = DEV_DIR / ".dev_data" / "prod_copy"
        prod_runtime = PLUGIN_ROOT / "runtime"
        prod_resources = PLUGIN_ROOT / "resources"
        prod_legacy = PLUGIN_ROOT / "data"
        (dev_data_dir / "runtime" / "db").mkdir(parents=True, exist_ok=True)
        (dev_data_dir / "runtime" / "cache").mkdir(parents=True, exist_ok=True)
        (dev_data_dir / "runtime" / "attachments").mkdir(parents=True, exist_ok=True)
        (dev_data_dir / "resources" / "skills").mkdir(parents=True, exist_ok=True)

        cfg_dst = dev_data_dir / "runtime" / "config.json"
        if not cfg_dst.exists():
            for src_f in (prod_runtime / "config.json", prod_legacy / "config.json"):
                if src_f.is_file():
                    shutil.copy2(src_f, cfg_dst)
                    break

        for src_cands, dst_f in (
            ((prod_runtime / "db" / "every_prompt.db", prod_legacy / "every_prompt.db"), dev_data_dir / "runtime" / "db" / "every_prompt.db"),
            ((prod_runtime / "cache" / "tag_index.db", prod_legacy / "tag_index.db"), dev_data_dir / "runtime" / "cache" / "tag_index.db"),
        ):
            if dst_f.exists():
                continue
            for src_f in src_cands:
                if src_f.is_file():
                    copy_sqlite_db_safe(src_f, dst_f)
                    break

        for src_dir, dst_dir in (
            (prod_resources / "skills", dev_data_dir / "resources" / "skills"),
            (prod_runtime / "attachments", dev_data_dir / "runtime" / "attachments"),
        ):
            if src_dir.is_dir():
                for item in src_dir.iterdir():
                    if item.is_file() and not (dst_dir / item.name).exists():
                        try:
                            shutil.copy2(item, dst_dir / item.name)
                        except OSError:
                            pass
        logger.info("[XCN Dev] Using isolated snapshot copy of production runtime at %s (production runtime/ is never written)", dev_data_dir)
    else:
        dev_data_dir = DEV_DIR / ".dev_data"
        dev_data_dir.mkdir(parents=True, exist_ok=True)
    dev_uploads_dir = DEV_DIR / ".dev_data" / "runtime" / "comfy_input"
    dev_uploads_dir.mkdir(parents=True, exist_ok=True)

    comfy_input_dirs: List[Path] = [dev_uploads_dir]
    if comfy_root_path is not None and (comfy_root_path / "input").is_dir():
        comfy_input_dirs.append(comfy_root_path / "input")
    _IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def _list_input_images() -> List[str]:
        seen: Set[str] = set()
        names: List[str] = []
        for idir in comfy_input_dirs:
            if not idir.is_dir():
                continue
            try:
                for p in sorted(idir.iterdir(), key=lambda x: x.name.lower()):
                    if p.is_file() and p.suffix.lower() in _IMG_EXTS and p.name not in seen:
                        seen.add(p.name)
                        names.append(p.name)
                        if len(names) >= 200:
                            return names
            except OSError:
                continue
        if not names:
            _ensure_demo_ref_image(dev_uploads_dir)
            names.append("demo_ref.png")
        return names

    def _resolve_input_image(filename: str) -> Optional[Path]:
        clean = Path(str(filename or "")).name
        if not clean or Path(clean).suffix.lower() not in _IMG_EXTS:
            return None
        for idir in comfy_input_dirs:
            try:
                root_res = idir.resolve()
                cand = (idir / clean).resolve()
                if cand.is_file() and cand.is_relative_to(root_res):
                    return cand
            except OSError:
                continue
        if clean == "demo_ref.png":
            return _ensure_demo_ref_image(dev_uploads_dir)
        return None

    def _deny_non_local_dev(request: web.Request) -> Optional[web.Response]:
        """Protect Dev control, upload, and real-node execution routes to loopback local browser requests only."""
        if request.headers.get("X-Forwarded-For") or request.headers.get("Forwarded"):
            return web.json_response({"ok": False, "error": "Dev control endpoints forbid proxied requests"}, status=403)
        remote = str(request.remote or "").strip()
        if remote not in ("127.0.0.1", "::1", "localhost"):
            return web.json_response({"ok": False, "error": "Dev control endpoints require loopback access"}, status=403)
        origin = str(request.headers.get("Origin") or "").strip().lower()
        if origin and not (
            origin.startswith("http://127.0.0.1:")
            or origin.startswith("http://localhost:")
            or origin.startswith("http://[::1]:")
            or origin in ("http://127.0.0.1", "http://localhost", "http://[::1]")
        ):
            return web.json_response({"ok": False, "error": "Cross-origin Dev control request denied"}, status=403)
        return None

    # Create lightweight PromptServer shim BEFORE importing plugin routes so register_routes() binds directly!
    routes = web.RouteTableDef()
    comfy_ws_clients: Set[web.WebSocketResponse] = set()
    hmr_ws_clients: Set[web.WebSocketResponse] = set()
    loop_holder: Dict[str, Optional[asyncio.AbstractEventLoop]] = {"loop": None}

    async def broadcast_comfy(msg_type: str, data: Dict[str, Any]) -> None:
        payload = json.dumps({"type": msg_type, "data": data})
        dead = []
        for ws in list(comfy_ws_clients):
            try:
                await ws.send_str(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            comfy_ws_clients.discard(ws)

    fake_server_mod = types.ModuleType("server")

    class _ShimPromptServer:
        instance = None

        def __init__(self):
            self.routes = routes

        def has_active_clients(self) -> bool:
            return len(comfy_ws_clients) > 0

        def send_sync(self, event: str, data: Any, sid: Optional[str] = None) -> None:
            loop = loop_holder.get("loop")
            if loop is None or loop.is_closed():
                try:
                    loop = asyncio.get_running_loop()
                    loop_holder["loop"] = loop
                except RuntimeError:
                    return
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is loop:
                loop.create_task(broadcast_comfy(event, data))
            else:
                asyncio.run_coroutine_threadsafe(broadcast_comfy(event, data), loop)

    _ShimPromptServer.instance = _ShimPromptServer()
    fake_server_mod.PromptServer = _ShimPromptServer
    sys.modules["server"] = fake_server_mod

    # Initialize isolated singletons pointing to dev_layout (`dev/.dev_data/{resources,runtime}`)
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.engines.llm_engine as llm_mod
    import xcn_every_prompt.engines.wd14_engine as wd14_mod
    import xcn_every_prompt.lifecycle as lc_mod
    import xcn_every_prompt.paths as paths_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.tag_dict as tag_mod
    import xcn_every_prompt.wildcards as wc_mod
    from xcn_every_prompt.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, XCN_Echo, XCN_EveryPrompt
    from xcn_every_prompt.routes import register_routes

    dev_layout = paths_mod.PluginLayout(
        resources_dir=dev_data_dir / "resources",
        runtime_dir=dev_data_dir / "runtime",
        is_default_plugin_layout=False,
        flat_db_path=False,
    )
    dev_layout.ensure_directories()

    cfg_mgr = cfg_mod.ConfigManager(layout=dev_layout, comfy_root=comfy_root_path)
    db = db_mod.PromptDatabase(
        db_path=dev_layout.db_path,
        rules_dir=dev_layout.rules_dir,
        prompts_dir=dev_layout.prompts_dir,
        config_manager=cfg_mgr,
    )
    lc = lc_mod.ModelLifecycleManager()
    wc = wc_mod.WildcardEngine(config_manager=cfg_mgr, index_dir=dev_layout.wildcard_index_dir)
    td = tag_mod.TagDictionary(
        config_manager=cfg_mgr,
        index_db_path=dev_layout.tag_index_db_path,
        custom_tags_path=dev_layout.custom_tags_file,
    )

    # Warm up tag dictionary index asynchronously so the first keystroke never blocks on cold rebuild
    import threading
    threading.Thread(target=lambda: td.ensure_built(), name="xcn-tag-warmup", daemon=True).start()

    real_wd14 = wd14_mod.WD14TaggerEngine(config_manager=cfg_mgr, lifecycle=lc)
    real_llm = llm_mod.LLMEngine(config_manager=cfg_mgr, lifecycle=lc)
    use_mock = bool(getattr(args, "mock", False)) and not bool(getattr(args, "real", False))
    mock_wd14 = DevMockWD14(real_wd14, lc)
    mock_llm = DevMockLLM(real_llm, lc)
    mock_wd14.mock_enabled = use_mock
    mock_llm.mock_enabled = use_mock

    attachments = pipe_mod.AttachmentStore(dev_layout.attachments_dir)
    pipeline = pipe_mod.PromptPipeline(
        config_manager=cfg_mgr,
        db=db,
        wildcards=wc,
        wd14=mock_wd14,
        llm=mock_llm,
        attachments=attachments,
    )

    # Wire singletons so all plugin routes use our dev instances
    cfg_mod._default_config_manager = cfg_mgr
    db_mod._default_db = db
    lc_mod._default_lifecycle = lc
    wc_mod._default_wildcards = wc
    tag_mod._default_tag_dict = td
    wd14_mod._default_wd14 = mock_wd14
    llm_mod._default_llm = mock_llm
    pipe_mod._default_pipeline = pipeline

    # Register ALL real `/xcn_every_prompt/*` endpoints with dev + real ComfyUI input dirs injected!
    register_routes(extra_comfy_input_dirs=comfy_input_dirs)

    # In-memory ComfyUI settings tailored to the user's dark Classic LiteGraph workflow
    dev_settings: Dict[str, Any] = {
        "Comfy.ColorPalette": "dark",
        "Comfy.UseNewMenu": "Top",
        "Comfy.VueNodes.Enabled": False,
        "Comfy.DevMode": True,
        "Comfy.Minimap.Visible": False,
        "Comfy.Notification.ShowVersionUpdates": False,
        "Comfy.RightSidePanel.IsOpen": False,
        "Comfy.Workflow.ConfirmClear": False,
        "Comfy.TutorialCompleted": True,
        "Comfy.Workflow.ShowMissingModelsWarning": False,
        "Comfy.WorkflowActions.SeenItems": ["enter-app-mode", "enter-builder-mode"],
    }
    dev_userdata: Dict[str, bytes] = {}
    prompt_history: Dict[str, Any] = {}
    queue_running_rows: List[List[Any]] = []
    queue_pending_rows: List[List[Any]] = []
    prompt_counter = {"n": 0}
    interrupt_flag = {"requested": False}
    dev_outputs_dir = dev_data_dir / "comfy_output"
    dev_outputs_dir.mkdir(parents=True, exist_ok=True)

    async def broadcast_hmr(payload: Dict[str, Any]) -> None:
        text = json.dumps(payload)
        dead = []
        for ws in list(hmr_ws_clients):
            try:
                await ws.send_str(text)
            except Exception:
                dead.append(ws)
        for ws in dead:
            hmr_ws_clients.discard(ws)

    # --- Dev Control Endpoints (`/xcn_dev/*`) ---

    @routes.get("/xcn_dev/mode")
    async def dev_get_mode(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        return web.json_response({
            "ok": True,
            "mock": mock_wd14.mock_enabled,
            "real": not mock_wd14.mock_enabled,
            "frontend_version": frontend_version,
            "python": sys.executable,
            "data_dir": str(dev_data_dir),
            "comfy_root": str(comfy_root_path) if comfy_root_path else "",
        })

    @routes.post("/xcn_dev/mode")
    async def dev_set_mode(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        body = await request.json()
        mock_flag = bool(body.get("mock", False))
        mock_wd14.mock_enabled = mock_flag
        mock_llm.mock_enabled = mock_flag
        return web.json_response({"ok": True, "mock": mock_flag, "real": not mock_flag})

    @routes.post("/xcn_dev/reset_data")
    async def dev_reset_data(request):
        """Clear dev SQLite test data, dev file-backed prompts/rules, & dev attachments."""
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        import shutil

        for rdir in (dev_layout.prompts_dir, dev_layout.rules_dir):
            if rdir.is_dir():
                for entry in list(rdir.iterdir()):
                    if entry.name.casefold() == "readme.md":
                        continue
                    try:
                        if entry.is_dir():
                            shutil.rmtree(entry, ignore_errors=True)
                        else:
                            entry.unlink(missing_ok=True)
                    except OSError:
                        pass
        with db._connect() as conn:
            for tbl in ("chat_messages", "chat_turns", "run_snapshots", "chat_sessions", "prompts", "history", "rule_sets"):
                try:
                    conn.execute(f"DELETE FROM {tbl}")
                except Exception:
                    pass
            conn.commit()
        db._rules_dir_sig = None
        db._prompts_dir_sig = None
        db._ensure_defaults()
        db.ensure_session("default", title="默认会话")
        removed_atts = 0
        if attachments.base_dir.is_dir():
            for p in attachments.base_dir.iterdir():
                if p.is_file():
                    try:
                        p.unlink(missing_ok=True)
                        removed_atts += 1
                    except OSError:
                        pass
        prompt_history.clear()
        return web.json_response({"ok": True, "removed_attachments": removed_atts})

    @routes.post("/xcn_dev/seed_demo")
    async def dev_seed_demo(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        demo_prompts = [
            {
                "title": "三月七 · 草莓可丽饼",
                "kind": "full",
                "folder": "Anima/Characters",
                "tags": ["崩铁", "甜美", "日常"],
                "notes": "高频日常角色模板",
                "favorite": True,
                "content": (
                    "1girl, solo, march 7th \\(honkai: star rail\\), pink hair, blue eyes, twintails, "
                    "holding strawberry crepe, playful smile, blush, sailor collar, pastel blue background, soft sunlit atmosphere"
                ),
            },
            {
                "title": "粉毛居酒屋夜景",
                "kind": "full",
                "folder": "Anima/Scenes",
                "tags": ["夜景", "自然语言"],
                "notes": "Anima 图文混排自然语言范例",
                "favorite": True,
                "content": (
                    "A solo girl with long pink hair tied in a high ponytail, winking playfully at a cozy evening food stall. "
                    "Warm golden paper lanterns softly illuminate her face with rich bokeh in the night background."
                ),
            },
            {
                "title": "通用画质与光影前缀（示例）",
                "kind": "prefix",
                "folder": "Demo/Styles",
                "tags": ["前缀", "画质"],
                "notes": "常用画质与风格前缀示例",
                "favorite": True,
                "content": "masterpiece, best quality, sharp focus, soft rim lighting, balanced anime color palette",
            },
            {
                "title": "风格调度标签示例",
                "kind": "artist",
                "folder": "Demo/Styles",
                "tags": ["风格", "调度"],
                "notes": "多风格权重调度语法示例",
                "favorite": True,
                "content": "[(watercolor style:0.7), (cel shading:0.8), :soft pastel palette:10]",
            },
            {
                "title": "激进通用负面预设",
                "kind": "negative",
                "folder": "Anima/Negative",
                "tags": ["负面"],
                "notes": "替代画布散落的负面文本框",
                "favorite": True,
                "content": "worst quality, low quality, lowres, jpeg artifacts, watermark, signature, bad hands, mutated hands, extra digits, furry, comic",
            },
        ]
        summary = db.import_library({"prompts": demo_prompts})
        db.record_history(
            final_prompt=demo_prompts[0]["content"],
            negative_prompt=demo_prompts[4]["content"],
            raw_prompt=demo_prompts[0]["content"],
            source_mode="direct",
            seed=42,
        )
        return web.json_response({"ok": True, **summary})

    @routes.get("/xcn_dev_hmr")
    async def dev_hmr_ws(request):
        ws = web.WebSocketResponse(heartbeat=20.0)
        await ws.prepare(request)
        hmr_ws_clients.add(ws)
        await ws.send_str(json.dumps({"type": "connected", "mock": mock_wd14.mock_enabled}))
        try:
            async for _ in ws:
                pass
        finally:
            hmr_ws_clients.discard(ws)
        return ws

    # --- Minimal ComfyUI 1.43.0 Core API Surface ---

    def _build_object_info() -> Dict[str, Any]:
        # Build real schema directly from XCN_EveryPrompt!
        cls = XCN_EveryPrompt
        inp = cls.INPUT_TYPES()
        xcn_info = {
            "input": inp,
            "input_order": {k: list(v.keys()) for k, v in inp.items()},
            "is_input_list": False,
            "output": list(cls.RETURN_TYPES),
            "output_is_list": [False] * len(cls.RETURN_TYPES),
            "output_name": list(cls.RETURN_NAMES),
            "name": "XCN_EveryPrompt",
            "display_name": NODE_DISPLAY_NAME_MAPPINGS["XCN_EveryPrompt"],
            "description": "All-in-One Multimodal Prompt Composer & Studio Workbench",
            "python_module": "custom_nodes.xcn-every-prompt",
            "category": cls.CATEGORY,
            "output_node": False,
        }

        sample_imgs = _list_input_images()
        load_image_info = {
            "input": {
                "required": {
                    "image": [sample_imgs, {"image_upload": True}],
                }
            },
            "input_order": {"required": ["image"]},
            "is_input_list": False,
            "output": ["IMAGE", "MASK"],
            "output_is_list": [False, False],
            "output_name": ["IMAGE", "MASK"],
            "name": "LoadImage",
            "display_name": "Load Image",
            "description": "Loads an image from ComfyUI/dev input directory for lazy image input wiring",
            "python_module": "nodes",
            "category": "image",
            "output_node": False,
        }

        dev_preview_info = {
            "input": {
                "required": {
                    "text": ["STRING", {"forceInput": True}],
                }
            },
            "input_order": {"required": ["text"]},
            "is_input_list": False,
            "output": [],
            "output_is_list": [],
            "output_name": [],
            "name": "XCN_DevPreview",
            "display_name": "XCN Dev Text Preview",
            "description": "Displays emitted STRING outputs inside the Dev HMR sandbox",
            "python_module": "custom_nodes.xcn-every-prompt",
            "category": "XCN/Dev",
            "output_node": True,
        }

        dev_img_preview_info = {
            "input": {
                "required": {
                    "images": ["IMAGE", {"forceInput": True}],
                }
            },
            "input_order": {"required": ["images"]},
            "is_input_list": False,
            "output": [],
            "output_is_list": [],
            "output_name": [],
            "name": "XCN_DevImagePreview",
            "display_name": "XCN Dev Image Preview",
            "description": "Displays emitted IMAGE outputs inside the Dev HMR sandbox",
            "python_module": "custom_nodes.xcn-every-prompt",
            "category": "XCN/Dev",
            "output_node": True,
        }

        echo_cls = XCN_Echo
        echo_inp = echo_cls.INPUT_TYPES()
        echo_info = {
            "input": echo_inp,
            "input_order": {k: list(v.keys()) for k, v in echo_inp.items()},
            "is_input_list": False,
            "output": list(echo_cls.RETURN_TYPES),
            "output_is_list": [False] * len(echo_cls.RETURN_TYPES),
            "output_name": list(echo_cls.RETURN_NAMES),
            "name": "XCN_Echo",
            "display_name": NODE_DISPLAY_NAME_MAPPINGS["XCN_Echo"],
            "description": "Echo workflow output images/videos back into a chat session as an ECHO Role",
            "python_module": "custom_nodes.xcn-every-prompt",
            "category": echo_cls.CATEGORY,
            "output_node": True,
        }

        return {
            "XCN_EveryPrompt": xcn_info,
            "XCN_Echo": echo_info,
            "LoadImage": load_image_info,
            "XCN_DevPreview": dev_preview_info,
            "XCN_DevImagePreview": dev_img_preview_info,
        }

    @routes.get("/ws")
    async def comfy_ws(request):
        loop_holder["loop"] = asyncio.get_running_loop()
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        comfy_ws_clients.add(ws)
        sid = request.query.get("clientId") or uuid.uuid4().hex
        await ws.send_str(
            json.dumps({
                "type": "status",
                "data": {"status": {"exec_info": {"queue_remaining": 0}}, "sid": sid},
            })
        )
        try:
            async for _ in ws:
                pass
        finally:
            comfy_ws_clients.discard(ws)
        return ws

    @routes.get("/object_info")
    async def comfy_object_info(request):
        return web.json_response(_build_object_info())

    @routes.get("/object_info/{node_class}")
    async def comfy_object_info_one(request):
        nc = request.match_info.get("node_class", "")
        all_info = _build_object_info()
        return web.json_response({nc: all_info[nc]} if nc in all_info else {})

    @routes.get("/extensions")
    async def comfy_extensions(request):
        ts = int(time.time())
        return web.json_response([
            f"/extensions/xcn-every-prompt/xcn_every_prompt.js?v={ts}",
            f"/extensions/xcn-dev-hmr/hmr_client.js?v={ts}",
        ])

    @routes.get("/default_workflow")
    async def comfy_default_workflow(request):
        return web.FileResponse(
            str(DEV_DIR / "showcase_workflow.json"),
            headers={"Cache-Control": "no-store"},
        )

    @routes.get("/system_stats")
    async def comfy_system_stats(request):
        def _collect_stats() -> Dict[str, Any]:
            ram = lc_mod.get_ram_info()
            vram = lc_mod.get_vram_info()
            torch_mod = lc_mod._get_torch()
            torch_ver = str(getattr(torch_mod, "__version__", "unavailable")) if torch_mod is not None else "unavailable"
            devices = []
            if vram.get("cuda_available"):
                devices.append({
                    "name": vram.get("device_name") or "CUDA GPU",
                    "type": "cuda",
                    "index": 0,
                    "vram_total": int(vram.get("total_mb", 0)) * 1024 * 1024,
                    "vram_free": int(vram.get("free_mb", 0)) * 1024 * 1024,
                    "torch_vram_total": int(vram.get("torch_reserved_mb", 0)) * 1024 * 1024,
                    "torch_vram_free": max(0, int(vram.get("torch_reserved_mb", 0)) - int(vram.get("torch_allocated_mb", 0))) * 1024 * 1024,
                })
            else:
                devices.append({
                    "name": "CPU",
                    "type": "cpu",
                    "index": 0,
                    "vram_total": 0,
                    "vram_free": 0,
                    "torch_vram_total": 0,
                    "torch_vram_free": 0,
                })
            return {
                "system": {
                    "os": os.name,
                    "ram_total": int(ram.get("total_mb", 0)) * 1024 * 1024,
                    "ram_free": int(ram.get("available_mb", 0)) * 1024 * 1024,
                    "comfyui_version": f"dev-real-{'mock' if mock_wd14.mock_enabled else 'node'}",
                    "required_frontend_version": frontend_version,
                    "python_version": sys.version,
                    "pytorch_version": torch_ver,
                    "embedded_python": False,
                    "argv": ["dev_server.py"],
                },
                "devices": devices,
            }

        return web.json_response(await asyncio.to_thread(_collect_stats))

    @routes.get("/features")
    async def comfy_features(request):
        return web.json_response({
            "supports_preview_metadata": True,
            "max_upload_size": 104857600,
        })

    @routes.get("/users")
    async def comfy_users(request):
        return web.json_response({"storage": "server", "migrated": True})

    @routes.get("/settings")
    async def comfy_get_settings(request):
        return web.json_response(dev_settings)

    @routes.get("/settings/{id}")
    async def comfy_get_setting(request):
        sid = request.match_info.get("id", "")
        return web.json_response(dev_settings.get(sid, None))

    @routes.post("/settings")
    async def comfy_post_settings(request):
        try:
            body = await request.json()
            if isinstance(body, dict):
                dev_settings.update(body)
        except Exception:
            pass
        return web.Response(status=200)

    @routes.post("/settings/{id}")
    async def comfy_post_setting(request):
        sid = request.match_info.get("id", "")
        try:
            dev_settings[sid] = await request.json()
        except Exception:
            pass
        return web.Response(status=200)

    @routes.get("/userdata")
    async def comfy_userdata_list(request):
        return web.json_response([])

    @routes.get("/v2/userdata")
    async def comfy_v2_userdata_list(request):
        return web.json_response([])

    @routes.get("/userdata/{file:.*}")
    async def comfy_userdata_get(request):
        key = request.match_info.get("file", "")
        if key in dev_userdata:
            return web.Response(body=dev_userdata[key], content_type="application/json")
        if key.endswith("user.css"):
            return web.Response(text="", content_type="text/css")
        if key.endswith("comfy.templates.json"):
            return web.json_response([])
        if key.endswith(".index.json"):
            return web.json_response({"favorites": []})
        return web.Response(status=404)

    @routes.get("/user.css")
    async def comfy_user_css(request):
        return web.Response(text="", content_type="text/css")

    @routes.get("/experiment/models")
    async def comfy_experiment_models(request):
        return web.json_response([])

    @routes.get("/internal/logs/raw")
    async def comfy_internal_logs_raw(request):
        return web.json_response({"entries": [], "size": {"cols": 120, "rows": 40}})

    @routes.get("/templates/{tail:.*}")
    async def comfy_templates_stub(request):
        tail = request.match_info.get("tail", "")
        if tail.startswith("index") and tail.endswith(".json"):
            return web.json_response([])
        return web.json_response({})

    @routes.post("/userdata/{file:.*}")
    async def comfy_userdata_post(request):
        key = request.match_info.get("file", "")
        dev_userdata[key] = await request.read()
        return web.Response(status=200)

    @routes.get("/embeddings")
    async def comfy_embeddings(request):
        return web.json_response([])

    @routes.get("/models")
    async def comfy_models(request):
        return web.json_response(["LLM", "checkpoints", "loras"])

    @routes.get("/models/{folder}")
    async def comfy_models_folder(request):
        return web.json_response([])

    @routes.get("/workflow_templates")
    async def comfy_workflow_templates(request):
        return web.json_response({})

    @routes.get("/i18n")
    async def comfy_i18n(request):
        return web.json_response({})

    @routes.get("/global_subgraphs")
    async def comfy_global_subgraphs(request):
        return web.json_response({})

    @routes.get("/queue")
    async def comfy_queue(request):
        return web.json_response({
            "queue_running": list(queue_running_rows),
            "queue_pending": list(queue_pending_rows),
        })

    @routes.post("/queue")
    async def comfy_queue_post(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            body = {}
        if isinstance(body, dict):
            if body.get("clear"):
                queue_pending_rows.clear()
            del_ids = body.get("delete")
            if isinstance(del_ids, list):
                kill = {str(x) for x in del_ids}
                queue_pending_rows[:] = [r for r in queue_pending_rows if str(r[1]) not in kill]
        return web.Response(status=200)

    @routes.get("/prompt")
    async def comfy_get_prompt(request):
        return web.json_response({
            "exec_info": {"queue_remaining": len(queue_running_rows) + len(queue_pending_rows)}
        })

    @routes.get("/history")
    async def comfy_history(request):
        max_items = int(request.query.get("max_items", "0") or 0)
        if max_items > 0 and len(prompt_history) > max_items:
            keys = list(prompt_history.keys())[-max_items:]
            return web.json_response({k: prompt_history[k] for k in keys})
        return web.json_response(prompt_history)

    @routes.get("/history/{prompt_id}")
    async def comfy_history_one(request):
        pid = request.match_info.get("prompt_id", "")
        return web.json_response({pid: prompt_history[pid]} if pid in prompt_history else {})

    @routes.post("/history")
    async def comfy_history_post(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        try:
            body = await request.json()
        except Exception:
            body = {}
        if isinstance(body, dict) and isinstance(body.get("delete"), list):
            for pid in body["delete"]:
                prompt_history.pop(str(pid), None)
        else:
            prompt_history.clear()
        return web.Response(status=200)

    @routes.get("/api/jobs")
    async def comfy_jobs(request):
        limit = int(request.query.get("limit", "20"))
        offset = int(request.query.get("offset", "0"))
        return web.json_response({
            "jobs": [],
            "pagination": {"offset": offset, "limit": limit, "total": 0, "has_more": False},
        })

    @routes.post("/free")
    async def comfy_free(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        lc.unload_all(include_comfy=False)
        return web.Response(status=200)

    @routes.post("/interrupt")
    async def comfy_interrupt(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        interrupt_flag["requested"] = True
        return web.Response(status=200)

    @routes.get("/view")
    async def comfy_view(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        fname = Path(request.query.get("filename", "demo_ref.png")).name
        qtype = str(request.query.get("type", "input") or "input").strip().lower()
        sub = str(request.query.get("subfolder", "") or "").strip().replace("\\", "/")
        if ".." in Path(sub).parts:
            return web.json_response({"ok": False, "error": "Invalid subfolder"}, status=400)
        if qtype == "output":
            out_base = dev_outputs_dir.resolve()
            cand = ((out_base / sub / fname) if sub else (out_base / fname)).resolve()
            try:
                cand.relative_to(out_base)
            except ValueError:
                return web.json_response({"ok": False, "error": "Invalid output path"}, status=403)
            if cand.is_file():
                return web.FileResponse(str(cand))
        p = _resolve_input_image(fname)
        if p is None:
            return web.json_response({"ok": False, "error": "Invalid or missing image filename"}, status=404)
        return web.FileResponse(str(p))

    @routes.post("/upload/image")
    async def comfy_upload_image(request):
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        reader = await request.multipart()
        field = await reader.next()
        if field is None:
            return web.json_response({"error": "No file"}, status=400)
        fname = Path(field.filename or f"upload_{uuid.uuid4().hex[:6]}.png").name
        if Path(fname).suffix.lower() not in _IMG_EXTS:
            return web.json_response({"error": "Unsupported image extension"}, status=400)
        data = await field.read(decode=False)
        (dev_uploads_dir / fname).write_bytes(data)
        return web.json_response({"name": fname, "subfolder": "", "type": "input"})

    @routes.post("/prompt")
    async def comfy_execute_prompt(request):
        """Actually executes XCN_EveryPrompt nodes in the submitted ComfyUI graph and updates preview nodes!"""
        denied = _deny_non_local_dev(request)
        if denied is not None:
            return denied
        body = await request.json()
        graph = body.get("prompt") or {}
        extra_data = body.get("extra_data") if isinstance(body.get("extra_data"), dict) else {}
        extra_pnginfo = extra_data.get("extra_pnginfo") if isinstance(extra_data.get("extra_pnginfo"), dict) else {}
        prompt_id = uuid.uuid4().hex
        prompt_counter["n"] += 1
        prompt_num = prompt_counter["n"]
        queue_row = [prompt_num, prompt_id, graph, extra_data, []]

        async def _run_graph():
            interrupt_flag["requested"] = False
            queue_running_rows.append(queue_row)
            await broadcast_comfy(
                "status",
                {"status": {"exec_info": {"queue_remaining": len(queue_running_rows) + len(queue_pending_rows)}}},
            )
            await broadcast_comfy("execution_start", {"prompt_id": prompt_id})
            from xcn_every_prompt.run_lifecycle import get_run_lifecycle_manager

            run_lc = get_run_lifecycle_manager()
            await asyncio.to_thread(
                run_lc.on_execution_start,
                prompt_id,
                prompt_graph=graph,
                pipeline=pipeline,
            )
            node_outputs: Dict[str, Any] = {}
            ui_outputs: Dict[str, Any] = {}
            exec_err_msg = ""

            try:
                # 1) Execute XCN_EveryPrompt nodes in topological dependency order
                xcn_nids = [
                    nid for nid, spec in graph.items()
                    if isinstance(spec, dict) and spec.get("class_type") == "XCN_EveryPrompt"
                ]
                ordered_xcn: List[str] = []
                visited_xcn: Set[str] = set()

                def _visit_xcn(nid: str) -> None:
                    if nid in visited_xcn or nid not in xcn_nids:
                        return
                    visited_xcn.add(nid)
                    spec = graph.get(nid) or {}
                    inps = spec.get("inputs") or {}
                    for dep_key in ("external_text", "image"):
                        ref = inps.get(dep_key)
                        if isinstance(ref, list) and len(ref) == 2:
                            dep_id = str(ref[0])
                            if dep_id in xcn_nids:
                                _visit_xcn(dep_id)
                    ordered_xcn.append(nid)

                for nid in xcn_nids:
                    _visit_xcn(nid)

                for nid in ordered_xcn:
                    if interrupt_flag["requested"]:
                        raise InterruptedError("Execution interrupted by user")
                    spec = graph[nid]
                    await broadcast_comfy("executing", {"node": nid, "prompt_id": prompt_id})
                    inputs = spec.get("inputs") or {}

                    node_inst = XCN_EveryPrompt(pipeline=pipeline)
                    qmode = str(inputs.get("queue_mode", "frozen"))
                    lazy_kwargs: Dict[str, Any] = {
                        "prompt": str(inputs.get("prompt", "")),
                        "engine": str(inputs.get("engine", "direct")),
                        "llm_task": str(inputs.get("llm_task", "auto")),
                        "queue_mode": qmode,
                        "seed": int(inputs.get("seed", 0)),
                        "auto_archive": bool(inputs.get("auto_archive", True)),
                        "composer_state": str(inputs.get("composer_state", "{}")),
                        "_xcn_prompt_graph": graph,
                        "_xcn_extra_pnginfo": extra_pnginfo,
                        "_xcn_unique_id": nid,
                    }
                    if isinstance(inputs.get("image"), list):
                        lazy_kwargs["image"] = None
                    if isinstance(inputs.get("external_text"), list):
                        lazy_kwargs["external_text"] = None
                    needed = node_inst.check_lazy_status(**lazy_kwargs)
                    wired_img = None
                    if "image" in needed and isinstance(inputs.get("image"), list):
                        src_id = str(inputs["image"][0])
                        src_slot = int(inputs["image"][1])
                        if src_id in node_outputs and src_slot < len(node_outputs[src_id]):
                            wired_img = node_outputs[src_id][src_slot]
                        else:
                            src_spec = graph.get(src_id, {})
                            if src_spec.get("class_type") == "LoadImage":
                                img_name = str((src_spec.get("inputs") or {}).get("image") or "demo_ref.png")
                                img_path = _resolve_input_image(img_name)
                                if img_path is not None and img_path.is_file():
                                    from PIL import Image

                                    wired_img = Image.open(img_path).convert("RGB")

                    ext_text_val = None
                    if "external_text" in needed and isinstance(inputs.get("external_text"), list):
                        src_id = str(inputs["external_text"][0])
                        slot_idx = int(inputs["external_text"][1])
                        if src_id in node_outputs and slot_idx < len(node_outputs[src_id]):
                            ext_text_val = str(node_outputs[src_id][slot_idx])

                    exec_out = await asyncio.to_thread(
                        node_inst.execute,
                        prompt=str(inputs.get("prompt", "")),
                        engine=str(inputs.get("engine", "direct")),
                        llm_task=str(inputs.get("llm_task", "auto")),
                        queue_mode=qmode,
                        seed=int(inputs.get("seed", 0)),
                        auto_archive=bool(inputs.get("auto_archive", True)),
                        composer_state=str(inputs.get("composer_state", "{}")),
                        image=wired_img,
                        external_text=ext_text_val,
                        _xcn_prompt_graph=graph,
                        _xcn_extra_pnginfo=extra_pnginfo,
                        _xcn_unique_id=nid,
                    )
                    node_outputs[nid] = exec_out["result"]
                    ui_outputs[nid] = exec_out.get("ui", {})
                    await broadcast_comfy("executed", {"node": nid, "output": exec_out.get("ui", {}), "prompt_id": prompt_id})

                # 2) Execute downstream Preview & XCN_Echo output nodes
                def _resolve_wired_value(inp_ref: Any) -> Any:
                    if isinstance(inp_ref, list) and len(inp_ref) == 2:
                        src_id, slot_idx = str(inp_ref[0]), int(inp_ref[1])
                        if src_id in node_outputs and slot_idx < len(node_outputs[src_id]):
                            return node_outputs[src_id][slot_idx]
                        src_spec = graph.get(src_id, {})
                        if src_spec.get("class_type") == "LoadImage":
                            img_name = str((src_spec.get("inputs") or {}).get("image") or "demo_ref.png")
                            img_path = _resolve_input_image(img_name)
                            if img_path is not None and img_path.is_file():
                                from PIL import Image

                                return Image.open(img_path).convert("RGB")
                        return None
                    return inp_ref

                for nid, spec in graph.items():
                    if not isinstance(spec, dict):
                        continue
                    ctype = spec.get("class_type")
                    if ctype == "XCN_DevPreview":
                        val = _resolve_wired_value((spec.get("inputs") or {}).get("text"))
                        text_val = "" if val is None else str(val)
                        out_payload = {"text": [text_val]}
                        ui_outputs[nid] = out_payload
                        await broadcast_comfy("executed", {"node": nid, "output": out_payload, "prompt_id": prompt_id})
                    elif ctype == "XCN_DevImagePreview":
                        tensor_val = _resolve_wired_value((spec.get("inputs") or {}).get("images"))
                        preview_imgs = []
                        if tensor_val is not None:
                            from xcn_every_prompt.engines.wd14_engine import normalize_to_pil

                            pil_out = normalize_to_pil(tensor_val)
                            fname = f"dev_out_{nid}_{uuid.uuid4().hex[:6]}.png"
                            pil_out.save(dev_outputs_dir / fname, format="PNG")
                            preview_imgs.append({"filename": fname, "subfolder": "", "type": "output"})
                        out_payload = {"images": preview_imgs}
                        ui_outputs[nid] = out_payload
                        await broadcast_comfy("executed", {"node": nid, "output": out_payload, "prompt_id": prompt_id})
                    elif ctype == "XCN_Echo":
                        await broadcast_comfy("executing", {"node": nid, "prompt_id": prompt_id})
                        inps = spec.get("inputs") or {}
                        echo_imgs = _resolve_wired_value(inps.get("images"))
                        echo_vid = _resolve_wired_value(inps.get("video"))
                        echo_cap = _resolve_wired_value(inps.get("caption"))
                        echo_sid_val = _resolve_wired_value(inps.get("session_id"))
                        from xcn_every_prompt.echo import record_echo_message, resolve_echo_session_id

                        target_sid = resolve_echo_session_id(
                            "" if echo_sid_val is None else str(echo_sid_val),
                            prompt_graph=graph,
                            extra_pnginfo=extra_pnginfo,
                            db=db,
                        )
                        echo_res = await asyncio.to_thread(
                            record_echo_message,
                            session_id=target_sid,
                            role_name=str(inps.get("role_name", "工作流回流")),
                            images=echo_imgs,
                            video=echo_vid,
                            caption="" if echo_cap is None else str(echo_cap),
                            output_path=str(inps.get("path", "")),
                            filename=str(inps.get("filename") or inps.get("filename_prefix") or "XCN_Echo"),
                            save_to_output=bool(inps.get("save_to_output", True)),
                            save_metadata_to_output=bool(inps.get("save_metadata_to_output", True)),
                            prompt_graph=graph,
                            extra_pnginfo=extra_pnginfo,
                            node_id=str(nid),
                            prompt_id=prompt_id,
                            target_mode="snapshot",
                            pipeline=pipeline,
                            comfy_output_dir=dev_outputs_dir,
                            emit_event=True,
                        )
                        out_payload: Dict[str, Any] = {
                            "xcn_echo": [{
                                "session_id": echo_res["session_id"],
                                "snapshot_id": echo_res["snapshot"]["id"] if echo_res.get("snapshot") else None,
                                "message_id": echo_res["message"]["id"] if echo_res.get("message") else None,
                                "actor": echo_res["actor"],
                                "count": len(echo_res["attachments"]),
                            }]
                        }
                        if echo_res["ui_images"]:
                            out_payload["images"] = echo_res["ui_images"]
                        if echo_res["ui_videos"]:
                            out_payload["videos"] = echo_res["ui_videos"]
                        ui_outputs[nid] = out_payload
                        await broadcast_comfy("executed", {"node": nid, "output": out_payload, "prompt_id": prompt_id})

                ts_ms = int(time.time() * 1000)
                prompt_history[prompt_id] = {
                    "prompt": [prompt_num, prompt_id, graph, extra_data, list(ui_outputs.keys())],
                    "outputs": ui_outputs,
                    "status": {
                        "status_str": "success",
                        "completed": True,
                        "messages": [["execution_success", {"prompt_id": prompt_id, "timestamp": ts_ms}]],
                    },
                }
                await asyncio.to_thread(
                    run_lc.on_execution_end,
                    prompt_id,
                    status="completed",
                    pipeline=pipeline,
                )
                await broadcast_comfy("executing", {"node": None, "prompt_id": prompt_id})
                await broadcast_comfy("execution_success", {"prompt_id": prompt_id})
            except Exception as exc:
                exec_err_msg = str(exc)
                await asyncio.to_thread(
                    run_lc.on_execution_end,
                    prompt_id,
                    status="interrupted" if isinstance(exc, InterruptedError) else "error",
                    error_message=exec_err_msg,
                    pipeline=pipeline,
                )
                ts_ms = int(time.time() * 1000)
                err_payload: Dict[str, Any] = {
                    "prompt_id": prompt_id,
                    "node_id": "",
                    "node_type": "XCN_EveryPrompt",
                    "exception_message": exec_err_msg,
                    "exception_type": type(exc).__name__,
                    "traceback": [],
                    "timestamp": ts_ms,
                }
                diag = getattr(exc, "diagnostic", None)
                if isinstance(diag, dict):
                    err_payload["diagnostic"] = diag
                prompt_history[prompt_id] = {
                    "prompt": [prompt_num, prompt_id, graph, extra_data, list(ui_outputs.keys())],
                    "outputs": ui_outputs,
                    "status": {
                        "status_str": "error",
                        "completed": False,
                        "messages": [["execution_error", err_payload]],
                    },
                }
                await broadcast_comfy("execution_error", err_payload)
            finally:
                if queue_row in queue_running_rows:
                    queue_running_rows.remove(queue_row)
                await broadcast_comfy(
                    "status",
                    {"status": {"exec_info": {"queue_remaining": len(queue_running_rows) + len(queue_pending_rows)}}},
                )

        asyncio.create_task(_run_graph())
        return web.json_response({"prompt_id": prompt_id, "number": prompt_num, "node_errors": {}})

    # --- Serve Frontend SPA & Extensions with no-store headers ---

    @web.middleware
    async def no_cache_extensions(request, handler):
        resp = await handler(request)
        if request.path.startswith(("/extensions/", "/xcn_every_prompt/", "/xcn_dev/")):
            resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return resp

    app = web.Application(middlewares=[no_cache_extensions], client_max_size=50 * 1024 * 1024)

    # Register every ComfyUI route BOTH bare AND under `/api/*` (matching ComfyUI server.py)
    api_routes = web.RouteTableDef()
    bare_routes = web.RouteTableDef()
    for route in routes:
        if isinstance(route, web.RouteDef):
            bare_routes.route(route.method, route.path)(route.handler, **route.kwargs)
            if not route.path.startswith(("/api/", "/xcn_every_prompt/", "/xcn_dev", "/xcn", "/ws")):
                api_routes.route(route.method, "/api" + route.path)(route.handler, **route.kwargs)

    app.add_routes(bare_routes)
    app.add_routes(api_routes)

    # Serve our real plugin web directory and dev HMR client
    @routes.get("/extensions/xcn-dev-hmr/hmr_client.js")
    async def serve_hmr_client(request):
        return web.FileResponse(str(DEV_DIR / "hmr_client.js"), headers={"Cache-Control": "no-store"})

    app.router.add_get("/extensions/xcn-dev-hmr/hmr_client.js", serve_hmr_client)
    app.router.add_static("/extensions/xcn-every-prompt", str(WEB_DIR), follow_symlinks=True)

    # Serve real ComfyUI 1.43.0 frontend index.html & static assets
    async def serve_index(request):
        return web.FileResponse(str(frontend_static / "index.html"), headers={"Cache-Control": "no-cache"})

    app.router.add_get("/", serve_index)
    app.router.add_static("/", str(frontend_static), follow_symlinks=True)

    # --- Live Frontend File Watcher (CSS Hot-Swap + JS Auto-Reload) ---

    def _snapshot_web_files() -> Dict[str, int]:
        snap: Dict[str, int] = {}
        # Watch compiled plugin assets in web/ (typically 2 files)
        if WEB_DIR.is_dir():
            for p in WEB_DIR.rglob("*"):
                if p.is_file() and p.suffix.lower() in (".css", ".js", ".json"):
                    try:
                        snap[str(p)] = p.stat().st_mtime_ns
                    except OSError:
                        pass
        # Watch only top-level dev client files (never recurse into dev/.venv or dev/.dev_data!)
        for fname in ("hmr_client.js", "showcase_workflow.json"):
            p = DEV_DIR / fname
            if p.is_file():
                try:
                    snap[str(p)] = p.stat().st_mtime_ns
                except OSError:
                    pass
        return snap

    async def web_watcher(app_inst):
        prev = await asyncio.to_thread(_snapshot_web_files)
        while True:
            await asyncio.sleep(0.5)
            cur = await asyncio.to_thread(_snapshot_web_files)
            if cur == prev:
                continue
            changed = [Path(k) for k in cur if cur.get(k) != prev.get(k)]
            prev = cur
            if not changed:
                continue
            if all(p.suffix.lower() == ".css" for p in changed):
                logger.info("[HMR] CSS hot-swap: %s", [p.name for p in changed])
                await broadcast_hmr({"type": "css", "files": [p.name for p in changed], "ts": int(time.time() * 1000)})
            else:
                logger.info("[HMR] Reloading browser for: %s", [p.name for p in changed])
                await broadcast_hmr({"type": "reload", "files": [p.name for p in changed], "ts": int(time.time() * 1000)})

    async def on_startup(app_inst):
        loop_holder["loop"] = asyncio.get_running_loop()
        app_inst["watcher_task"] = asyncio.create_task(web_watcher(app_inst))

    async def on_cleanup(app_inst):
        task = app_inst.get("watcher_task")
        if task:
            task.cancel()
        try:
            lc.unload_all(include_comfy=False, clear_ram=False)
        except Exception:
            pass
        for ws in list(hmr_ws_clients):
            await ws.close()
        for ws in list(comfy_ws_clients):
            await ws.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    logger.info(
        "ComfyUI %s Dev HMR Server ready at http://%s:%s (Standalone WebUI: http://%s:%s/xcn, mode=%s, python=%s, comfy_root=%s)",
        frontend_version,
        args.host,
        args.port,
        args.host,
        args.port,
        "mock" if mock_wd14.mock_enabled else "REAL",
        sys.executable,
        comfy_root_path or "none",
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="XCN Every Prompt — ComfyUI Dev HMR Server (Real Node Execution)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument("--real", action="store_true", help="Run real local/API WD14 & LLM engines (default)")
    parser.add_argument("--mock", action="store_true", help="Use fast offline mock engines instead of real models")
    parser.add_argument("--clean-data", action="store_true", help="Wipe dev/.dev_data before starting")
    parser.add_argument("--use-prod-data", action="store_true", help="Copy plugin data/ into an isolated dev/.dev_data/prod_copy/ snapshot (never writes to production data/)")
    parser.add_argument("--comfy-root", default="", help="Path to ComfyUI root for auto-discovering tags/wildcards/models")
    parser.add_argument("--open", action="store_true", help="Open browser automatically on start")
    parser.add_argument("--no-watch", action="store_true", help="Disable Python file auto-restart supervisor")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker or args.no_watch:
        run_worker(args)
    else:
        run_supervisor(args)


if __name__ == "__main__":
    main()
