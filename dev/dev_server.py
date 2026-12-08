"""Lightweight ComfyUI 1.43.0 Frontend Dev Server with live CSS HMR & Python auto-restart.

Starts in < 0.5s with ZERO PyTorch/CUDA startup overhead by serving the real installed
`comfyui_frontend_package` static assets alongside our real `/xcn_every_prompt/*` routes.

Usage:
    python dev/dev_server.py --port 8199
    python dev/dev_server.py --port 8199 --real        # use real local WD14/GGUF models by default
    python dev/dev_server.py --port 8199 --no-watch    # run single process without py auto-restart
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


def run_supervisor(args: argparse.Namespace) -> None:
    worker_cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--host",
        args.host,
        "--port",
        str(args.port),
    ]
    if args.real:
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

def _locate_comfy_frontend_static() -> Path:
    try:
        import comfyui_frontend_package  # type: ignore

        static_dir = Path(comfyui_frontend_package.__file__).parent / "static"
        if static_dir.is_dir():
            return static_dir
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
            if any(k in sys_low for k in ("ai image prompt assistant", "rewrite and enhance")):
                return "custom"
        return task or "auto"

    def generate(
        self,
        *,
        user_text: str,
        task: str = "brainstorm",
        profile_id: Optional[str] = None,
        profile_override: Optional[Dict[str, Any]] = None,
        image_paths: Optional[List[str]] = None,
        history_messages: Optional[List[Dict[str, str]]] = None,
        custom_system_prompt: str = "",
        seed: Optional[int] = None,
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
            )

        override_path = str((profile_override or {}).get("model_path") or "").strip()
        model_label = Path(override_path).stem if override_path else (profile_id or "default")
        self.lifecycle.acquire("llm", f"mock:{model_label}", free_comfy_vram=False)
        try:
            time.sleep(0.32)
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
            elif effective_task == "zh_to_prompt" or (effective_task == "auto" and any(ord(c) > 127 for c in base)):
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
                    f"[Custom Skill{ctx_hint}] {base or '1girl, solo'}, luminous atmosphere, "
                    "balanced composition, crisp anime illustration details."
                )
            elif ctx_count > 0 and base:
                out = (
                    f"Following your refinement ({base}){ctx_hint}: "
                    "Golden streetlamps and glowing neon reflections illuminate misty evening air, "
                    "framing her silhouette with crisp cinematic rim light and painterly depth."
                )
            else:
                out = (
                    "1girl, solo, silver hair, windswept bangs, starlight hair ornament, cozy rooftop at dusk, "
                    "glowing city skyline, looking back over shoulder, gentle smile, cinematic lighting"
                )
            return {
                "ok": True,
                "text": out,
                "used_vision": has_img,
                "provider": "mock",
                "model": f"mock-{'vlm' if has_img else 'llm'} ({model_label})",
                "task": effective_task,
            }
        finally:
            self.lifecycle.release("llm", unload_slot=True)


def run_worker(args: argparse.Namespace) -> None:
    from aiohttp import web

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("xcn_dev")

    frontend_static = _locate_comfy_frontend_static()

    # Optional ComfyUI root for discovering real tags/wildcards/models (pass --comfy-root or XCN_COMFY_ROOT)
    comfy_root_str = args.comfy_root or os.environ.get("XCN_COMFY_ROOT") or ""
    if comfy_root_str:
        os.environ["XCN_COMFY_ROOT"] = comfy_root_str

    # Always write dev state to isolated dev/.dev_data/ so mock/demo data can never pollute production data/.
    # If --use-prod-data is passed, snapshot production data/ into an isolated copy under dev/.dev_data/prod_copy/.
    if args.use_prod_data:
        import shutil

        dev_data_dir = DEV_DIR / ".dev_data" / "prod_copy"
        prod_src = PLUGIN_ROOT / "data"
        dev_data_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("config.json", "every_prompt.db", "tag_index.db"):
            src_f = prod_src / fname
            dst_f = dev_data_dir / fname
            if src_f.is_file() and not dst_f.exists():
                shutil.copy2(src_f, dst_f)
        logger.info("[XCN Dev] Using isolated snapshot copy of production data at %s (production data/ is never written)", dev_data_dir)
    else:
        dev_data_dir = DEV_DIR / ".dev_data"
        dev_data_dir.mkdir(parents=True, exist_ok=True)
    dev_uploads_dir = DEV_DIR / ".dev_data" / "comfy_input"
    dev_uploads_dir.mkdir(parents=True, exist_ok=True)
    _ensure_demo_ref_image(dev_uploads_dir)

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

    # Initialize isolated singletons pointing to dev_data_dir
    import xcn_every_prompt.config as cfg_mod
    import xcn_every_prompt.database as db_mod
    import xcn_every_prompt.engines.llm_engine as llm_mod
    import xcn_every_prompt.engines.wd14_engine as wd14_mod
    import xcn_every_prompt.lifecycle as lc_mod
    import xcn_every_prompt.pipeline as pipe_mod
    import xcn_every_prompt.tag_dict as tag_mod
    import xcn_every_prompt.wildcards as wc_mod
    from xcn_every_prompt.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, XCN_EveryPrompt
    from xcn_every_prompt.routes import register_routes

    comfy_root_path = Path(comfy_root_str) if comfy_root_str and Path(comfy_root_str).is_dir() else None
    cfg_mgr = cfg_mod.ConfigManager(data_dir=dev_data_dir, comfy_root=comfy_root_path)
    db = db_mod.PromptDatabase(db_path=dev_data_dir / "every_prompt.db")
    lc = lc_mod.ModelLifecycleManager()
    wc = wc_mod.WildcardEngine(config_manager=cfg_mgr, index_dir=dev_data_dir / "cache" / "wildcard_idx")
    td = tag_mod.TagDictionary(config_manager=cfg_mgr, index_db_path=dev_data_dir / "tag_index.db")

    # Warm up tag dictionary index asynchronously so the first keystroke never blocks on cold rebuild
    import threading
    threading.Thread(target=lambda: td.ensure_built(), name="xcn-tag-warmup", daemon=True).start()

    real_wd14 = wd14_mod.WD14TaggerEngine(config_manager=cfg_mgr, lifecycle=lc)
    real_llm = llm_mod.LLMEngine(config_manager=cfg_mgr, lifecycle=lc)
    mock_wd14 = DevMockWD14(real_wd14, lc)
    mock_llm = DevMockLLM(real_llm, lc)
    mock_wd14.mock_enabled = not args.real
    mock_llm.mock_enabled = not args.real

    attachments = pipe_mod.AttachmentStore(dev_data_dir / "attachments")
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

    # Register ALL real `/xcn_every_prompt/*` endpoints with dev-only input dir explicitly injected!
    register_routes(extra_comfy_input_dirs=[dev_uploads_dir])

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
        return web.json_response({
            "ok": True,
            "mock": mock_wd14.mock_enabled,
            "frontend_version": "1.43.0",
            "data_dir": str(dev_data_dir),
            "comfy_root": str(comfy_root_path) if comfy_root_path else "",
        })

    @routes.post("/xcn_dev/mode")
    async def dev_set_mode(request):
        body = await request.json()
        mock_flag = bool(body.get("mock", True))
        mock_wd14.mock_enabled = mock_flag
        mock_llm.mock_enabled = mock_flag
        return web.json_response({"ok": True, "mock": mock_flag})

    @routes.post("/xcn_dev/seed_demo")
    async def dev_seed_demo(request):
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

        sample_imgs = sorted([p.name for p in dev_uploads_dir.iterdir() if p.is_file()]) or ["demo_ref.png"]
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
            "description": "Dev Mock LoadImage node for testing lazy image input wiring",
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

        return {
            "XCN_EveryPrompt": xcn_info,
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
        return web.json_response({
            "system": {
                "os": "nt",
                "ram_total": 34359738368,
                "ram_free": 17179869184,
                "comfyui_version": "0.42.0-dev-hmr",
                "required_frontend_version": "1.43.0",
                "python_version": sys.version,
                "pytorch_version": "dev-mock",
                "embedded_python": False,
                "argv": ["dev_server.py"],
            },
            "devices": [
                {
                    "name": "Dev HMR Sandbox GPU",
                    "type": "cuda",
                    "index": 0,
                    "vram_total": 17094934528,
                    "vram_free": 15900000000,
                    "torch_vram_total": 0,
                    "torch_vram_free": 0,
                }
            ],
        })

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
        return web.json_response({"queue_running": [], "queue_pending": []})

    @routes.post("/queue")
    async def comfy_queue_post(request):
        return web.Response(status=200)

    @routes.get("/prompt")
    async def comfy_get_prompt(request):
        return web.json_response({"exec_info": {"queue_remaining": 0}})

    @routes.get("/history")
    async def comfy_history(request):
        return web.json_response(prompt_history)

    @routes.get("/history/{prompt_id}")
    async def comfy_history_one(request):
        pid = request.match_info.get("prompt_id", "")
        return web.json_response({pid: prompt_history[pid]} if pid in prompt_history else {})

    @routes.post("/history")
    async def comfy_history_post(request):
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
        lc.unload_all(include_comfy=False)
        return web.Response(status=200)

    @routes.post("/interrupt")
    async def comfy_interrupt(request):
        return web.Response(status=200)

    @routes.get("/view")
    async def comfy_view(request):
        fname = Path(request.query.get("filename", "demo_ref.png")).name
        p = dev_uploads_dir / fname
        if not p.is_file():
            p = _ensure_demo_ref_image(dev_uploads_dir)
        return web.FileResponse(str(p))

    @routes.post("/upload/image")
    async def comfy_upload_image(request):
        reader = await request.multipart()
        field = await reader.next()
        if field is None:
            return web.json_response({"error": "No file"}, status=400)
        fname = Path(field.filename or f"upload_{uuid.uuid4().hex[:6]}.png").name
        data = await field.read(decode=False)
        (dev_uploads_dir / fname).write_bytes(data)
        return web.json_response({"name": fname, "subfolder": "", "type": "input"})

    @routes.post("/prompt")
    async def comfy_execute_prompt(request):
        """Actually executes XCN_EveryPrompt nodes in the submitted ComfyUI graph and updates preview nodes!"""
        body = await request.json()
        graph = body.get("prompt") or {}
        prompt_id = uuid.uuid4().hex

        async def _run_graph():
            await broadcast_comfy("execution_start", {"prompt_id": prompt_id})
            node_outputs: Dict[str, Any] = {}
            ui_outputs: Dict[str, Any] = {}

            # 1) Execute XCN_EveryPrompt nodes first
            for nid, spec in graph.items():
                if not isinstance(spec, dict) or spec.get("class_type") != "XCN_EveryPrompt":
                    continue
                await broadcast_comfy("executing", {"node": nid, "prompt_id": prompt_id})
                inputs = spec.get("inputs") or {}

                # Resolve optional wired LoadImage only if lazy check asks for it!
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
                    src_spec = graph.get(src_id, {})
                    if src_spec.get("class_type") == "LoadImage":
                        img_name = str((src_spec.get("inputs") or {}).get("image") or "demo_ref.png")
                        img_path = dev_uploads_dir / Path(img_name).name
                        if img_path.is_file():
                            from PIL import Image

                            wired_img = Image.open(img_path).convert("RGB")

                ext_text_val = None
                if "external_text" in needed and isinstance(inputs.get("external_text"), list):
                    src_id = str(inputs["external_text"][0])
                    slot_idx = int(inputs["external_text"][1])
                    if src_id in node_outputs and slot_idx < len(node_outputs[src_id]):
                        ext_text_val = str(node_outputs[src_id][slot_idx])

                try:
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
                        _xcn_unique_id=nid,
                    )
                    node_outputs[nid] = exec_out["result"]
                    ui_outputs[nid] = exec_out.get("ui", {})
                    await broadcast_comfy("executed", {"node": nid, "output": exec_out.get("ui", {}), "prompt_id": prompt_id})
                except Exception as exc:
                    err_payload: Dict[str, Any] = {
                        "prompt_id": prompt_id,
                        "node_id": nid,
                        "node_type": "XCN_EveryPrompt",
                        "exception_message": str(exc),
                        "exception_type": type(exc).__name__,
                        "traceback": [],
                    }
                    diag = getattr(exc, "diagnostic", None)
                    if isinstance(diag, dict):
                        err_payload["diagnostic"] = diag
                    await broadcast_comfy("execution_error", err_payload)
                    return

            # 2) Forward string outputs to XCN_DevPreview and image outputs to XCN_DevImagePreview
            for nid, spec in graph.items():
                if not isinstance(spec, dict):
                    continue
                ctype = spec.get("class_type")
                if ctype == "XCN_DevPreview":
                    inp_ref = (spec.get("inputs") or {}).get("text")
                    text_val = ""
                    if isinstance(inp_ref, list) and len(inp_ref) == 2:
                        src_id, slot_idx = str(inp_ref[0]), int(inp_ref[1])
                        if src_id in node_outputs and slot_idx < len(node_outputs[src_id]):
                            text_val = str(node_outputs[src_id][slot_idx])
                    elif isinstance(inp_ref, str):
                        text_val = inp_ref
                    out_payload = {"text": [text_val]}
                    ui_outputs[nid] = out_payload
                    await broadcast_comfy("executed", {"node": nid, "output": out_payload, "prompt_id": prompt_id})
                elif ctype == "XCN_DevImagePreview":
                    inp_ref = (spec.get("inputs") or {}).get("images")
                    preview_imgs = []
                    if isinstance(inp_ref, list) and len(inp_ref) == 2:
                        src_id, slot_idx = str(inp_ref[0]), int(inp_ref[1])
                        if src_id in node_outputs and slot_idx < len(node_outputs[src_id]):
                            tensor_val = node_outputs[src_id][slot_idx]
                            if tensor_val is not None:
                                from xcn_every_prompt.engines.wd14_engine import normalize_to_pil

                                pil_out = normalize_to_pil(tensor_val)
                                fname = f"dev_out_{nid}_{uuid.uuid4().hex[:6]}.png"
                                pil_out.save(dev_uploads_dir / fname, format="PNG")
                                preview_imgs.append({"filename": fname, "subfolder": "", "type": "input"})
                    out_payload = {"images": preview_imgs}
                    ui_outputs[nid] = out_payload
                    await broadcast_comfy("executed", {"node": nid, "output": out_payload, "prompt_id": prompt_id})

            prompt_history[prompt_id] = {"outputs": ui_outputs, "status": {"status_str": "success", "completed": True}}
            await broadcast_comfy("executing", {"node": None, "prompt_id": prompt_id})
            await broadcast_comfy("execution_success", {"prompt_id": prompt_id})

        asyncio.create_task(_run_graph())
        return web.json_response({"prompt_id": prompt_id, "number": len(prompt_history) + 1, "node_errors": {}})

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
            if not route.path.startswith(("/api/", "/xcn_every_prompt/", "/xcn_dev", "/ws")):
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
        for ws in list(hmr_ws_clients):
            await ws.close()
        for ws in list(comfy_ws_clients):
            await ws.close()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    logger.info(
        "ComfyUI 1.43.0 Dev HMR Sandbox ready at http://%s:%s (mock=%s, comfy_root=%s)",
        args.host,
        args.port,
        mock_wd14.mock_enabled,
        comfy_root_path or "none",
    )
    web.run_app(app, host=args.host, port=args.port, print=None)


def main() -> None:
    parser = argparse.ArgumentParser(description="XCN Every Prompt — ComfyUI 1.43.0 Dev HMR Server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8199)
    parser.add_argument("--real", action="store_true", help="Default to real local WD14/LLM models instead of fast mocks")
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
