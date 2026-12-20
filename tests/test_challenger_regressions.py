"""Gate 2 Challenger regression tests covering Python/TS differential assembly,
Jinja2 token escaping/parsing, CSS/bundle integrity, and concurrent SQLite mutations.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

from xcn_every_prompt.config import ConfigManager
from xcn_every_prompt.database import PromptDatabase
from xcn_every_prompt.pipeline import AttachmentStore, PromptPipeline, compute_port_determinism
from xcn_every_prompt.processors import list_active_processors
from xcn_every_prompt.template_engine import prepare_q_payload
from xcn_every_prompt.wildcards import WildcardEngine

# Preserve a mapped checkout path so esbuild can resolve entries without
# traversing unrelated ancestors of the physical directory on Windows.
REPO_ROOT = Path(__file__).absolute().parent.parent
FRONTEND_DIR = REPO_ROOT / "frontend"


def _esbuild_bin() -> Path | None:
    for candidate in (
        FRONTEND_DIR / "node_modules" / ".bin" / "esbuild.cmd",
        FRONTEND_DIR / "node_modules" / ".bin" / "esbuild",
    ):
        if candidate.is_file():
            return candidate
    return None


def _bundle_ts(tmp_path: Path, rel_entry: str, out_name: str) -> Path:
    esbuild = _esbuild_bin()
    node = shutil.which("node")
    if esbuild is None or node is None:
        pytest.skip("Node or frontend esbuild binary unavailable for TS differential test")
    out_file = tmp_path / out_name
    subprocess.run(
        [
            str(esbuild),
            str(REPO_ROOT / rel_entry),
            "--bundle",
            "--format=cjs",
            "--platform=node",
            f"--outfile={out_file}",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return out_file


def _run_node(bundle_path: Path, script_body: str, payload: dict) -> dict:
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node unavailable for TS differential test")
    script = (
        f"const mod = require({json.dumps(str(bundle_path))});\n"
        "const payload = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
        f"{script_body}\n"
    )
    res = subprocess.run(
        [node, "-e", script],
        input=json.dumps(payload),
        text=True,
        capture_output=True,
        check=True,
    )
    return json.loads(res.stdout)


def _make_pipe(tmp_path: Path):
    cfg = ConfigManager(data_dir=tmp_path / "data")
    cfg.update({"paths": {"auto_discover_comfy_assets": False}})
    db = PromptDatabase(tmp_path / "data" / "every_prompt.db")
    wc = WildcardEngine(config_manager=cfg, index_dir=tmp_path / "idx")
    pipe = PromptPipeline(
        config_manager=cfg,
        db=db,
        wildcards=wc,
        attachments=AttachmentStore(tmp_path / "att"),
    )
    return cfg, db, wc, pipe


# ---------------------------------------------------------------------------
# 1. Differential Python vs TypeScript Output Assembly Concatenation
# ---------------------------------------------------------------------------


def test_output_assembly_ts_vs_python_empty_content_fallback_parity(tmp_path):
    """When assembly_items contains an external item with empty external_text,
    TS previewAssembledOutput and Python assemble_session_output must agree."""
    asm_cjs = _bundle_ts(tmp_path, "frontend/src/lib/assembly.ts", "assembly.cjs")
    _, db, _, pipe = _make_pipe(tmp_path)

    sid = "diff_empty_ext"
    pipe.execute_chat_turn(session_id=sid, engine="direct", text="latest_turn_text")
    turns = db.list_turns(sid)

    items = [
        {"id": "ext_1", "type": "external", "label": "外部输入"},
        {"id": "sep_1", "type": "separator", "sep_kind": "comma"},
    ]
    db.update_session(sid, {"assembly_items": items})
    py_out = pipe.assemble_session_output(sid, draft_prompt="my_draft", external_text="")["prompt"]

    ts_res = _run_node(
        asm_cjs,
        """
        const out = mod.previewAssembledOutput(payload.items, {
          turns: payload.turns,
          externalText: "",
          joinMode: "newline",
          draftPrompt: "my_draft",
        });
        console.log(JSON.stringify({ out }));
        """,
        {"items": items, "turns": turns},
    )
    assert ts_res["out"] == py_out


def test_output_assembly_ts_vs_python_multiple_seps_after_empty_slot(tmp_path):
    """[turn1, sepA, empty_ext, sepB, sepC, turn2] must produce identical output in Python and TS."""
    asm_cjs = _bundle_ts(tmp_path, "frontend/src/lib/assembly.ts", "assembly.cjs")
    _, db, _, pipe = _make_pipe(tmp_path)

    sid = "diff_multi_sep_empty"
    t1 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="1girl, solo")["turn"]
    t2 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="blue hair")["turn"]
    turns = db.list_turns(sid)

    items = [
        {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
        {"id": "sepA", "type": "separator", "sep_kind": "comma"},
        {"id": "ext_empty", "type": "external", "label": "Ext"},
        {"id": "sepB", "type": "separator", "sep_kind": "newline"},
        {"id": "sepC", "type": "separator", "sep_kind": "newline"},
        {"id": f"turn_{t2['id']}", "type": "turn", "turn_id": t2["id"]},
    ]
    db.update_session(sid, {"assembly_items": items})
    py_out = pipe.assemble_session_output(sid, external_text="")["prompt"]

    ts_res = _run_node(
        asm_cjs,
        """
        const out = mod.previewAssembledOutput(payload.items, {
          turns: payload.turns,
          externalText: "",
          joinMode: "newline",
        });
        console.log(JSON.stringify({ out }));
        """,
        {"items": items, "turns": turns},
    )
    assert ts_res["out"] == py_out


def test_output_assembly_ts_vs_python_trailing_space_before_comma(tmp_path):
    """Content ending with ' ,' before a ', ' separator must not leave a stray space before the comma in TS."""
    asm_cjs = _bundle_ts(tmp_path, "frontend/src/lib/assembly.ts", "assembly.cjs")
    _, db, _, pipe = _make_pipe(tmp_path)

    sid = "diff_space_comma"
    t1 = pipe.execute_chat_turn(session_id=sid, engine="direct", text="1girl, solo")["turn"]
    turns = db.list_turns(sid)

    items = [
        {"id": "txt_1", "type": "text", "label": "T", "content": "foo ,"},
        {"id": "sep_1", "type": "separator", "sep_kind": "comma"},
        {"id": f"turn_{t1['id']}", "type": "turn", "turn_id": t1["id"]},
    ]
    db.update_session(sid, {"assembly_items": items})
    py_out = pipe.assemble_session_output(sid)["prompt"]
    assert py_out == "foo, 1girl, solo"

    ts_res = _run_node(
        asm_cjs,
        """
        const out = mod.previewAssembledOutput(payload.items, {
          turns: payload.turns,
          externalText: "",
          joinMode: "newline",
        });
        console.log(JSON.stringify({ out }));
        """,
        {"items": items, "turns": turns},
    )
    assert ts_res["out"] == py_out


def test_normalize_assembly_items_rejects_whitespace_only_ids():
    """Whitespace-only IDs on text/external assembly items must be replaced with generated non-empty IDs."""
    norm = PromptDatabase._normalize_assembly_items([
        {"id": "   ", "type": "text", "label": "A", "content": "hello"},
        {"id": "   ", "type": "external", "label": "E"},
        {"id": "   ", "type": "separator", "sep_kind": "comma"},
    ])
    assert len(norm) == 3
    assert all(isinstance(item["id"], str) and item["id"].strip() != "" for item in norm)
    assert len({item["id"] for item in norm}) == 3


# ---------------------------------------------------------------------------
# 2. Jinja2 Escaping & Parser Differential
# ---------------------------------------------------------------------------


def test_jinja_tokens_unescape_backslash_sequence_roundtrip(tmp_path):
    """Literal backslash+n (e.g. 'foo\\nbar') must survive buildTagToken -> parseJinjaTokens intact."""
    jt_cjs = _bundle_ts(tmp_path, "frontend/src/lib/jinja-tokens.ts", "jinja_tokens.cjs")
    _, db, wc, _ = _make_pipe(tmp_path)

    raw_name = r"foo\nbar"
    res = _run_node(
        jt_cjs,
        """
        const built = mod.buildTagToken(payload.rawName, false);
        const parsed = mod.parseJinjaTokens(built);
        console.log(JSON.stringify({ built, parsed }));
        """,
        {"rawName": raw_name},
    )
    # Python Jinja2 must parse it cleanly without error
    q_res = prepare_q_payload(res["built"], wildcards=wc, db=db)
    assert q_res["rendered_text"] == raw_name
    assert len(res["parsed"]) == 1
    assert res["parsed"][0]["arg"] == raw_name


def test_jinja_tokens_parse_ignores_braces_inside_string_literals(tmp_path):
    """parseJinjaTokens must not split a {{ ... }} expression on '}}' inside a Jinja string literal."""
    jt_cjs = _bundle_ts(tmp_path, "frontend/src/lib/jinja-tokens.ts", "jinja_tokens.cjs")
    _, db, wc, _ = _make_pipe(tmp_path)

    prompt = "1girl, {{ 'a' ~ '}}' ~ 'b' }}, solo"
    assert prepare_q_payload(prompt, wildcards=wc, db=db)["rendered_text"] == "1girl, a}}b, solo"

    res = _run_node(
        jt_cjs,
        """
        const parsed = mod.parseJinjaTokens(payload.prompt);
        const afterRemove = parsed.length ? mod.removeJinjaToken(payload.prompt, parsed[0]) : payload.prompt;
        console.log(JSON.stringify({ parsed, afterRemove }));
        """,
        {"prompt": prompt},
    )
    assert len(res["parsed"]) == 1
    assert res["parsed"][0]["raw"] == "{{ 'a' ~ '}}' ~ 'b' }}"
    assert "{{" not in res["afterRemove"] and "}}" not in res["afterRemove"]


def test_detect_jinja_context_escaped_quote_in_arg(tmp_path):
    """detectJinjaContext inside {{ wc('jeanne_d\\'arc must remain in wc_arg mode."""
    jt_cjs = _bundle_ts(tmp_path, "frontend/src/lib/jinja-tokens.ts", "jinja_tokens.cjs")
    res = _run_node(
        jt_cjs,
        """
        const ctx = mod.detectJinjaContext(payload.beforeCaret);
        console.log(JSON.stringify({ ctx }));
        """,
        {"beforeCaret": r"{{ wc('jeanne_d\'arc"},
    )
    assert res["ctx"] is not None
    assert res["ctx"]["mode"] == "wc_arg"


# ---------------------------------------------------------------------------
# 3. CSS Scope & Bundle Integrity
# ---------------------------------------------------------------------------


def test_web_bundle_and_css_scope_integrity():
    js_path = REPO_ROOT / "web" / "xcn_every_prompt.js"
    css_path = REPO_ROOT / "web" / "css" / "studio.css"
    assert js_path.is_file()
    assert css_path.is_file()

    # Single top-level JS file in web/ and no legacy web/js/
    assert [p.name for p in (REPO_ROOT / "web").glob("*.js")] == ["xcn_every_prompt.js"]
    assert not (REPO_ROOT / "web" / "js").exists()

    js = js_path.read_text(encoding="utf-8")
    assert "../../scripts/app.js" in js
    assert "process.env" not in js

    css = css_path.read_text(encoding="utf-8")
    # No bare body/html/button/input selectors outside .xcn-scope
    assert not re.search(r"(?:^|[},;\s])(?:body|html)\b[^{};]*\{", css)
    for token_name in ("--background:", "--foreground:", "--border:", "--desk-canvas:", "--desk-ink:"):
        idx = css.find(token_name)
        assert idx != -1
        # Must live inside .xcn-scope block rather than :root
        prefix = css[max(0, idx - 1200) : idx]
        assert ".xcn-scope" in prefix


# ---------------------------------------------------------------------------
# 4. Concurrent SQLite Session / Assembly Mutation
# ---------------------------------------------------------------------------


def test_concurrent_sqlite_assembly_separator_mutations(tmp_path):
    _, db, _, pipe = _make_pipe(tmp_path)
    sid = "concurrent_sep_sess"
    t_ids = [
        pipe.execute_chat_turn(session_id=sid, engine="direct", text=f"tag_{i}")["turn"]["id"]
        for i in range(4)
    ]

    errors = []
    barrier = threading.Barrier(6)

    def worker(wid: int):
        try:
            barrier.wait(timeout=5)
            for step in range(20):
                if wid % 3 == 0:
                    items = [
                        {"id": f"turn_{t_ids[0]}", "type": "turn", "turn_id": t_ids[0]},
                        {"id": f"sep_{wid}_{step}_a", "type": "separator", "sep_kind": "comma"},
                        {"id": f"turn_{t_ids[1]}", "type": "turn", "turn_id": t_ids[1]},
                        {"id": f"sep_{wid}_{step}_b", "type": "separator", "sep_kind": "newline"},
                        {"id": f"turn_{t_ids[2]}", "type": "turn", "turn_id": t_ids[2]},
                    ]
                    sess = db.update_session(sid, {"assembly_items": items})
                    seps = [i for i in sess["assembly_items"] if i["type"] == "separator"]
                    if len(seps) < 2:
                        errors.append(f"Lost separators in update_session: {sess['assembly_items']}")
                elif wid % 3 == 1:
                    db.reorder_pins(sid, [t_ids[2], t_ids[0], t_ids[1]])
                else:
                    asm = pipe.assemble_session_output(sid)
                    if ",," in asm["prompt"]:
                        errors.append(f"Double comma leaked: {asm['prompt']!r}")
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert errors == []


# ---------------------------------------------------------------------------
# 5. M1-M3 Parity: {{ msg(seq) }}, computePortDeterminism, and @ vs / Separation
# ---------------------------------------------------------------------------


def test_jinja_tokens_msg_seq_build_and_parse_parity(tmp_path):
    """buildMsgToken(seq) and parseJinjaTokens in TS must roundtrip {{ msg(seq) }} and align with Python render_template."""
    jt_cjs = _bundle_ts(tmp_path, "frontend/src/lib/jinja-tokens.ts", "jinja_tokens_msg.cjs")
    _, db, _, pipe = _make_pipe(tmp_path)

    sid = "diff_msg_seq"
    res_fan = pipe.execute_chat_messages(
        session_id=sid,
        engines=["fn:tag_cleanup", "fn:extract_tags"],
        text="1girl, censored, solo",
    )
    # Atomic seqs: #1=user, #2=fn:tag_cleanup, #3=fn:extract_tags
    # Folded turns: #1=(user, fn:tag_cleanup), #2=(fn:extract_tags)
    ts_res = _run_node(
        jt_cjs,
        """
        const built = mod.buildMsgToken(3);
        const turnBuilt = mod.buildTurnToken(2);
        const combined = built + ", " + turnBuilt;
        const parsed = mod.parseJinjaTokens(combined);
        console.log(JSON.stringify({ built, turnBuilt, parsed }));
        """,
        {},
    )
    assert ts_res["built"] == "{{ msg(3) }}"
    assert ts_res["turnBuilt"] == "{{ turn(2) }}"
    assert len(ts_res["parsed"]) == 2
    assert ts_res["parsed"][0]["kind"] == "msg"
    assert ts_res["parsed"][0]["arg"] == "3"
    assert ts_res["parsed"][1]["kind"] == "turn"
    assert ts_res["parsed"][1]["arg"] == "2"

    rendered_msg = pipe.render_template(ts_res["built"], session_id=sid)
    rendered_turn = pipe.render_template(ts_res["turnBuilt"], session_id=sid)
    assert rendered_msg == res_fan["agent_messages"][1]["text"]
    assert rendered_turn == res_fan["agent_messages"][1]["text"]


def test_compute_port_determinism_ts_vs_python_parity(tmp_path):
    """TS computePortDeterminism (assembly.ts) and Python compute_port_determinism (pipeline.py) must match identically."""
    asm_cjs = _bundle_ts(tmp_path, "frontend/src/lib/assembly.ts", "assembly_det.cjs")
    _, db, _, pipe = _make_pipe(tmp_path)

    sid = "diff_det_parity"
    r1 = pipe.execute_chat_messages(session_id=sid, engine="direct", text="alpha")
    m1 = r1["user_message"]
    r2 = pipe.execute_chat_messages(session_id=sid, engine="fn:tag_cleanup", text="beta, censored")
    m2_user = r2["user_message"]
    m2_agent = r2["agent_messages"][0]
    m_mcp = db.add_message(
        session_id=sid,
        kind="agent",
        actor={"id": "mcp:ext", "name": "ExtAI", "origin": "external", "protocol": "MCP"},
        text="external locked",
        locked=True,
        meta={"replayable": False},
    )

    # Unlock m1 and m2_user (leaving m2_agent locked, m_mcp unreplayable)
    db.update_message(m1["id"], {"locked": False})
    db.update_message(m2_user["id"], {"locked": False})

    messages = db.list_messages(sid)
    turns = db.list_turns(sid)

    outputs = [
        {"id": "out_fixed_mcp", "name": "mcp_fixed", "kind": "string", "items": [{"id": f"msg_{m_mcp['id']}", "type": "message", "message_id": m_mcp["id"]}]},
        {"id": "out_wired_str", "name": "wired_str", "kind": "string", "items": [{"id": "ext_1", "type": "external", "label": "ext"}]},
        {"id": "out_replay_pair", "name": "pair_turn", "kind": "string", "items": [{"id": f"turn_{m2_agent['id']}", "type": "turn", "turn_id": m2_agent["id"]}]},
        {"id": "out_replay_msg_tpl", "name": "msg_tpl", "kind": "string", "items": [{"id": "txt_1", "type": "text", "label": "ref", "content": "{{ msg(1) }}, {{ external }}"}]},
        {"id": "out_img_wired", "name": "img_wired", "kind": "image", "source": "wired", "filename": ""},
        {"id": "out_img_fixed", "name": "img_fixed", "kind": "image", "source": "unbound", "filename": ""},
    ]

    py_det = compute_port_determinism(outputs, messages, turns=turns)
    ts_res = _run_node(
        asm_cjs,
        """
        const det = mod.computePortDeterminism(payload.outputs, payload.messages, payload.turns);
        console.log(JSON.stringify({ det }));
        """,
        {"outputs": outputs, "messages": messages, "turns": turns},
    )
    assert ts_res["det"] == py_det


def test_processor_catalog_active_mention_and_bundle_event_markers(tmp_path):
    """getActiveProcessorsForMention must include fn:* & active roles, exclude passive roles, and bundle must contain live sync markers."""
    cat_cjs = _bundle_ts(tmp_path, "frontend/src/lib/processor-catalog.ts", "proc_catalog.cjs")
    cfg, _, _, _ = _make_pipe(tmp_path)
    backend_procs = list_active_processors(cfg)
    backend_procs_with_passive = [
        *backend_procs,
        {
            "id": "mcp:antigravity",
            "display_name": "Antigravity",
            "badge_protocol": "MCP",
            "text_input": "optional",
            "image_input": "optional",
            "image_cardinality": "merge_all",
            "context_policy": "optional",
            "invocation": "passive",
            "replayable": False,
            "output_modalities": ["text", "image"],
        },
    ]

    ts_res = _run_node(
        cat_cjs,
        """
        const active = mod.getActiveProcessorsForMention({
          profiles: payload.profiles,
          processors: payload.processors,
        });
        console.log(JSON.stringify({ ids: active.map(a => a.value), active }));
        """,
        {"profiles": cfg.get()["llm"]["profiles"], "processors": backend_procs_with_passive},
    )
    assert "direct" in ts_res["ids"]
    assert ts_res["ids"][0] == "direct"
    assert "fn:tag_cleanup" in ts_res["ids"]
    assert "fn:extract_tags" in ts_res["ids"]
    assert "mcp:antigravity" not in ts_res["ids"]
    assert all(item["invocation"] == "active" for item in ts_res["active"])

    # Discovered models must NEVER appear in the session dropdown unless explicitly added as roles
    strict_res = _run_node(
        cat_cjs,
        """
        const discoveredOnly = mod.buildProcessorCatalog({
          profiles: [],
          taggerRoles: [],
          llmModels: [{ name: "Qwen3-8B-Q8_0.gguf", path: "/models/Qwen3-8B-Q8_0.gguf", format: "gguf", size_gb: 8.5 }],
          taggerModels: [{ name: "wd-eva02.onnx", backend: "onnx", size_mb: 350 }],
          processors: [
            { id: "direct", display_name: "直接发言", badge_protocol: "LOCAL", text_input: "optional", image_input: "optional", image_cardinality: "merge_all", context_policy: "single_turn", invocation: "active", replayable: true, output_modalities: ["text"] },
            { id: "tagger", display_name: "WD14", badge_protocol: "TORCH", text_input: "none", image_input: "required", image_cardinality: "merge_all", context_policy: "single_turn", invocation: "active", replayable: true, output_modalities: ["text"] },
          ],
          allowUnmanagedLocalModels: true,
        });
        const withRole = mod.buildProcessorCatalog({
          profiles: [{ id: "qwen-role", name: "Qwen 角色", provider: "llama_server", model_path: "/models/Qwen3-8B-Q8_0.gguf", enabled: true }],
          taggerRoles: [{ id: "wd-role", name: "反推角色", model: "wd-eva02.onnx", enabled: true }],
          llmModels: [{ name: "Qwen3-8B-Q8_0.gguf", path: "/models/Qwen3-8B-Q8_0.gguf", format: "gguf", size_gb: 8.5 }, { name: "Other-Model.gguf", path: "/models/Other-Model.gguf", format: "gguf", size_gb: 4.2 }],
          taggerModels: [{ name: "wd-eva02.onnx", backend: "onnx", size_mb: 350 }, { name: "unadded-wd.onnx", backend: "onnx", size_mb: 200 }],
        });
        const fallbackStale = mod.resolveProcessorMeta("llm:file:Other-Model.gguf", {
          profiles: [],
          llmModels: [{ name: "Other-Model.gguf", path: "/models/Other-Model.gguf", format: "gguf" }],
        });
        console.log(JSON.stringify({
          discoveredIds: discoveredOnly.map(x => x.value),
          withRoleIds: withRole.map(x => x.value),
          fallbackValue: fallbackStale.value,
        }));
        """,
        {},
    )
    assert strict_res["discoveredIds"][0] == "direct"
    assert not any(i.startswith("llm:") for i in strict_res["discoveredIds"])
    assert not any(i.startswith("tagger") for i in strict_res["discoveredIds"])
    assert strict_res["withRoleIds"][0] == "direct"
    assert "llm:qwen-role" in strict_res["withRoleIds"]
    assert "tagger:role:wd-role" in strict_res["withRoleIds"]
    assert "llm:file:Other-Model.gguf" not in strict_res["withRoleIds"]
    assert "tagger:unadded-wd.onnx" not in strict_res["withRoleIds"]
    assert strict_res["fallbackValue"] == "direct"

    js = (REPO_ROOT / "web" / "xcn_every_prompt.js").read_text(encoding="utf-8")
    for marker in ("xcn.session_updated", "xcn.remote_run", "fn:tag_cleanup", "fn:extract_tags", "清空输出", "确认清空", "撤销"):
        assert marker in js
    for removed_marker in ("会话系统提示词覆写", "设为默认", "允许直接选用未添加的本地模型", "默认图片反推"):
        assert removed_marker not in js
