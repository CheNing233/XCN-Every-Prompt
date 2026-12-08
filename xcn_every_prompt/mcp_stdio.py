"""Zero-dependency stdlib stdio-to-HTTP MCP bridge for XCN Every Prompt.

Usage:
    python -m xcn_every_prompt.mcp_stdio
    python -m xcn_every_prompt.mcp_stdio --url http://127.0.0.1:8188/xcn_every_prompt/mcp --token <bearer>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Optional


def forward_jsonrpc_line(
    line: str,
    *,
    url: str,
    token: str = "",
    timeout: float = 130.0,
) -> Optional[str]:
    """Forward a single JSON-RPC line to the HTTP MCP endpoint; return response JSON line or None."""
    raw = line.strip()
    if not raw:
        return None

    req_id: Any = None
    has_id = False
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and "id" in parsed:
            req_id = parsed["id"]
            has_id = True
    except Exception as exc:
        return json.dumps(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
            ensure_ascii=False,
        )

    eff_timeout = float(timeout)
    if isinstance(parsed, dict) and parsed.get("method") == "tools/call":
        p = parsed.get("params")
        if isinstance(p, dict) and p.get("name") == "xcn_run_workflow":
            args = p.get("arguments")
            if isinstance(args, dict):
                try:
                    t_sec = int(args.get("timeout_sec") or 120)
                except (TypeError, ValueError):
                    t_sec = 120
                eff_timeout = max(130.0, float(t_sec + 30))

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        url=url,
        data=raw.encode("utf-8"),
        headers=headers,
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace").strip()
            if status in (202, 204) or not body:
                return None
            return body
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            pass
        if not has_id:
            return None
        try:
            parsed_err = json.loads(err_body)
            if isinstance(parsed_err, dict) and "jsonrpc" in parsed_err:
                return json.dumps(parsed_err, ensure_ascii=False)
        except Exception:
            pass
        msg = err_body or str(exc)
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"HTTP {exc.code}: {msg}"},
            },
            ensure_ascii=False,
        )
    except Exception as exc:
        if not has_id:
            return None
        return json.dumps(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32000, "message": f"Transport error: {exc}"},
            },
            ensure_ascii=False,
        )


def run_stdio_bridge(url: str, token: str = "") -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    for line in sys.stdin:
        if not line.strip():
            continue
        out = forward_jsonrpc_line(line, url=url, token=token)
        if out is not None:
            sys.stdout.write(out + "\n")
            sys.stdout.flush()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="XCN Every Prompt MCP stdio-to-HTTP bridge")
    parser.add_argument(
        "--url",
        default=os.environ.get("XCN_MCP_URL", "http://127.0.0.1:8188/xcn_every_prompt/mcp"),
        help="HTTP MCP endpoint URL (default: env XCN_MCP_URL or http://127.0.0.1:8188/xcn_every_prompt/mcp)",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get("XCN_MCP_TOKEN", ""),
        help="Optional Bearer token for remote access (default: env XCN_MCP_TOKEN)",
    )
    args = parser.parse_args(argv)
    return run_stdio_bridge(url=args.url, token=args.token)


if __name__ == "__main__":
    raise SystemExit(main())
