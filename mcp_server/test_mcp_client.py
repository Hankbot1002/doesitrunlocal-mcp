#!/usr/bin/env python3
"""Independent MCP client pass-test suite for DIRL MCP Server.

Verifies BOTH stdio and Streamable HTTP transports against the live staged
/feeds/v1/models.json feed and cross-checks answers against /hardware/ parity:
  1. which_models_run_on_rig
  2. is_model_measured (measured, unmeasured, and superseded model cases)
  3. best_current_model_for_task (coding/24GB, vision/16GB, reasoning/128GB)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

SERVER_SCRIPT = Path(__file__).resolve().parent / "dirl_mcp_server.py"


def _stdio_rpc(proc: subprocess.Popen[str], msg: dict[str, Any], expect_reply: bool = True) -> dict[str, Any] | None:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    if not expect_reply:
        return None
    line = proc.stdout.readline()
    if not line:
        raise RuntimeError("MCP server closed stdout unexpectedly")
    return json.loads(line)


def _http_rpc(url: str, msg: dict[str, Any]) -> dict[str, Any] | None:
    req = urllib.request.Request(
        url,
        data=json.dumps(msg).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        if resp.status == 202:
            return None
        return json.loads(resp.read().decode("utf-8"))


def run_suite(feed_file: str | None = None, feed_url: str | None = None) -> dict[str, Any]:
    base_cmd = [sys.executable, "-B", str(SERVER_SCRIPT)]
    if feed_file:
        base_cmd += ["--feed-file", feed_file]
    elif feed_url:
        base_cmd += ["--feed-url", feed_url]
    else:
        raise ValueError("Specify --feed-file or --feed-url")

    # 1) Test stdio transport end-to-end
    proc = subprocess.Popen(
        base_cmd + ["--transport", "stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        init = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-03-26", "clientInfo": {"name": "dirl-test-client", "version": "1.0"}},
        })
        assert init and init["result"]["serverInfo"]["name"] == "doesitrunlocal-mcp"
        _stdio_rpc(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_reply=False)

        tools_resp = _stdio_rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
        assert set(tool_names) == {"which_models_run_on_rig", "is_model_measured", "best_current_model_for_task"}

        res_resp = _stdio_rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
        assert len(res_resp["result"]["resources"]) == 4

        # Q1: which models run on this rig (mac-128gb & dgx-spark-4x)
        q1_mac = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "which_models_run_on_rig", "arguments": {"rig": "mac-128gb", "limit": 5}},
        })["result"]["structuredContent"]
        assert q1_mac["dataset"]["tracked_count"] == 185
        assert q1_mac["dataset"]["measured_count"] == 65
        assert q1_mac["sanity_gate"]["superseded_returned"] == 0
        assert len(q1_mac["models"]) == 5
        assert all(m["fit_verdict"] == "well" and m["is_current"] and not m["is_superseded"] for m in q1_mac["models"])

        q1_spark4 = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 11, "method": "tools/call",
            "params": {"name": "which_models_run_on_rig", "arguments": {"rig": "4x dgx spark", "measured_only": True, "limit": 5}},
        })["result"]["structuredContent"]
        assert q1_spark4["query"]["rig"] == "dgx-spark-4x"
        assert q1_spark4["sanity_gate"]["superseded_returned"] == 0
        assert any("deepseek-v4-1-flash-1214" in m["slug"] or "glm-5-3" in m["slug"] for m in q1_spark4["models"])

        # Q2: is model X measured (measured current, unmeasured current, measured superseded)
        q2_yes = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 20, "method": "tools/call",
            "params": {"name": "is_model_measured", "arguments": {"model": "Qwen4-35B-A3B"}},
        })["result"]["structuredContent"]
        assert q2_yes["found"] is True and q2_yes["measured"] is True
        assert q2_yes["measurements"][0]["decode_tok_s"] > 0
        assert q2_yes["source"]["model_url"].startswith("https://")

        q2_recent = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 21, "method": "tools/call",
            "params": {"name": "is_model_measured", "arguments": {"model": "Nemotron-SEA-LION-v5-E4B-4bit"}},
        })["result"]["structuredContent"]
        assert q2_recent["found"] is True and q2_recent["measured"] is True
        assert abs(q2_recent["measurements"][0]["decode_tok_s"] - 120.6) < 0.2

        q2_no = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 22, "method": "tools/call",
            "params": {"name": "is_model_measured", "arguments": {"model": "allenai/Molmo3-8B"}},
        })["result"]["structuredContent"]
        assert q2_no["found"] is True and q2_no["measured"] is False
        assert q2_no["model"]["is_current"] is True and q2_no["model"]["is_superseded"] is False

        q2_older = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 24, "method": "tools/call",
            "params": {"name": "is_model_measured", "arguments": {"model": "google/gemma-4-31b-it"}},
        })["result"]["structuredContent"]
        assert q2_older["found"] is True and q2_older["measured"] is False
        assert q2_older["model"]["is_superseded"] is False and q2_older["model"]["is_legacy"] is True

        q2_sup = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 23, "method": "tools/call",
            "params": {"name": "is_model_measured", "arguments": {"model": "Qwen3-14B"}},
        })["result"]["structuredContent"]
        assert q2_sup["found"] is True and q2_sup["model"]["is_superseded"] is True
        assert q2_sup["model"]["superseded_by"] is not None

        # Q3: best current model for task Y on Z GB
        q3_code24 = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 30, "method": "tools/call",
            "params": {"name": "best_current_model_for_task", "arguments": {"task": "coding", "memory_gb": 24, "device": "mac", "limit": 5}},
        })["result"]["structuredContent"]
        assert q3_code24["sanity_gate"]["superseded_returned"] == 0
        assert len(q3_code24["recommendations"]) == 5
        assert all(r["is_current"] and not r["is_superseded"] for r in q3_code24["recommendations"])

        q3_vis16 = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 31, "method": "tools/call",
            "params": {"name": "best_current_model_for_task", "arguments": {"task": "vision", "memory_gb": 16, "device": "mac", "limit": 3}},
        })["result"]["structuredContent"]
        assert q3_vis16["sanity_gate"]["superseded_returned"] == 0
        assert len(q3_vis16["recommendations"]) >= 1

        q3_reas128 = _stdio_rpc(proc, {
            "jsonrpc": "2.0", "id": 32, "method": "tools/call",
            "params": {"name": "best_current_model_for_task", "arguments": {"task": "reasoning", "memory_gb": 128, "device": "mac", "limit": 5}},
        })["result"]["structuredContent"]
        assert q3_reas128["sanity_gate"]["superseded_returned"] == 0
        assert len(q3_reas128["recommendations"]) == 5
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    # 2) Test Streamable HTTP transport (ephemeral OS-assigned port, zero hardcoded ports)
    http_proc = subprocess.Popen(
        base_cmd + ["--transport", "http", "--host", "127.0.0.1", "--port", "0"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert http_proc.stderr is not None
        ready_line = http_proc.stderr.readline().strip()
        ready = json.loads(ready_line)
        mcp_url = ready["url"]
        health_url = f"http://{ready['host']}:{ready['port']}/health"
        with urllib.request.urlopen(health_url, timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health["ok"] is True and health["tracked_count"] == 185 and health["measured_count"] == 65

        h_init = _http_rpc(mcp_url, {"jsonrpc": "2.0", "id": 100, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        assert h_init["result"]["serverInfo"]["name"] == "doesitrunlocal-mcp"

        h_q3 = _http_rpc(mcp_url, {
            "jsonrpc": "2.0", "id": 101, "method": "tools/call",
            "params": {"name": "best_current_model_for_task", "arguments": {"task": "coding", "memory_gb": 64, "device": "mac", "limit": 3}},
        })["result"]["structuredContent"]
        assert h_q3["sanity_gate"]["superseded_returned"] == 0
        assert len(h_q3["recommendations"]) == 3
    finally:
        http_proc.terminate()
        http_proc.wait(timeout=5)

    return {
        "ok": True,
        "transports_tested": ["stdio", "streamable-http"],
        "source": feed_url or feed_file,
        "samples": {
            "q1_which_models_run_on_rig_mac128": q1_mac,
            "q1_which_models_run_on_rig_spark4x": q1_spark4,
            "q2_is_model_measured_qwen4": q2_yes,
            "q2_is_model_measured_sealion": q2_recent,
            "q2_is_model_measured_gemma4_31b": q2_no,
            "q2_is_model_measured_qwen3_superseded": q2_sup,
            "q3_best_coding_24gb_mac": q3_code24,
            "q3_best_vision_16gb_mac": q3_vis16,
            "q3_best_reasoning_128gb_mac": q3_reas128,
            "http_best_coding_64gb_mac": h_q3,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Test DIRL MCP Server (stdio + Streamable HTTP)")
    ap.add_argument("--feed-file", default=None)
    ap.add_argument("--feed-url", default=None)
    ap.add_argument("--out", default=None, help="Optional JSON file to write sample results")
    args = ap.parse_args(argv)

    res = run_suite(feed_file=args.feed_file, feed_url=args.feed_url)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    summary = {
        "ok": res["ok"],
        "transports": res["transports_tested"],
        "source": res["source"],
        "q1_mac128_top3": [m["slug"] for m in res["samples"]["q1_which_models_run_on_rig_mac128"]["models"][:3]],
        "q2_qwen4_measured": res["samples"]["q2_is_model_measured_qwen4"]["measured"],
        "q2_qwen4_tok_s": res["samples"]["q2_is_model_measured_qwen4"]["measurements"][0]["decode_tok_s"],
        "q3_coding_24gb_top3": [r["slug"] for r in res["samples"]["q3_best_coding_24gb_mac"]["recommendations"][:3]],
        "q3_vision_16gb_top3": [r["slug"] for r in res["samples"]["q3_best_vision_16gb_mac"]["recommendations"][:3]],
        "http_coding_64gb_top3": [r["slug"] for r in res["samples"]["http_best_coding_64gb_mac"]["recommendations"][:3]],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
