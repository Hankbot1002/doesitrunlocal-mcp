# Does It Run Local? — Read-Only MCP Server (`doesitrunlocal-mcp`)

Zero-dependency Python 3 MCP server (`JSON-RPC 2.0`, `protocolVersion 2025-03-26 / 2024-11-05`) answering AI agent hardware-fit and benchmark questions directly from `doesitrunlocal.com`'s versioned `/feeds/v1/models.json` feed, with exact parity to `localready/hardware_ranking.py` (`/hardware/` headroom caps, dynamic generation supersession, and 6-month recency gate).

## Tools

1. `which_models_run_on_rig` — List current-generation models fitting any of the 11 `/hardware/` rigs (or custom `device` + `memory_gb`), with measured tok/s and traceable URLs.
2. `is_model_measured` — Check if model X has real hardware lab measurements, returning decode/prefill tok/s, TTFT, peak GiB, quality pass count, `measured_at`, per-rig fit, and receipt URLs.
3. `best_current_model_for_task` — Recommend top current-generation (non-superseded) local models for `coding`, `chat`, `reasoning`, `vision`, or `fast` on `Z` GB.

## Run

```bash
# stdio transport (Claude Desktop / Cursor / Antigravity)
python3 -B mcp_server/dirl_mcp_server.py --transport stdio --feed-url https://doesitrunlocal.com/feeds/v1/models.json

# Streamable HTTP transport (OS-assigned ephemeral port when --port 0)
python3 -B mcp_server/dirl_mcp_server.py --transport http --host 127.0.0.1 --port 0 --feed-url https://doesitrunlocal.com/feeds/v1/models.json
```

## Verify

```bash
python3 -B mcp_server/test_mcp_client.py --feed-url https://doesitrunlocal.com/feeds/v1/models.json
```
