#!/usr/bin/env python3
"""Does It Run Local? (DIRL) Read-Only MCP Server.

Zero-external-dependency Python 3 implementation of the Model Context Protocol
(JSON-RPC 2.0, protocolVersion 2025-03-26 / 2024-11-05) over:
  - stdio (--transport stdio)
  - Streamable HTTP (--transport http --host 127.0.0.1 --port 0)

Tools exposed (read-only, grounded in /feeds/v1/models.json + /hardware/ parity):
  1. which_models_run_on_rig
  2. is_model_measured
  3. best_current_model_for_task

Resources exposed:
  - dirl://feeds/v1/index
  - dirl://feeds/v1/models
  - dirl://feeds/v1/rigs
  - dirl://feeds/v1/schema
"""
from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

SERVER_NAME = "doesitrunlocal-mcp"
SERVER_VERSION = "1.0.0"
PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOLS = {"2025-03-26", "2024-11-05"}
DEFAULT_FEED_URL = "https://doesitrunlocal.com/feeds/v1/models.json"

WELL_OF_USABLE_FRAC = 0.85
MAC_FRAC_THRESHOLD_GB = 36.0
MAC_USABLE_FRAC_SMALL = 0.55
MAC_USABLE_FRAC_LARGE = 0.72
GPU_USABLE_FRAC = 0.90
SPARK_USABLE_FRAC = 0.94
CPU_USABLE_FRAC = 0.75

TASK_ALIASES: dict[str, str] = {
    "coding": "coding",
    "code": "coding",
    "programming": "coding",
    "dev": "coding",
    "software": "coding",
    "agent": "coding",
    "agentic": "coding",
    "chat": "chat",
    "general": "chat",
    "assistant": "chat",
    "writing": "chat",
    "conversation": "chat",
    "reasoning": "reasoning",
    "math": "reasoning",
    "stem": "reasoning",
    "analysis": "reasoning",
    "thinking": "reasoning",
    "logic": "reasoning",
    "vision": "vision",
    "multimodal": "vision",
    "vlm": "vision",
    "ocr": "vision",
    "image": "vision",
    "screenshot": "vision",
    "fast": "fast",
    "speed": "fast",
    "low-latency": "fast",
    "edge": "fast",
    "triage": "fast",
    "small": "fast",
}

RIG_ALIASES: dict[str, str] = {
    "mac-16gb": "mac-16gb",
    "mac 16gb": "mac-16gb",
    "mac 16 gb": "mac-16gb",
    "m4 16gb": "mac-16gb",
    "mac-24gb": "mac-24gb",
    "mac 24gb": "mac-24gb",
    "mac 24 gb": "mac-24gb",
    "m4 pro 24gb": "mac-24gb",
    "mac-64gb": "mac-64gb",
    "mac 64gb": "mac-64gb",
    "mac 64 gb": "mac-64gb",
    "mac studio 64gb": "mac-64gb",
    "mac-128gb": "mac-128gb",
    "m4-max-128": "mac-128gb",
    "m4 max 128gb": "mac-128gb",
    "m4 max 128 gb": "mac-128gb",
    "mac studio 128gb": "mac-128gb",
    "mac studio m4 max": "mac-128gb",
    "gpu-16gb": "gpu-16gb",
    "gpu 16gb": "gpu-16gb",
    "rtx 4080": "gpu-16gb",
    "rtx 5070 ti": "gpu-16gb",
    "gpu-24gb": "gpu-24gb",
    "gpu 24gb": "gpu-24gb",
    "rtx 4090": "gpu-24gb",
    "rtx 3090": "gpu-24gb",
    "gpu-32gb": "gpu-32gb",
    "gpu 32gb": "gpu-32gb",
    "rtx 5090": "gpu-32gb",
    "gpu-48gb": "gpu-48gb",
    "dual 3090": "gpu-48gb",
    "dual rtx 3090": "gpu-48gb",
    "2x 3090": "gpu-48gb",
    "dgx-spark": "dgx-spark",
    "spark": "dgx-spark",
    "1x spark": "dgx-spark",
    "1x dgx spark": "dgx-spark",
    "spark-1x-128": "dgx-spark",
    "dgx-spark-4x": "dgx-spark-4x",
    "4x spark": "dgx-spark-4x",
    "4x dgx spark": "dgx-spark-4x",
    "spark-4x-512": "dgx-spark-4x",
    "dgx spark cluster": "dgx-spark-4x",
    "cpu-32gb": "cpu-32gb",
    "cpu 32gb": "cpu-32gb",
    "cpu 32 gb": "cpu-32gb",
    "laptop 32gb": "cpu-32gb",
}


def _usable_gb(device: str, memory_gb: float) -> float:
    dev = str(device or "mac").strip().lower()
    mem = float(memory_gb)
    if mem <= 0:
        return 0.0
    if dev == "mac":
        return round(mem * (MAC_USABLE_FRAC_SMALL if mem <= MAC_FRAC_THRESHOLD_GB else MAC_USABLE_FRAC_LARGE), 2)
    if dev == "spark":
        return round(mem * SPARK_USABLE_FRAC, 2)
    if dev == "gpu":
        return round(mem * GPU_USABLE_FRAC, 2)
    if dev == "cpu":
        return round(mem * CPU_USABLE_FRAC, 2)
    return 0.0


def compute_picker_fit(need_gb: float | None, min_gb: float | None, device: str, memory_gb: float, ram_gb: float | None = None) -> str:
    """Exact mirror of localready.hardware_ranking.hardware_fit_verdict() (strict need_gb vs usable_gb)."""
    if need_gb is None:
        return "unknown"
    need = float(need_gb)
    usable = _usable_gb(device, memory_gb)
    if usable <= 0 or need <= 0:
        return "no"
    if need <= round(usable * WELL_OF_USABLE_FRAC, 2) + 1e-9:
        return "well"
    if need <= usable + 1e-9:
        return "tight"
    return "no"


def _is_partial_or_fail_model(m: dict[str, Any]) -> bool:
    meass = m.get("measurements") or []
    if not meass:
        return False
    m0 = meass[0]
    pf = str(m0.get("pass_fail") or "").strip().upper()
    if pf in ("PARTIAL", "FAIL"):
        return True
    qp, qt = m0.get("quality_passed"), m0.get("quality_total")
    if qt is not None and qp is not None and qt > 0:
        if qp == 0 or (qt <= 4 and qp < qt) or (qp / qt < 0.90):
            return True
    return False


def _norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s or "").lower())


def _tokenize(s: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", str(s or "").lower()) if t}


class FeedStore:
    """Loads and caches DIRL Agent Feed v1 from a local file or HTTPS staging/prod URL."""

    def __init__(
        self,
        feed_file: Path | None = None,
        feed_url: str | None = None,
        cache_ttl_sec: int = 300,
    ) -> None:
        self.feed_file = feed_file
        self.feed_url = feed_url
        self.cache_ttl_sec = max(5, int(cache_ttl_sec))
        self._lock = threading.Lock()
        self._cached_at = 0.0
        self._feed: dict[str, Any] | None = None
        self._rigs_doc: dict[str, Any] | None = None
        self._schema_doc: dict[str, Any] | None = None
        self._index_doc: dict[str, Any] | None = None

    def _fetch_json_url(self, url: str) -> dict[str, Any]:
        req = urllib.request.Request(url, headers={"User-Agent": f"{SERVER_NAME}/{SERVER_VERSION}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _load_sibling(self, name: str) -> dict[str, Any] | None:
        if self.feed_file is not None:
            cand = self.feed_file.parent / name
            if cand.is_file():
                return json.loads(cand.read_text(encoding="utf-8"))
        elif self.feed_url:
            base = self.feed_url.rsplit("/", 1)[0]
            try:
                return self._fetch_json_url(f"{base}/{name}")
            except Exception:
                return None
        return None

    def get_feed(self) -> dict[str, Any]:
        with self._lock:
            now = time.monotonic()
            if self._feed is not None and (now - self._cached_at) < self.cache_ttl_sec:
                return self._feed
            if self.feed_file is not None:
                data = json.loads(self.feed_file.read_text(encoding="utf-8"))
            elif self.feed_url:
                data = self._fetch_json_url(self.feed_url)
            else:
                raise RuntimeError("No feed_file or feed_url configured")
            self._feed = data
            self._rigs_doc = self._load_sibling("rigs.json")
            self._schema_doc = self._load_sibling("schema.json")
            self._index_doc = self._load_sibling("index.json")
            self._cached_at = now
            return self._feed

    def get_resource(self, uri: str) -> dict[str, Any]:
        self.get_feed()
        if uri == "dirl://feeds/v1/models":
            return self._feed or {}
        if uri == "dirl://feeds/v1/rigs":
            return self._rigs_doc or {"rigs": (self._feed or {}).get("rigs", [])}
        if uri == "dirl://feeds/v1/schema":
            return self._schema_doc or {}
        if uri == "dirl://feeds/v1/index":
            return self._index_doc or {
                "feed_version": (self._feed or {}).get("feed_version"),
                "tracked_count": (self._feed or {}).get("tracked_count"),
                "measured_count": (self._feed or {}).get("measured_count"),
            }
        raise KeyError(f"Unknown resource URI: {uri}")


class DIRLMCPHandler:
    """Implements DIRL's 3 core MCP tools and 4 read-only MCP resources."""

    def __init__(self, store: FeedStore) -> None:
        self.store = store

    def _resolve_rig(
        self,
        rig_query: str | None,
        device: str | None,
        memory_gb: float | None,
        ram_gb: float | None,
        feed: dict[str, Any],
    ) -> dict[str, Any]:
        rigs_by_slug = {r["slug"]: r for r in feed.get("rigs", [])}
        if rig_query:
            q = rig_query.strip().lower()
            slug = RIG_ALIASES.get(q)
            if not slug:
                q_norm = re.sub(r"[\s_]+", "-", q)
                if q_norm in rigs_by_slug:
                    slug = q_norm
                else:
                    # Fuzzy parse natural hardware strings like "mac 64gb", "rtx 4090", "spark 128gb"
                    for alias, target in RIG_ALIASES.items():
                        if alias in q:
                            slug = target
                            break
            if slug and slug in rigs_by_slug:
                return dict(rigs_by_slug[slug])
            # Extract memory & device from free-text rig description
            m_gb = re.search(r"(\d+(?:\.\d+)?)\s*(?:gb|gib)\b", q)
            if m_gb:
                memory_gb = float(m_gb.group(1))
            if not device:
                if any(w in q for w in ("mac", "m1", "m2", "m3", "m4", "m5", "apple")):
                    device = "mac"
                elif "spark" in q or "gb10" in q:
                    device = "spark"
                elif any(w in q for w in ("rtx", "gpu", "cuda", "vram", "radeon", "rx ")):
                    device = "gpu"
                elif "cpu" in q:
                    device = "cpu"

        if memory_gb is not None:
            dev = (device or "mac").strip().lower()
            if dev not in ("mac", "gpu", "cpu", "spark"):
                dev = "mac"
            mem = float(memory_gb)
            # Snap to canonical /hardware/ rig if exact match on device & memory
            for r in feed.get("rigs", []):
                if r["device"] == dev and abs(float(r["memory_gb"]) - mem) < 0.01:
                    if dev != "gpu" or ram_gb is None or r.get("ram_gb") == float(ram_gb):
                        return dict(r)
            default_ram = float(ram_gb) if ram_gb is not None else (max(32.0, mem * 2.0) if dev == "gpu" else None)
            return {
                "slug": f"custom-{dev}-{int(mem)}gb",
                "name": f"Custom {dev.upper()} · {mem:g} GB",
                "short_name": f"{dev.upper()} {mem:g} GB",
                "device": dev,
                "memory_gb": mem,
                "ram_gb": default_ram,
                "usable_gb": _usable_gb(dev, mem),
                "lab_tier": None,
                "url": feed.get("hardware_guide_url", "https://doesitrunlocal.com/hardware/"),
            }

        # Default to Mac Studio M4 Max 128 GB if omitted
        return dict(rigs_by_slug.get("mac-128gb") or feed["rigs"][0])

    def tool_which_models_run_on_rig(self, args: dict[str, Any]) -> dict[str, Any]:
        feed = self.store.get_feed()
        rig = self._resolve_rig(
            args.get("rig"),
            args.get("device"),
            args.get("memory_gb"),
            args.get("ram_gb"),
            feed,
        )
        fit_filter = str(args.get("fit") or "well").strip().lower()
        if fit_filter not in ("well", "tight", "all"):
            fit_filter = "well"
        measured_only = bool(args.get("measured_only", False))
        include_superseded = bool(args.get("include_superseded", False))
        limit = max(1, min(50, int(args.get("limit") or 10)))

        rslug = rig["slug"]
        is_known_rig = rslug in {r["slug"] for r in feed.get("rigs", [])}
        usable = float(rig["usable_gb"])

        well_all: list[tuple[dict[str, Any], dict[str, Any]]] = []
        tight_all: list[tuple[dict[str, Any], dict[str, Any]]] = []

        for m in feed.get("models", []):
            if is_known_rig and rslug in (m.get("fit_by_rig") or {}):
                finfo = m["fit_by_rig"][rslug]
                verdict = finfo["verdict"]
            else:
                verdict = compute_picker_fit(m.get("need_gb"), m.get("min_gb"), rig["device"], rig["memory_gb"], rig.get("ram_gb"))
                finfo = {"verdict": verdict, "measured_tok_s": None, "estimated_tok_s": None}
            if verdict == "well":
                well_all.append((m, finfo))
            elif verdict == "tight":
                tight_all.append((m, finfo))

        if fit_filter == "well":
            candidates = well_all
        elif fit_filter == "tight":
            candidates = tight_all
        else:
            candidates = well_all + tight_all

        filtered = []
        for m, finfo in candidates:
            if measured_only and finfo.get("measured_tok_s") is None:
                continue
            if not include_superseded and (m.get("is_superseded") or m.get("is_legacy") or not m.get("is_current")):
                continue
            if _is_partial_or_fail_model(m) or not m.get("release_date"):
                continue
            filtered.append((m, finfo))

        def _sort_key(pair: tuple[dict[str, Any], dict[str, Any]]):
            m, finfo = pair
            tier = 2 if m.get("is_current") else (1 if not m.get("is_superseded") else 0)
            fit_rank = 1 if finfo["verdict"] == "well" else 0
            need = float(m.get("need_gb") or 0.0)
            ratio = min(1.0, need / max(1.0, usable))
            in_sweet = 1 if need >= usable * 0.25 else 0
            meas_on_rig = 1 if finfo.get("measured_tok_s") is not None else 0
            meas_any = 1 if m.get("measured") else 0
            q_bonus = (float(m.get("quality_score") or 40.0) / 100.0) * 3.0
            return (tier, fit_rank, meas_on_rig, meas_any, in_sweet, q_bonus + ratio * 1.8, m.get("release_date") or "")

        filtered.sort(key=_sort_key, reverse=True)
        picked = filtered[:limit]

        results = []
        for m, finfo in picked:
            meas_here = finfo.get("measured_tok_s")
            est_here = finfo.get("estimated_tok_s")
            spd_src = finfo.get("speed_source") or ("measured" if meas_here is not None else ("estimate" if est_here is not None else "none"))
            spd_lbl = finfo.get("speed_label") or (
                f"{float(meas_here):.1f} tok/s (measured)" if meas_here is not None
                else (f"~{float(est_here):.1f} tok/s (estimate)" if est_here is not None else None)
            )
            results.append({
                "slug": m["slug"],
                "name": m["name"],
                "maker": m["maker"],
                "hf_id": m["hf_id"],
                "fit_verdict": finfo["verdict"],
                "need_gb": m["need_gb"],
                "params_label": m["params_label"],
                "quant_recommended": m["quant_recommended"],
                "release_date": m["release_date"],
                "measured": m["measured"],
                "measured_on_this_rig": meas_here is not None,
                "decode_tok_s": meas_here,
                "measured_rig_id": rig["slug"] if meas_here is not None else None,
                "other_rig_reference": (
                    {"rig_id": m.get("primary_rig_id"), "decode_tok_s": m.get("primary_decode_tok_s")}
                    if (meas_here is None and m.get("primary_decode_tok_s") is not None)
                    else None
                ),
                "estimated_tok_s": est_here,
                "speed_source": spd_src,
                "speed_label": spd_lbl,
                "measured_at": m.get("measured_at") if meas_here is not None else None,
                "is_current": m["is_current"],
                "is_superseded": m["is_superseded"],
                "quality_score": m["quality_score"],
                "source_url": m["source"]["model_url"],
                "receipt_url": m["source"]["receipt_url"],
            })

        return {
            "query": {
                "rig": rig["slug"],
                "rig_name": rig["name"],
                "device": rig["device"],
                "memory_gb": rig["memory_gb"],
                "ram_gb": rig.get("ram_gb"),
                "usable_gb": rig["usable_gb"],
                "fit_filter": fit_filter,
                "measured_only": measured_only,
                "include_superseded": include_superseded,
            },
            "dataset": {
                "feed_version": feed["feed_version"],
                "tracked_count": feed["tracked_count"],
                "measured_count": feed["measured_count"],
                "latest_measured_at": feed["latest_measured_at"],
                "source_url": feed["source_url"],
                "hardware_guide_url": rig["url"],
            },
            "fit_counts": {
                "well_total": len(well_all),
                "tight_total": len(tight_all),
                "matching_after_filters": len(filtered),
                "returned": len(results),
            },
            "sanity_gate": {
                "current_first": True,
                "superseded_returned": sum(1 for r in results if r["is_superseded"]),
            },
            "models": results,
        }

    def tool_is_model_measured(self, args: dict[str, Any]) -> dict[str, Any]:
        feed = self.store.get_feed()
        query = str(args.get("model") or "").strip()
        if not query:
            return {"found": False, "error": "Missing required parameter: model"}

        q_lower = query.lower()
        q_norm = _norm_token(query)
        q_toks = _tokenize(query)
        models = feed.get("models", [])

        scored: list[tuple[float, dict[str, Any]]] = []
        for m in models:
            slug = str(m.get("slug") or "")
            hf_id = str(m.get("hf_id") or "")
            name = str(m.get("name") or "")
            if q_lower in (slug.lower(), hf_id.lower(), name.lower()):
                scored.append((100.0, m))
                continue
            if q_norm and q_norm in (_norm_token(slug), _norm_token(hf_id), _norm_token(name)):
                scored.append((95.0, m))
                continue
            m_toks = _tokenize(f"{slug} {hf_id} {name}")
            if q_toks and q_toks.issubset(m_toks):
                # Prefer exact-family and measured models when query tokens match multiple quant variants
                extra = len(m_toks - q_toks)
                meas_b = 2.0 if m.get("measured") else 0.0
                cur_b = 1.0 if m.get("is_current") else 0.0
                scored.append((80.0 - min(15.0, extra * 1.5) + meas_b + cur_b, m))
                continue
            overlap = len(q_toks & m_toks)
            if overlap > 0 and q_toks:
                cov = overlap / len(q_toks)
                if cov >= 0.5:
                    jaccard = overlap / len(q_toks | m_toks)
                    score = cov * 55.0 + jaccard * 20.0 + (2.0 if m.get("measured") else 0.0)
                    scored.append((score, m))

        scored.sort(key=lambda pair: (pair[0], pair[1].get("measured", False), pair[1].get("quality_score", 0.0)), reverse=True)
        if not scored:
            return {
                "found": False,
                "query": query,
                "measured": False,
                "tracked_count": feed["tracked_count"],
                "measured_count": feed["measured_count"],
                "message": f"No tracked model matched {query!r} in the {feed['tracked_count']}-model DIRL catalog.",
                "source_url": feed["source_url"],
            }

        best_score, m = scored[0]
        related = [
            {
                "slug": om["slug"],
                "name": om["name"],
                "hf_id": om["hf_id"],
                "measured": om["measured"],
                "primary_decode_tok_s": om["primary_decode_tok_s"],
                "measured_at": om["measured_at"],
                "source_url": om["source"]["model_url"],
            }
            for _, om in scored[1:5]
        ]

        return {
            "found": True,
            "query": query,
            "match_confidence": round(min(1.0, best_score / 100.0), 2),
            "measured": m["measured"],
            "measured_at": m["measured_at"],
            "model": {
                "slug": m["slug"],
                "name": m["name"],
                "maker": m["maker"],
                "hf_id": m["hf_id"],
                "release_date": m["release_date"],
                "params_label": m["params_label"],
                "quant_recommended": m["quant_recommended"],
                "need_gb": m["need_gb"],
                "is_current": m["is_current"],
                "is_legacy": m["is_legacy"],
                "is_superseded": m["is_superseded"],
                "superseded_by": m["superseded_by"],
            },
            "measurements": m["measurements"],
            "fit_summary": {
                rslug: f["verdict"]
                for rslug, f in m["fit_by_rig"].items()
                if f["verdict"] in ("well", "tight")
            },
            "source": m["source"],
            "related_variants": related,
            "dataset": {
                "feed_version": feed["feed_version"],
                "tracked_count": feed["tracked_count"],
                "measured_count": feed["measured_count"],
                "source_url": feed["source_url"],
            },
        }

    def tool_best_current_model_for_task(self, args: dict[str, Any]) -> dict[str, Any]:
        feed = self.store.get_feed()
        raw_task = str(args.get("task") or "chat").strip().lower()
        task = TASK_ALIASES.get(raw_task)
        if not task:
            for k, v in TASK_ALIASES.items():
                if k in raw_task:
                    task = v
                    break
        task = task or "chat"

        memory_gb = float(args.get("memory_gb") or 24)
        device = str(args.get("device") or "mac").strip().lower()
        if device not in ("mac", "gpu", "cpu", "spark"):
            device = "mac"
        ram_gb = args.get("ram_gb")
        if ram_gb is not None:
            ram_gb = float(ram_gb)
        elif device == "gpu":
            ram_gb = max(32.0, memory_gb * 2.0)

        measured_only = bool(args.get("measured_only", False))
        prefer_measured = bool(args.get("prefer_measured", True))
        limit = max(1, min(20, int(args.get("limit") or 5)))

        rig = self._resolve_rig(None, device, memory_gb, ram_gb, feed)
        rslug = rig["slug"]
        is_known_rig = rslug in {r["slug"] for r in feed.get("rigs", [])}
        usable = float(rig["usable_gb"])

        candidates: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for m in feed.get("models", []):
            # Strict /hardware/ + data-truth gate: current-gen, non-superseded, non-PARTIAL, dated models ONLY
            if not m.get("is_current") or m.get("is_superseded") or m.get("is_legacy"):
                continue
            if _is_partial_or_fail_model(m) or not m.get("release_date"):
                continue
            if measured_only and not m.get("measured"):
                continue
            if task == "vision" and not m.get("is_vision"):
                continue

            if is_known_rig and rslug in (m.get("fit_by_rig") or {}):
                finfo = m["fit_by_rig"][rslug]
                verdict = finfo["verdict"]
            else:
                verdict = compute_picker_fit(m.get("need_gb"), m.get("min_gb"), device, memory_gb, ram_gb)
                finfo = {"verdict": verdict, "measured_tok_s": None, "estimated_tok_s": None}

            if verdict not in ("well", "tight"):
                continue

            task_score = float((m.get("use_cases") or {}).get(task, m.get("quality_score") or 40.0))
            need = float(m.get("need_gb") or 0.0)
            ratio = min(1.0, need / max(1.0, usable))
            sweet_bonus = 8.0 if (verdict == "well" and need >= usable * 0.25) else (2.0 if verdict == "well" else -10.0)
            meas_bonus = (12.0 if finfo.get("measured_tok_s") is not None else (8.0 if m.get("measured") else 0.0)) if prefer_measured else 0.0
            flag_bonus = 6.0 if m.get("flagship") else 0.0
            total_score = task_score + sweet_bonus + meas_bonus + flag_bonus + ratio * 6.0
            candidates.append((total_score, m, finfo))

        candidates.sort(key=lambda t: (t[0], t[1].get("measured", False), t[1].get("release_date") or ""), reverse=True)
        picked = candidates[:limit]

        recs = []
        for rank, (score, m, finfo) in enumerate(picked, start=1):
            meas_here = finfo.get("measured_tok_s")
            est_here = finfo.get("estimated_tok_s")
            spd_src = finfo.get("speed_source") or ("measured" if meas_here is not None else ("estimate" if est_here is not None else "none"))
            spd_lbl = finfo.get("speed_label") or (
                f"{float(meas_here):.1f} tok/s (measured)" if meas_here is not None
                else (f"~{float(est_here):.1f} tok/s (estimate)" if est_here is not None else None)
            )
            recs.append({
                "rank": rank,
                "slug": m["slug"],
                "name": m["name"],
                "maker": m["maker"],
                "hf_id": m["hf_id"],
                "task": task,
                "task_score": (m.get("use_cases") or {}).get(task),
                "composite_score": round(score, 1),
                "fit_verdict": finfo["verdict"],
                "need_gb": m["need_gb"],
                "params_label": m["params_label"],
                "quant_recommended": m["quant_recommended"],
                "release_date": m["release_date"],
                "measured": m["measured"],
                "measured_on_this_rig": meas_here is not None,
                "decode_tok_s": meas_here,
                "other_rig_reference": (
                    {"rig_id": m.get("primary_rig_id"), "decode_tok_s": m.get("primary_decode_tok_s")}
                    if (meas_here is None and m.get("primary_decode_tok_s") is not None)
                    else None
                ),
                "estimated_tok_s": est_here,
                "speed_source": spd_src,
                "speed_label": spd_lbl,
                "measured_at": m.get("measured_at") if meas_here is not None else None,
                "is_current": m["is_current"],
                "is_superseded": m["is_superseded"],
                "why": m["why"],
                "source_url": m["source"]["model_url"],
                "receipt_url": m["source"]["receipt_url"],
            })

        return {
            "query": {
                "task": task,
                "raw_task": raw_task,
                "device": device,
                "memory_gb": memory_gb,
                "ram_gb": ram_gb,
                "usable_gb": usable,
                "resolved_rig": rig["slug"],
                "measured_only": measured_only,
                "prefer_measured": prefer_measured,
            },
            "sanity_gate": {
                "policy": "current-gen-only-no-superseded",
                "superseded_excluded": True,
                "superseded_returned": sum(1 for r in recs if r["is_superseded"]),
            },
            "dataset": {
                "feed_version": feed["feed_version"],
                "tracked_count": feed["tracked_count"],
                "measured_count": feed["measured_count"],
                "latest_measured_at": feed["latest_measured_at"],
                "source_url": feed["source_url"],
                "hardware_guide_url": rig["url"],
            },
            "recommendations": recs,
        }

    def list_tools(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "which_models_run_on_rig",
                "description": (
                    "List current-generation open-weight AI models that run on a specific hardware rig "
                    "(e.g., mac-16gb, mac-24gb, mac-64gb, mac-128gb, gpu-16gb, gpu-24gb, gpu-32gb, "
                    "gpu-48gb, dgx-spark, dgx-spark-4x, cpu-32gb, or custom device + memory_gb), "
                    "including measured lab decode speeds and traceable citations from doesitrunlocal.com."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "rig": {"type": "string", "description": "Rig slug or human name (e.g. 'mac-128gb', 'dgx-spark', 'RTX 4090', 'Mac 24GB')."},
                        "device": {"type": "string", "enum": ["mac", "gpu", "cpu", "spark"], "description": "Optional custom device class."},
                        "memory_gb": {"type": "number", "description": "Optional custom VRAM or unified memory in GB."},
                        "ram_gb": {"type": "number", "description": "Optional host system RAM in GB (for GPU offload)."},
                        "fit": {"type": "string", "enum": ["well", "tight", "all"], "default": "well"},
                        "measured_only": {"type": "boolean", "default": False},
                        "include_superseded": {"type": "boolean", "default": False},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50, "default": 10},
                    },
                },
            },
            {
                "name": "is_model_measured",
                "description": (
                    "Check whether a specific AI model has been benchmarked on real local hardware at "
                    "doesitrunlocal.com, returning measured decode/prefill speeds, TTFT, peak memory, "
                    "quality sanity pass counts, measured_at date, per-rig fit, and receipt URLs."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["model"],
                    "properties": {
                        "model": {"type": "string", "description": "Model name, slug, or Hugging Face repo ID (e.g. 'Qwen4-35B-A3B', 'deepseek-v4.1-flash-1214')."},
                    },
                },
            },
            {
                "name": "best_current_model_for_task",
                "description": (
                    "Recommend the best current-generation (non-superseded) local AI models for a given "
                    "task (coding, chat, reasoning, vision, fast) within a memory budget (memory_gb) and "
                    "device type, using the same /hardware/ fit & sanity gate as doesitrunlocal.com."
                ),
                "inputSchema": {
                    "type": "object",
                    "required": ["task", "memory_gb"],
                    "properties": {
                        "task": {"type": "string", "description": "Task type: coding, chat, reasoning, vision, or fast (aliases like code, math, ocr accepted)."},
                        "memory_gb": {"type": "number", "minimum": 4, "description": "Available unified memory, VRAM, or RAM in GB (e.g. 16, 24, 32, 64, 128, 512)."},
                        "device": {"type": "string", "enum": ["mac", "gpu", "cpu", "spark"], "default": "mac"},
                        "ram_gb": {"type": "number", "description": "Optional host system RAM in GB when device='gpu'."},
                        "measured_only": {"type": "boolean", "default": False},
                        "prefer_measured": {"type": "boolean", "default": True},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
                    },
                },
            },
        ]

    def list_resources(self) -> list[dict[str, Any]]:
        return [
            {"uri": "dirl://feeds/v1/index", "name": "DIRL Agent Feed v1 Index", "mimeType": "application/json"},
            {"uri": "dirl://feeds/v1/models", "name": "DIRL Agent Feed v1 Models (185 tracked, 65 measured)", "mimeType": "application/json"},
            {"uri": "dirl://feeds/v1/rigs", "name": "DIRL Agent Feed v1 Hardware Rigs (11 /hardware/ profiles)", "mimeType": "application/json"},
            {"uri": "dirl://feeds/v1/schema", "name": "DIRL Agent Feed v1 JSON Schema", "mimeType": "application/json"},
        ]

    def handle_jsonrpc(self, msg: dict[str, Any]) -> dict[str, Any] | None:
        req_id = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        # Notifications have no id and expect no JSON-RPC response body
        if method == "notifications/initialized" or (req_id is None and str(method or "").startswith("notifications/")):
            return None

        try:
            if method == "initialize":
                client_proto = str(params.get("protocolVersion") or PROTOCOL_VERSION)
                chosen = client_proto if client_proto in SUPPORTED_PROTOCOLS else PROTOCOL_VERSION
                result = {
                    "protocolVersion": chosen,
                    "capabilities": {
                        "tools": {"listChanged": False},
                        "resources": {"subscribe": False, "listChanged": False},
                    },
                    "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
                }
            elif method == "ping":
                result = {}
            elif method == "tools/list":
                result = {"tools": self.list_tools()}
            elif method == "tools/call":
                name = params.get("name")
                arguments = params.get("arguments") or {}
                if name == "which_models_run_on_rig":
                    payload = self.tool_which_models_run_on_rig(arguments)
                elif name == "is_model_measured":
                    payload = self.tool_is_model_measured(arguments)
                elif name == "best_current_model_for_task":
                    payload = self.tool_best_current_model_for_task(arguments)
                else:
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Unknown tool: {name}"},
                    }
                result = {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                    "structuredContent": payload,
                    "isError": False,
                }
            elif method == "resources/list":
                result = {"resources": self.list_resources()}
            elif method == "resources/read":
                uri = str(params.get("uri") or "")
                data = self.store.get_resource(uri)
                result = {
                    "contents": [
                        {"uri": uri, "mimeType": "application/json", "text": json.dumps(data, indent=2)}
                    ]
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Method not found: {method}"},
                }

            return {"jsonrpc": "2.0", "id": req_id, "result": result}
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": f"Internal error: {exc}"},
            }


def serve_stdio(handler: DIRLMCPHandler) -> int:
    for line in sys.stdin:
        raw = line.strip()
        if not raw:
            continue
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue
        resp = handler.handle_jsonrpc(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


def serve_http(handler: DIRLMCPHandler, host: str, port: int) -> int:
    class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
        allow_reuse_address = True

    class _MCPHTTPHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: Any) -> None:
            body = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Mcp-Session-Id")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Accept, Mcp-Session-Id")
            self.end_headers()

        def do_GET(self) -> None:
            if self.path in ("/health", "/"):
                feed = handler.store.get_feed()
                self._send_json(200, {
                    "ok": True,
                    "server": SERVER_NAME,
                    "version": SERVER_VERSION,
                    "protocolVersion": PROTOCOL_VERSION,
                    "mcpEndpoint": "/mcp",
                    "tracked_count": feed.get("tracked_count"),
                    "measured_count": feed.get("measured_count"),
                    "latest_measured_at": feed.get("latest_measured_at"),
                    "tools": [t["name"] for t in handler.list_tools()],
                })
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:
            if self.path not in ("/mcp", "/"):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length).decode("utf-8", errors="replace")
            try:
                payload = json.loads(raw)
            except json.JSONDecodeError as exc:
                self._send_json(400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}})
                return
            if isinstance(payload, list):
                replies = [r for m in payload if (r := handler.handle_jsonrpc(m)) is not None]
                self._send_json(200, replies)
                return
            resp = handler.handle_jsonrpc(payload)
            if resp is None:
                self.send_response(202)
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                return
            self._send_json(200, resp)

    httpd = _ThreadingHTTPServer((host, port), _MCPHTTPHandler)
    actual_port = httpd.server_address[1]
    sys.stderr.write(json.dumps({"event": "listening", "host": host, "port": actual_port, "url": f"http://{host}:{actual_port}/mcp"}) + "\n")
    sys.stderr.flush()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DIRL Read-Only MCP Server (stdio + Streamable HTTP)")
    ap.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0, help="HTTP port (0 = OS-assigned ephemeral port)")
    ap.add_argument("--feed-file", default=None, help="Local path to feeds/v1/models.json")
    ap.add_argument("--feed-url", default=None, help="HTTPS URL to feeds/v1/models.json")
    ap.add_argument("--cache-ttl", type=int, default=300, help="Feed cache TTL in seconds")
    args = ap.parse_args(argv)

    feed_file = Path(args.feed_file).resolve() if args.feed_file else None
    feed_url = args.feed_url or (None if feed_file else DEFAULT_FEED_URL)
    store = FeedStore(feed_file=feed_file, feed_url=feed_url, cache_ttl_sec=args.cache_ttl)
    handler = DIRLMCPHandler(store)

    if args.transport == "http":
        return serve_http(handler, args.host, args.port)
    return serve_stdio(handler)


if __name__ == "__main__":
    sys.exit(main())
