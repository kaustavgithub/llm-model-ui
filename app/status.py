"""Live status helpers: VM 210 disk, DCGM GPU VRAM metrics, and llm-gate state."""

import os
import re
from typing import Any
import urllib.parse

import httpx


_METRIC_RE = re.compile(
    r'^([a-zA-Z_:][a-zA-Z0-9_:]*)\{([^}]*)\}\s+([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
)
_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def get_disk_usage(path: str) -> dict[str, Any]:
    """Return filesystem capacity, used, and free bytes for `path`."""
    target = path if os.path.exists(path) else os.path.dirname(path) or "/"
    st = os.statvfs(target)
    total = st.f_blocks * st.f_frsize
    free = st.f_bavail * st.f_frsize
    used = total - (st.f_bfree * st.f_frsize)
    return {
        "path": path,
        "total_bytes": total,
        "used_bytes": max(used, 0),
        "free_bytes": free,
        "used_percent": round((used / total * 100.0), 1) if total else 0.0,
    }


def parse_dcgm_metrics(text: str) -> list[dict[str, Any]]:
    """Parse Prometheus metrics from dcgm-exporter into per-GPU summaries."""
    gpus: dict[str, dict[str, Any]] = {}
    wanted = {
        "DCGM_FI_DEV_FB_USED": "mem_used_mib",
        "DCGM_FI_DEV_FB_FREE": "mem_free_mib",
        "DCGM_FI_DEV_GPU_TEMP": "temp_c",
        "DCGM_FI_DEV_GPU_UTIL": "util_pct",
    }

    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        m = _METRIC_RE.match(line)
        if not m:
            continue
        metric_name, raw_labels, raw_val = m.groups()
        if metric_name not in wanted:
            continue
        labels = {k: v for k, v in _LABEL_RE.findall(raw_labels)}
        idx = labels.get("gpu")
        if idx is None:
            continue
        entry = gpus.setdefault(
            idx,
            {
                "index": int(idx) if idx.isdigit() else idx,
                "name": labels.get("modelName", f"GPU {idx}"),
                "uuid": labels.get("UUID", ""),
                "pci_bus_id": labels.get("pci_bus_id", ""),
                "mem_used_mib": 0.0,
                "mem_free_mib": 0.0,
                "mem_total_mib": 0.0,
                "temp_c": None,
                "util_pct": None,
            },
        )
        entry[wanted[metric_name]] = float(raw_val)

    result = []
    for entry in sorted(gpus.values(), key=lambda g: str(g["index"])):
        total = entry["mem_used_mib"] + entry["mem_free_mib"]
        entry["mem_total_mib"] = round(total, 1)
        entry["mem_used_mib"] = round(entry["mem_used_mib"], 1)
        entry["mem_free_mib"] = round(entry["mem_free_mib"], 1)
        entry["mem_used_pct"] = round(entry["mem_used_mib"] / total * 100.0, 1) if total else 0.0
        result.append(entry)
    return result


def fetch_gpu_metrics(dcgm_url: str) -> dict[str, Any]:
    """Fetch and parse DCGM metrics; never raises on transient network failure."""
    if not dcgm_url:
        return {"gpus": [], "error": "DCGM_METRICS_URL not configured"}
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(dcgm_url)
            resp.raise_for_status()
        return {"gpus": parse_dcgm_metrics(resp.text), "error": None}
    except Exception as exc:
        return {"gpus": [], "error": str(exc)}


def _gate_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def fetch_llm_status(gate_url: str, admin_token: str) -> dict[str, Any]:
    """Query llm-gate for running models, GPU assignments, off state, and /v1/models."""
    if not gate_url:
        return {"running": [], "gpus": {}, "off": [], "models": [], "error": "LLM_GATE_URL not configured"}
    headers = _gate_headers(admin_token)
    try:
        with httpx.Client(base_url=gate_url, headers=headers, timeout=5.0) as client:
            gate_resp = client.get("/gate/status")
            gate_resp.raise_for_status()
            gate_data = gate_resp.json()

            models_resp = client.get("/v1/models")
            models_resp.raise_for_status()
            models_data = models_resp.json().get("data", [])

            running_detail = []
            try:
                run_resp = client.get("/running")
                if run_resp.status_code == 200:
                    running_detail = run_resp.json().get("running", [])
            except Exception:
                pass

        return {
            "running": gate_data.get("running", []),
            "running_detail": running_detail,
            "gpus": gate_data.get("gpus", {}),
            "off": gate_data.get("off", []),
            "models": models_data,
            "error": None,
        }
    except Exception as exc:
        return {
            "running": [],
            "running_detail": [],
            "gpus": {},
            "off": [],
            "models": [],
            "error": str(exc),
        }


def unload_models(gate_url: str, admin_token: str, *, gpu: int | None = None, model: str | None = None) -> dict[str, Any]:
    """Ask llm-gate to unload a specific model or all models on a GPU."""
    headers = _gate_headers(admin_token)
    with httpx.Client(base_url=gate_url, headers=headers, timeout=60.0) as client:
        if model:
            encoded = urllib.parse.quote(model, safe="")
            resp = client.post(f"/api/models/unload/{encoded}")
            resp.raise_for_status()
            return {"unloaded": [model]}
        gpu_param = -1 if gpu is None else gpu
        resp = client.post(f"/gate/unload?gpu={gpu_param}")
        resp.raise_for_status()
        return resp.json()
