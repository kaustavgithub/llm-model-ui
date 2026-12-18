"""Unit tests for llm-model-ui."""

import hashlib
import http.server
import os
import threading
import time

from fastapi.testclient import TestClient

from app.config import Settings
from app.downloads import DownloadManager
from app.files import Sha256Cache
from app.gitops import ModelSpec, apply_remove_to_yaml, apply_upsert_to_yaml, parse_config_document
from app.main import create_app
from app.status import parse_dcgm_metrics


SAMPLE_CONFIG = """# header comment
healthCheckTimeout: 300
macros:
  gpu0: "GPU-000"
  gpu1: "GPU-111"
  server: >-
    llama-server --port ${PORT} --host 127.0.0.1
  dir: /models/gguf

models:
  "qwen3:14b":
    name: "Qwen3 14B"
    env: ["CUDA_VISIBLE_DEVICES=${gpu1}"]
    metadata: {gpus: [1]}
    cmd: |
      ${server} --model ${dir}/qwen3-14b.gguf
      --ctx-size 8192 --cache-type-k q8_0 --cache-type-v q8_0

  "qwen2.5vl:7b":
    name: "Qwen2.5-VL 7B"
    env: ["CUDA_VISIBLE_DEVICES=${gpu0}"]
    metadata: {gpus: [0]}
    ttl: 900
    cmd: |
      ${server} --model ${dir}/qwen2.5vl-7b.gguf --mmproj ${dir}/qwen2.5vl-7b.mmproj.gguf
      --ctx-size 32768 --cache-type-k q8_0 --cache-type-v q8_0

  "qwen3.8:27b":
    name: "Qwen3.8 27B"
    env: ["CUDA_VISIBLE_DEVICES=${gpu0},${gpu1}"]
    metadata: {gpus: [0, 1], base: "qwen3.8:27b"}
    filters:
      setParamsByID:
        "qwen3.8-think": {chat_template_kwargs: {enable_thinking: true}}
    ttl: 1800
    cmd: |
      ${server} --model ${dir}/qwen3.8-27b.gguf
      --ctx-size 65536 --cache-type-k q8_0 --cache-type-v q8_0

routing:
  router:
    use: matrix
    settings:
      matrix:
        vars:
          q14: "qwen3:14b"
          vl7: "qwen2.5vl:7b"
          q38: "qwen3.8:27b"
        sets:
          small: "(q14) & (vl7)"
          big: "q38"
"""


def _test_settings(tmp_path, require_auth=True):
    models_dir = tmp_path / "gguf"
    models_dir.mkdir(exist_ok=True)
    return Settings(
        models_dir=str(models_dir),
        llm_gate_url="",
        llm_admin_token="",
        dcgm_metrics_url="",
        gitops_repo_url="",
        gitops_branch="main",
        gitops_work_dir=str(tmp_path / "gitops"),
        gitops_config_path="apps/llm/llama-swap-config.yaml",
        git_ssh_key_path="",
        git_author_name="test",
        git_author_email="test@example.com",
        allowed_groups={"authentik Admins"},
        allowed_users={"kaustav"},
        require_auth_headers=require_auth,
        min_free_bytes=1024,
        hf_token="",
        llama_swap_ui_url="https://llm.kdcloudtek.com",
    )


def test_parse_dcgm_metrics():
    raw = """
# HELP DCGM_FI_DEV_FB_FREE Framebuffer memory free (MiB).
DCGM_FI_DEV_FB_FREE{gpu="1",UUID="GPU-1",modelName="NVIDIA GeForce RTX 3060"} 11796
DCGM_FI_DEV_FB_FREE{gpu="0",UUID="GPU-0",modelName="NVIDIA GeForce RTX 3060"} 11465
DCGM_FI_DEV_FB_USED{gpu="1",UUID="GPU-1",modelName="NVIDIA GeForce RTX 3060"} 115
DCGM_FI_DEV_FB_USED{gpu="0",UUID="GPU-0",modelName="NVIDIA GeForce RTX 3060"} 446
DCGM_FI_DEV_GPU_TEMP{gpu="0",UUID="GPU-0",modelName="NVIDIA GeForce RTX 3060"} 41
"""
    gpus = parse_dcgm_metrics(raw)
    assert len(gpus) == 2
    assert gpus[0]["index"] == 0
    assert gpus[0]["mem_used_mib"] == 446.0
    assert gpus[0]["mem_total_mib"] == 11911.0
    assert gpus[0]["temp_c"] == 41.0
    assert gpus[1]["index"] == 1


def test_gitops_upsert_and_remove_preserves_comments_and_matrix():
    parsed = parse_config_document(SAMPLE_CONFIG)
    assert len(parsed["models"]) == 3
    assert parsed["referenced_files"]["qwen2.5vl-7b.mmproj.gguf"] == ["qwen2.5vl:7b"]

    updated = apply_upsert_to_yaml(
        SAMPLE_CONFIG,
        ModelSpec(
            id="gemma3:12b",
            name="Gemma 3 12B",
            gpus=[1],
            gguf_file="gemma3-12b.gguf",
            ctx_size=16384,
            cache_type_k="q8_0",
            cache_type_v="q8_0",
            ttl=600,
        ),
    )
    assert "# header comment" in updated
    parsed2 = parse_config_document(updated)
    ids = [m["id"] for m in parsed2["models"]]
    assert "gemma3:12b" in ids
    assert 'gemma3_12b: "gemma3:12b"' in updated
    assert "(q14 | gemma3_12b) & (vl7)" in updated

    # Edit existing model with aliases keeps filters
    updated_q38 = apply_upsert_to_yaml(
        updated,
        ModelSpec(
            id="qwen3.8:27b",
            name="Qwen3.8 27B",
            gpus=[0, 1],
            gguf_file="qwen3.8-27b.gguf",
            ctx_size=32768,
            ttl=1800,
        ),
    )
    assert "qwen3.8-think" in updated_q38

    removed = apply_remove_to_yaml(updated_q38, "gemma3:12b")
    assert "gemma3:12b" not in removed
    assert "(q14) & (vl7)" in removed


def test_auth_headers_enforced(tmp_path):
    app = create_app(_test_settings(tmp_path, require_auth=True))
    client = TestClient(app)

    assert client.get("/healthz").status_code == 200
    assert client.get("/api/overview").status_code == 401
    assert (
        client.get(
            "/api/overview",
            headers={"X-authentik-username": "other", "X-authentik-groups": "standard-user"},
        ).status_code
        == 403
    )
    resp = client.get(
        "/api/overview",
        headers={"X-authentik-username": "kaustav", "X-authentik-groups": "authentik Admins|standard-user"},
    )
    assert resp.status_code == 200
    assert resp.json()["user"]["username"] == "kaustav"


def test_delete_file_respects_references_and_traversal(tmp_path):
    cfg = _test_settings(tmp_path, require_auth=False)
    gguf_dir = tmp_path / "gguf"
    (gguf_dir / "qwen3-14b.gguf").write_bytes(b"inuse")
    (gguf_dir / "unused.gguf").write_bytes(b"unused")

    app = create_app(cfg)
    # Inject cached gitops config so delete checks referenced_files
    app.state.mgr._cfg_cache = parse_config_document(SAMPLE_CONFIG)
    app.state.mgr._cfg_at = time.monotonic()
    client = TestClient(app)

    assert client.delete("/api/files/..%2Fetc%2Fpasswd").status_code in (400, 404)
    assert client.delete("/api/files/qwen3-14b.gguf").status_code == 409
    assert client.delete("/api/files/unused.gguf").status_code == 200
    assert not (gguf_dir / "unused.gguf").exists()


def test_download_manager_sha256_verification(tmp_path):
    payload = b"GGUF-TEST-DATA" * 1024
    expected_sha = hashlib.sha256(payload).hexdigest()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()

    try:
        cache = Sha256Cache(str(tmp_path / ".sha256-cache.json"))
        mgr = DownloadManager(str(tmp_path / "gguf"), cache, min_free_bytes=1024)

        # Valid SHA-256 succeeds
        job = mgr.start_download(
            source_type="url",
            url=f"http://127.0.0.1:{port}/test-ok.gguf",
            expected_sha256=expected_sha,
        )
        for _ in range(50):
            cur = mgr.get_job(job["id"])
            if cur["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert cur["status"] == "completed"
        assert cur["verified"] is True
        assert (tmp_path / "gguf" / "test-ok.gguf").read_bytes() == payload

        # Bad SHA-256 fails and removes temp file
        bad_job = mgr.start_download(
            source_type="url",
            url=f"http://127.0.0.1:{port}/test-bad.gguf",
            expected_sha256="0" * 64,
        )
        for _ in range(50):
            cur2 = mgr.get_job(bad_job["id"])
            if cur2["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)
        assert cur2["status"] == "failed"
        assert "SHA-256 mismatch" in cur2["error"]
        assert not (tmp_path / "gguf" / "test-bad.gguf").exists()
    finally:
        srv.shutdown()
