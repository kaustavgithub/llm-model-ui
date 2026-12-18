"""FastAPI server for the homelab LLM Model Manager."""

import os
import threading
import time
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.auth import Caller, authorize_request
from app.config import Settings, load_settings
from app.downloads import DownloadManager, fetch_hf_gguf_tree
from app.files import (
    Sha256Cache,
    compute_file_sha256,
    delete_gguf_file,
    list_gguf_files,
    validate_filename,
)
from app.gitops import GitOpsManager, ModelSpec
from app.status import fetch_gpu_metrics, fetch_llm_status, get_disk_usage, unload_models


STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")


class DownloadRequest(BaseModel):
    source_type: str = Field(..., pattern="^(hf|url)$")
    url: str | None = None
    hf_repo: str | None = None
    hf_file: str | None = None
    hf_revision: str = "main"
    save_as: str | None = None
    expected_sha256: str | None = None
    overwrite: bool = False


class ModelUpsertRequest(BaseModel):
    id: str
    name: str = ""
    gpus: list[int]
    gguf_file: str
    mmproj_file: str | None = None
    ctx_size: int = 8192
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    ttl: int | None = None
    extra_args: str = ""
    allow_missing_file: bool = False


class UnloadRequest(BaseModel):
    gpu: int | None = None
    model: str | None = None


class RawYamlRequest(BaseModel):
    raw_yaml: str


class AppState:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        cache_path = os.path.join(os.path.dirname(settings.models_dir.rstrip("/")) or "/tmp", ".sha256-cache.json")
        self.sha_cache = Sha256Cache(cache_path)
        self.downloads = DownloadManager(
            settings.models_dir,
            self.sha_cache,
            min_free_bytes=settings.min_free_bytes,
            hf_token=settings.hf_token,
        )
        self.gitops = GitOpsManager(
            repo_url=settings.gitops_repo_url,
            branch=settings.gitops_branch,
            work_dir=settings.gitops_work_dir,
            config_rel_path=settings.gitops_config_path,
            ssh_key_path=settings.git_ssh_key_path,
            author_name=settings.git_author_name,
            author_email=settings.git_author_email,
            models_dir=settings.models_dir,
        )
        self._cfg_lock = threading.Lock()
        self._cfg_cache: dict[str, Any] | None = None
        self._cfg_at: float = 0.0

    def get_config(self, force: bool = False) -> dict[str, Any]:
        with self._cfg_lock:
            now = time.monotonic()
            if not force and self._cfg_cache is not None and (now - self._cfg_at) < 30.0:
                return self._cfg_cache
            try:
                cfg = self.gitops.read_config()
                cfg["error"] = None
                self._cfg_cache = cfg
                self._cfg_at = now
                return cfg
            except Exception as exc:
                if self._cfg_cache is not None:
                    fallback = dict(self._cfg_cache)
                    fallback["error"] = str(exc)
                    return fallback
                return {"models": [], "referenced_files": {}, "raw_yaml": "", "commit": None, "error": str(exc)}

    def invalidate_config(self) -> None:
        with self._cfg_lock:
            self._cfg_at = 0.0


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or load_settings()
    state = AppState(cfg)
    app = FastAPI(title="Homelab LLM Model Manager")
    app.state.mgr = state

    def require_caller(request: Request) -> Caller:
        return authorize_request(request, cfg)

    @app.get("/healthz")
    def healthz() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/")
    def index(_caller: Caller = Depends(require_caller)) -> FileResponse:
        return FileResponse(os.path.join(STATIC_DIR, "index.html"))

    @app.get("/api/overview")
    def overview(
        refresh: bool = Query(False),
        caller: Caller = Depends(require_caller),
    ) -> dict[str, Any]:
        git_cfg = state.get_config(force=refresh)
        refs = git_cfg.get("referenced_files") or {}
        return {
            "user": {"username": caller.username, "email": caller.email},
            "llama_swap_ui_url": cfg.llama_swap_ui_url,
            "disk": get_disk_usage(cfg.models_dir),
            "gpu": fetch_gpu_metrics(cfg.dcgm_metrics_url),
            "llm": fetch_llm_status(cfg.llm_gate_url, cfg.llm_admin_token),
            "config": git_cfg,
            "files": list_gguf_files(cfg.models_dir, refs, state.sha_cache),
            "downloads": state.downloads.list_jobs(),
        }

    @app.get("/api/live")
    def live_status(_caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        return {
            "disk": get_disk_usage(cfg.models_dir),
            "gpu": fetch_gpu_metrics(cfg.dcgm_metrics_url),
            "llm": fetch_llm_status(cfg.llm_gate_url, cfg.llm_admin_token),
            "downloads": state.downloads.list_jobs(),
        }

    @app.get("/api/hf/files")
    def hf_files(
        repo: str = Query(..., min_length=3),
        revision: str = Query("main"),
        _caller: Caller = Depends(require_caller),
    ) -> dict[str, Any]:
        try:
            files = fetch_hf_gguf_tree(repo, revision, cfg.hf_token)
            return {"repo": repo.strip(), "revision": revision.strip(), "files": files}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"HuggingFace lookup failed: {exc}") from exc

    @app.get("/api/downloads")
    def list_downloads(_caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        return {"downloads": state.downloads.list_jobs()}

    @app.post("/api/downloads")
    def start_download(req: DownloadRequest, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        try:
            job = state.downloads.start_download(
                source_type=req.source_type,
                url=req.url,
                hf_repo=req.hf_repo,
                hf_file=req.hf_file,
                hf_revision=req.hf_revision,
                save_as=req.save_as,
                expected_sha256=req.expected_sha256,
                overwrite=req.overwrite,
            )
            return {"job": job}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/downloads/{job_id}/cancel")
    def cancel_download(job_id: str, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        try:
            return {"job": state.downloads.cancel(job_id)}
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/files/{filename}/hash")
    def hash_file(filename: str, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        try:
            safe_name = validate_filename(filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        target = os.path.join(cfg.models_dir, safe_name)
        if not os.path.isfile(target):
            raise HTTPException(status_code=404, detail=f"File '{safe_name}' not found")
        digest = compute_file_sha256(target)
        st = os.stat(target)
        state.sha_cache.set(safe_name, st.st_size, st.st_mtime_ns, digest)
        return {"name": safe_name, "sha256": digest}

    @app.delete("/api/files/{filename}")
    def remove_file(filename: str, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        git_cfg = state.get_config(force=True)
        refs = git_cfg.get("referenced_files") or {}
        try:
            delete_gguf_file(
                cfg.models_dir,
                filename,
                refs,
                state.downloads.active_targets(),
                state.sha_cache,
            )
            return {"deleted": filename}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (PermissionError, RuntimeError) as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/models/unload")
    def unload(req: UnloadRequest, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        try:
            return unload_models(cfg.llm_gate_url, cfg.llm_admin_token, gpu=req.gpu, model=req.model)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Unload failed: {exc}") from exc

    @app.post("/api/gitops/models")
    def upsert_gitops_model(req: ModelUpsertRequest, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        spec = ModelSpec(
            id=req.id.strip(),
            name=req.name.strip(),
            gpus=req.gpus,
            gguf_file=req.gguf_file.strip(),
            mmproj_file=req.mmproj_file.strip() if req.mmproj_file and req.mmproj_file.strip() else None,
            ctx_size=req.ctx_size,
            cache_type_k=req.cache_type_k,
            cache_type_v=req.cache_type_v,
            ttl=req.ttl,
            extra_args=req.extra_args,
            allow_missing_file=req.allow_missing_file,
        )
        try:
            res = state.gitops.upsert_model(spec)
            state.invalidate_config()
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"GitOps push failed: {exc}") from exc

    @app.delete("/api/gitops/models/{model_id:path}")
    def remove_gitops_model(model_id: str, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        try:
            res = state.gitops.remove_model(model_id)
            state.invalidate_config()
            return res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"GitOps push failed: {exc}") from exc

    @app.put("/api/gitops/raw")
    def save_raw_gitops(req: RawYamlRequest, _caller: Caller = Depends(require_caller)) -> dict[str, Any]:
        try:
            res = state.gitops.save_raw_yaml(req.raw_yaml)
            state.invalidate_config()
            return res
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"GitOps push failed: {exc}") from exc

    return app


app = create_app()
