"""Background GGUF downloader with progress tracking, cancel, and SHA-256 verification."""

from dataclasses import asdict, dataclass, field
import hashlib
import os
import re
import threading
import time
from typing import Any
import urllib.parse
import uuid

import httpx

from app.files import Sha256Cache, validate_filename
from app.status import get_disk_usage


HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
CHUNK_SIZE = 1024 * 1024  # 1 MiB


@dataclass
class DownloadJob:
    id: str
    source_type: str  # "hf" | "url"
    url: str
    filename: str
    hf_repo: str | None = None
    hf_file: str | None = None
    hf_revision: str | None = None
    expected_sha256: str | None = None
    actual_sha256: str | None = None
    verified: bool = False
    status: str = "queued"  # queued | downloading | verifying | completed | failed | cancelled
    bytes_downloaded: int = 0
    total_bytes: int | None = None
    speed_bps: float = 0.0
    eta_seconds: float | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    finished_at: float | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.total_bytes and self.total_bytes > 0:
            data["percent"] = round(min(100.0, self.bytes_downloaded / self.total_bytes * 100.0), 1)
        else:
            data["percent"] = 100.0 if self.status == "completed" else 0.0
        return data


def validate_hf_repo(repo: str) -> str:
    cleaned = repo.strip().strip("/")
    if not HF_REPO_RE.match(cleaned) or ".." in cleaned:
        raise ValueError("HuggingFace repo must look like 'owner/repo'")
    return cleaned


def validate_hf_file(path: str) -> str:
    cleaned = path.strip().lstrip("/")
    if not cleaned or ".." in cleaned or "\\" in cleaned or not cleaned.endswith(".gguf"):
        raise ValueError("HuggingFace filename must be a .gguf path without '..'")
    return cleaned


def validate_hf_revision(rev: str) -> str:
    cleaned = (rev or "main").strip()
    if not cleaned or ".." in cleaned or any(c.isspace() for c in cleaned):
        raise ValueError("Invalid HuggingFace revision")
    return cleaned


def normalize_sha256(val: str | None) -> str | None:
    if not val or not val.strip():
        return None
    cleaned = val.strip().lower()
    if not SHA256_RE.match(cleaned):
        raise ValueError("expected_sha256 must be a 64-character hex SHA-256 digest")
    return cleaned


def fetch_hf_gguf_tree(repo: str, revision: str = "main", hf_token: str = "") -> list[dict[str, Any]]:
    """List `.gguf` files in a HuggingFace model repository with sizes and LFS SHA-256."""
    repo_clean = validate_hf_repo(repo)
    rev_clean = validate_hf_revision(revision)
    api_url = f"https://huggingface.co/api/models/{repo_clean}/tree/{urllib.parse.quote(rev_clean, safe='')}?recursive=true"
    headers = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}
    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        resp = client.get(api_url, headers=headers)
        if resp.status_code == 404:
            raise FileNotFoundError(f"HuggingFace repo or revision not found: {repo_clean}@{rev_clean}")
        resp.raise_for_status()
        entries = resp.json()

    files = []
    for item in entries:
        if item.get("type") != "file":
            continue
        path = item.get("path", "")
        if not path.endswith(".gguf"):
            continue
        lfs = item.get("lfs") or {}
        files.append(
            {
                "path": path,
                "name": os.path.basename(path),
                "size_bytes": item.get("size") or lfs.get("size"),
                "sha256": (lfs.get("oid") or "").lower() or None,
            }
        )
    files.sort(key=lambda f: f["path"].lower())
    return files


class DownloadManager:
    """Manages asynchronous GGUF downloads into `models_dir`."""

    def __init__(
        self,
        models_dir: str,
        cache: Sha256Cache,
        min_free_bytes: int = 512 * 1024 * 1024,
        hf_token: str = "",
    ) -> None:
        self.models_dir = models_dir
        self.cache = cache
        self.min_free_bytes = min_free_bytes
        self.hf_token = hf_token
        self._lock = threading.Lock()
        self._jobs: dict[str, DownloadJob] = {}
        self._cancels: dict[str, threading.Event] = {}
        self._cleanup_stale_parts()

    def _cleanup_stale_parts(self) -> None:
        if not os.path.isdir(self.models_dir):
            return
        try:
            for entry in os.scandir(self.models_dir):
                if entry.is_file(follow_symlinks=False) and entry.name.startswith(".tmp.") and entry.name.endswith(".part"):
                    try:
                        os.unlink(entry.path)
                    except OSError:
                        pass
        except OSError:
            pass

    def active_targets(self) -> set[str]:
        with self._lock:
            return {
                j.filename
                for j in self._jobs.values()
                if j.status in ("queued", "downloading", "verifying")
            }

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [j.to_dict() for j in jobs[:30]]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._lock:
            job = self._jobs.get(job_id)
            ev = self._cancels.get(job_id)
            if not job or not ev:
                raise FileNotFoundError(f"Download job '{job_id}' not found")
            if job.status in ("completed", "failed", "cancelled"):
                return job.to_dict()
            ev.set()
            job.status = "cancelled"
            job.error = "Cancelled by user"
            job.finished_at = time.time()
            return job.to_dict()

    def start_download(
        self,
        *,
        source_type: str,
        url: str | None = None,
        hf_repo: str | None = None,
        hf_file: str | None = None,
        hf_revision: str = "main",
        save_as: str | None = None,
        expected_sha256: str | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        sha_clean = normalize_sha256(expected_sha256)
        rev_clean: str | None = None
        repo_clean: str | None = None
        file_clean: str | None = None
        known_size: int | None = None

        if source_type == "hf":
            if not hf_repo or not hf_file:
                raise ValueError("hf_repo and hf_file are required for HuggingFace downloads")
            repo_clean = validate_hf_repo(hf_repo)
            file_clean = validate_hf_file(hf_file)
            rev_clean = validate_hf_revision(hf_revision)
            encoded_file = "/".join(urllib.parse.quote(seg, safe="") for seg in file_clean.split("/"))
            download_url = f"https://huggingface.co/{repo_clean}/resolve/{urllib.parse.quote(rev_clean, safe='')}/{encoded_file}"
            suggested_name = os.path.basename(file_clean)
            if not sha_clean:
                try:
                    for item in fetch_hf_gguf_tree(repo_clean, rev_clean, self.hf_token):
                        if item["path"] == file_clean:
                            sha_clean = item.get("sha256")
                            known_size = item.get("size_bytes")
                            break
                except Exception:
                    pass
        elif source_type == "url":
            if not url or not url.strip():
                raise ValueError("url is required for direct URL downloads")
            download_url = url.strip()
            parsed = urllib.parse.urlsplit(download_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError("URL must be an http:// or https:// URL")
            suggested_name = os.path.basename(urllib.parse.unquote(parsed.path))
        else:
            raise ValueError("source_type must be 'hf' or 'url'")

        target_name = validate_filename(save_as if (save_as and save_as.strip()) else suggested_name)
        final_path = os.path.join(self.models_dir, target_name)

        with self._lock:
            for existing in self._jobs.values():
                if existing.filename == target_name and existing.status in ("queued", "downloading", "verifying"):
                    raise RuntimeError(f"Download for '{target_name}' is already in progress")

        if os.path.exists(final_path) and not overwrite:
            raise FileExistsError(f"'{target_name}' already exists (enable overwrite to replace)")

        if known_size is not None:
            self._ensure_disk_space(known_size)

        job_id = uuid.uuid4().hex[:12]
        job = DownloadJob(
            id=job_id,
            source_type=source_type,
            url=download_url,
            filename=target_name,
            hf_repo=repo_clean,
            hf_file=file_clean,
            hf_revision=rev_clean,
            expected_sha256=sha_clean,
            total_bytes=known_size,
        )
        cancel_event = threading.Event()
        with self._lock:
            self._jobs[job_id] = job
            self._cancels[job_id] = cancel_event

        thread = threading.Thread(
            target=self._run_job,
            args=(job, cancel_event, overwrite),
            daemon=True,
            name=f"dl-{job_id}",
        )
        thread.start()
        return job.to_dict()

    def _ensure_disk_space(self, required_bytes: int) -> None:
        disk = get_disk_usage(self.models_dir)
        free = disk["free_bytes"]
        if required_bytes + self.min_free_bytes > free:
            need_gb = (required_bytes + self.min_free_bytes) / (1024 ** 3)
            free_gb = free / (1024 ** 3)
            raise RuntimeError(
                f"Insufficient disk space on VM 210: need {need_gb:.2f} GiB (incl. buffer), only {free_gb:.2f} GiB free"
            )

    def _run_job(self, job: DownloadJob, cancel_event: threading.Event, overwrite: bool) -> None:
        os.makedirs(self.models_dir, exist_ok=True)
        part_path = os.path.join(self.models_dir, f".tmp.{job.id}.{job.filename}.part")
        final_path = os.path.join(self.models_dir, job.filename)
        headers: dict[str, str] = {}
        if self.hf_token and job.url.startswith("https://huggingface.co/"):
            headers["Authorization"] = f"Bearer {self.hf_token}"

        try:
            job.status = "downloading"
            with httpx.Client(timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0), follow_redirects=True) as client:
                with client.stream("GET", job.url, headers=headers) as resp:
                    resp.raise_for_status()
                    content_length = resp.headers.get("Content-Length")
                    if content_length and content_length.isdigit():
                        total = int(content_length)
                        job.total_bytes = total
                        self._ensure_disk_space(total)

                    if not job.expected_sha256:
                        etag = (resp.headers.get("X-Linked-Etag") or "").strip('"').lower()
                        if SHA256_RE.match(etag):
                            job.expected_sha256 = etag

                    hasher = hashlib.sha256()
                    started = time.monotonic()
                    last_tick = started
                    last_bytes = 0

                    with open(part_path, "wb") as out:
                        for chunk in resp.iter_bytes(chunk_size=CHUNK_SIZE):
                            if cancel_event.is_set():
                                raise InterruptedError("Cancelled by user")
                            if not chunk:
                                continue
                            out.write(chunk)
                            hasher.update(chunk)
                            job.bytes_downloaded += len(chunk)

                            now = time.monotonic()
                            dt = now - last_tick
                            if dt >= 0.4:
                                inst_speed = (job.bytes_downloaded - last_bytes) / dt
                                job.speed_bps = round(inst_speed, 1) if job.speed_bps == 0 else round(0.4 * inst_speed + 0.6 * job.speed_bps, 1)
                                if job.total_bytes and job.speed_bps > 0:
                                    remaining = max(0, job.total_bytes - job.bytes_downloaded)
                                    job.eta_seconds = round(remaining / job.speed_bps, 1)
                                last_tick = now
                                last_bytes = job.bytes_downloaded

            if cancel_event.is_set():
                raise InterruptedError("Cancelled by user")

            job.status = "verifying"
            digest = hasher.hexdigest().lower()
            job.actual_sha256 = digest

            if job.expected_sha256:
                if digest != job.expected_sha256.lower():
                    raise ValueError(
                        f"SHA-256 mismatch: expected {job.expected_sha256}, got {digest}"
                    )
                job.verified = True

            if os.path.exists(final_path) and not overwrite:
                raise FileExistsError(f"'{job.filename}' already exists")

            os.chmod(part_path, 0o644)
            os.replace(part_path, final_path)
            st = os.stat(final_path)
            self.cache.set(job.filename, st.st_size, st.st_mtime_ns, digest)

            job.status = "completed"
            job.eta_seconds = 0.0
            job.finished_at = time.time()
        except InterruptedError:
            job.status = "cancelled"
            job.error = "Cancelled by user"
            job.finished_at = time.time()
            self._unlink_quiet(part_path)
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = time.time()
            self._unlink_quiet(part_path)

    @staticmethod
    def _unlink_quiet(path: str) -> None:
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass
