"""GGUF file listing, SHA-256 caching, and safe deletion."""

import hashlib
import json
import os
import re
import threading
from typing import Any


FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*\.gguf$")


def validate_filename(name: str) -> str:
    """Validate that `name` is a safe `.gguf` basename without path traversal."""
    cleaned = name.strip()
    if not cleaned or "/" in cleaned or "\\" in cleaned or ".." in cleaned or not FILENAME_RE.match(cleaned):
        raise ValueError(
            "Filename must match ^[A-Za-z0-9][A-Za-z0-9._-]*\\.gguf$ (no paths or '..')"
        )
    return cleaned


def compute_file_sha256(path: str, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest for a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


class Sha256Cache:
    """Persistent JSON cache of SHA-256 digests keyed by filename, size, and mtime_ns."""

    def __init__(self, cache_path: str) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        try:
            with open(self.cache_path, "r", encoding="utf-8") as fh:
                loaded = json.load(fh)
            if isinstance(loaded, dict):
                self._data = loaded
        except (OSError, ValueError):
            self._data = {}

    def _save(self) -> None:
        try:
            parent = os.path.dirname(self.cache_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            tmp = f"{self.cache_path}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(self._data, fh, indent=2, sort_keys=True)
            os.chmod(tmp, 0o644)
            os.replace(tmp, self.cache_path)
        except OSError:
            pass

    def get(self, name: str, size: int, mtime_ns: int) -> str | None:
        with self._lock:
            entry = self._data.get(name)
            if entry and entry.get("size") == size and entry.get("mtime_ns") == mtime_ns:
                return entry.get("sha256")
            return None

    def set(self, name: str, size: int, mtime_ns: int, sha256: str) -> None:
        with self._lock:
            self._data[name] = {
                "size": size,
                "mtime_ns": mtime_ns,
                "sha256": sha256.lower(),
            }
            self._save()

    def remove(self, name: str) -> None:
        with self._lock:
            if name in self._data:
                del self._data[name]
                self._save()


def list_gguf_files(
    models_dir: str,
    referenced_map: dict[str, list[str]],
    cache: Sha256Cache,
) -> list[dict[str, Any]]:
    """List `.gguf` files in `models_dir` with sizes, mtimes, cached SHA-256, and references."""
    if not os.path.isdir(models_dir):
        return []
    items: list[dict[str, Any]] = []
    for entry in os.scandir(models_dir):
        if not entry.is_file(follow_symlinks=False):
            continue
        if entry.name.startswith(".") or not entry.name.endswith(".gguf"):
            continue
        st = entry.stat(follow_symlinks=False)
        sha = cache.get(entry.name, st.st_size, st.st_mtime_ns)
        refs = referenced_map.get(entry.name, [])
        items.append(
            {
                "name": entry.name,
                "size_bytes": st.st_size,
                "mtime": st.st_mtime,
                "sha256": sha,
                "is_mmproj": ".mmproj." in entry.name or entry.name.startswith("mmproj"),
                "referenced_by": refs,
                "in_use": bool(refs),
            }
        )
    items.sort(key=lambda item: item["name"].lower())
    return items


def delete_gguf_file(
    models_dir: str,
    filename: str,
    referenced_map: dict[str, list[str]],
    active_targets: set[str],
    cache: Sha256Cache,
) -> None:
    """Safely delete an unreferenced GGUF file from `models_dir`."""
    safe_name = validate_filename(filename)
    if safe_name in active_targets:
        raise RuntimeError(f"'{safe_name}' is currently being downloaded")
    refs = referenced_map.get(safe_name, [])
    if refs:
        raise PermissionError(
            f"'{safe_name}' is referenced in llama-swap-config.yaml by: {', '.join(refs)}"
        )
    target = os.path.join(models_dir, safe_name)
    if not os.path.isfile(target):
        raise FileNotFoundError(f"File '{safe_name}' not found")
    os.unlink(target)
    cache.remove(safe_name)
