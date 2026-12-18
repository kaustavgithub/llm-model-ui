"""GitOps management for apps/llm/llama-swap-config.yaml."""

from dataclasses import dataclass
import io
import os
import re
import shlex
import shutil
import subprocess
import threading
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.scalarstring import DoubleQuotedScalarString, LiteralScalarString

from app.files import validate_filename


GITHUB_KNOWN_HOST = (
    "github.com ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl\n"
)
MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")
VAR_SAFE_RE = re.compile(r"[^A-Za-z0-9_]+")


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096
    return y


@dataclass
class ModelSpec:
    id: str
    name: str
    gpus: list[int]
    gguf_file: str
    mmproj_file: str | None = None
    ctx_size: int = 8192
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    ttl: int | None = None
    extra_args: str = ""
    aliases: dict[str, dict[str, Any]] | None = None
    allow_missing_file: bool = False


def parse_cmd(cmd: str) -> dict[str, Any]:
    """Extract gguf_file, mmproj_file, ctx_size, cache types, and extra flags from `cmd`."""
    tokens = shlex.split(cmd or "")
    gguf_file = ""
    mmproj_file = None
    ctx_size = 8192
    cache_k = "q8_0"
    cache_v = "q8_0"
    extra: list[str] = []

    i = 0
    while i < len(tokens):
        tok = tokens[i]
        nxt = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok == "${server}" and i == 0:
            i += 1
        elif tok == "--model" and nxt:
            gguf_file = os.path.basename(nxt)
            i += 2
        elif tok == "--mmproj" and nxt:
            mmproj_file = os.path.basename(nxt)
            i += 2
        elif tok == "--ctx-size" and nxt and nxt.isdigit():
            ctx_size = int(nxt)
            i += 2
        elif tok == "--cache-type-k" and nxt:
            cache_k = nxt
            i += 2
        elif tok == "--cache-type-v" and nxt:
            cache_v = nxt
            i += 2
        else:
            extra.append(tok)
            i += 1

    return {
        "gguf_file": gguf_file,
        "mmproj_file": mmproj_file,
        "ctx_size": ctx_size,
        "cache_type_k": cache_k,
        "cache_type_v": cache_v,
        "extra_args": " ".join(extra),
    }


def build_cmd(spec: ModelSpec) -> LiteralScalarString:
    """Build a llama-swap `cmd` block matching homelab conventions."""
    line1 = f"${{server}} --model ${{dir}}/{spec.gguf_file}"
    if spec.mmproj_file:
        line1 += f" --mmproj ${{dir}}/{spec.mmproj_file}"
    line2 = (
        f"--ctx-size {spec.ctx_size} "
        f"--cache-type-k {spec.cache_type_k} --cache-type-v {spec.cache_type_v}"
    )
    if spec.extra_args.strip():
        lines = [line1, line2, spec.extra_args.strip()]
    else:
        lines = [line1, line2]
    return LiteralScalarString("\n".join(lines) + "\n")


def _extract_gpus(entry: dict[str, Any]) -> list[int]:
    meta = entry.get("metadata") or {}
    gpus = meta.get("gpus")
    if isinstance(gpus, list) and gpus:
        return sorted({int(g) for g in gpus})
    env_str = " ".join(str(x) for x in (entry.get("env") or []))
    found = []
    if "${gpu0}" in env_str:
        found.append(0)
    if "${gpu1}" in env_str:
        found.append(1)
    return found or [1]


def _cuda_env(gpus: list[int]) -> CommentedSeq:
    parts = [f"${{gpu{g}}}" for g in sorted(gpus)]
    seq = CommentedSeq([DoubleQuotedScalarString(f"CUDA_VISIBLE_DEVICES={','.join(parts)}")])
    seq.fa.set_flow_style()
    return seq


def _flow_list(items: list[int]) -> CommentedSeq:
    seq = CommentedSeq(items)
    seq.fa.set_flow_style()
    return seq


def _flow_map(mapping: dict[str, Any]) -> CommentedMap:
    m = CommentedMap(mapping)
    m.fa.set_flow_style()
    return m


def _rebuild_matrix(doc: CommentedMap) -> None:
    """Keep routing.router.settings.matrix in sync with `models` and `metadata.gpus`."""
    models: CommentedMap = doc.get("models") or CommentedMap()
    routing = doc.get("routing")
    if not isinstance(routing, dict):
        return
    matrix = (((routing.get("router") or {}).get("settings") or {}).get("matrix"))
    if not isinstance(matrix, dict):
        return

    old_vars: dict[str, str] = dict(matrix.get("vars") or {})
    id_to_var = {model_id: var for var, model_id in old_vars.items() if model_id in models}
    used_vars = set(id_to_var.values())

    new_vars = CommentedMap()
    gpu0_vars: list[str] = []
    gpu1_vars: list[str] = []
    both_vars: list[str] = []

    for model_id, entry in models.items():
        var = id_to_var.get(model_id)
        if not var:
            base = VAR_SAFE_RE.sub("_", model_id).strip("_") or "m"
            if not base[0].isalpha():
                base = f"m_{base}"
            candidate = base
            n = 2
            while candidate in used_vars:
                candidate = f"{base}_{n}"
                n += 1
            var = candidate
            used_vars.add(var)
        new_vars[var] = DoubleQuotedScalarString(model_id)

        gpus = _extract_gpus(entry)
        if gpus == [0]:
            gpu0_vars.append(var)
        elif gpus == [1]:
            gpu1_vars.append(var)
        else:
            both_vars.append(var)

    matrix["vars"] = new_vars
    sets = matrix.get("sets")
    if not isinstance(sets, CommentedMap):
        sets = CommentedMap()
        matrix["sets"] = sets

    if gpu1_vars and gpu0_vars:
        sets["small"] = DoubleQuotedScalarString(
            f"({' | '.join(gpu1_vars)}) & ({' | '.join(gpu0_vars)})"
        )
    elif gpu1_vars:
        sets["small"] = DoubleQuotedScalarString(" | ".join(gpu1_vars))
    elif gpu0_vars:
        sets["small"] = DoubleQuotedScalarString(" | ".join(gpu0_vars))
    elif "small" in sets:
        del sets["small"]

    if both_vars:
        sets["big"] = DoubleQuotedScalarString(" | ".join(both_vars))
    elif "big" in sets:
        del sets["big"]


def parse_config_document(raw_yaml: str) -> dict[str, Any]:
    """Parse llama-swap-config.yaml into structured models and file references."""
    y = _yaml()
    doc = y.load(raw_yaml) or {}
    models_map = doc.get("models") or {}
    parsed_models: list[dict[str, Any]] = []
    referenced_files: dict[str, list[str]] = {}

    for model_id, entry in models_map.items():
        if not isinstance(entry, dict):
            continue
        cmd = str(entry.get("cmd") or "")
        cmd_info = parse_cmd(cmd)
        gpus = _extract_gpus(entry)
        filters = entry.get("filters") or {}
        aliases = filters.get("setParamsByID") if isinstance(filters, dict) else None

        for fname in (cmd_info["gguf_file"], cmd_info["mmproj_file"]):
            if fname:
                referenced_files.setdefault(fname, [])
                if model_id not in referenced_files[fname]:
                    referenced_files[fname].append(model_id)

        parsed_models.append(
            {
                "id": str(model_id),
                "name": str(entry.get("name") or model_id),
                "gpus": gpus,
                "gguf_file": cmd_info["gguf_file"],
                "mmproj_file": cmd_info["mmproj_file"],
                "ctx_size": cmd_info["ctx_size"],
                "cache_type_k": cmd_info["cache_type_k"],
                "cache_type_v": cmd_info["cache_type_v"],
                "ttl": entry.get("ttl"),
                "extra_args": cmd_info["extra_args"],
                "aliases": list(aliases.keys()) if isinstance(aliases, dict) else [],
                "raw_cmd": cmd,
            }
        )

    return {
        "models": parsed_models,
        "referenced_files": referenced_files,
        "raw_yaml": raw_yaml,
    }


def apply_upsert_to_yaml(raw_yaml: str, spec: ModelSpec) -> str:
    """Insert or update a model in `raw_yaml` and rebuild the routing matrix."""
    if not MODEL_ID_RE.match(spec.id):
        raise ValueError("Model ID must match ^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")
    gpus = sorted({int(g) for g in spec.gpus})
    if not gpus or any(g not in (0, 1) for g in gpus):
        raise ValueError("gpus must be a non-empty subset of [0, 1]")
    gguf = validate_filename(spec.gguf_file)
    mmproj = validate_filename(spec.mmproj_file) if spec.mmproj_file else None
    if spec.ctx_size < 512 or spec.ctx_size > 1048576:
        raise ValueError("ctx_size must be between 512 and 1048576")
    for ct in (spec.cache_type_k, spec.cache_type_v):
        if ct not in ("f16", "q8_0", "q4_0", "q5_0", "q5_1", "q4_1"):
            raise ValueError(f"Unsupported KV cache type '{ct}'")
    if spec.ttl is not None and spec.ttl <= 0:
        raise ValueError("ttl must be positive seconds")

    clean_spec = ModelSpec(
        id=spec.id,
        name=spec.name.strip() or spec.id,
        gpus=gpus,
        gguf_file=gguf,
        mmproj_file=mmproj,
        ctx_size=spec.ctx_size,
        cache_type_k=spec.cache_type_k,
        cache_type_v=spec.cache_type_v,
        ttl=spec.ttl,
        extra_args=spec.extra_args,
        aliases=spec.aliases,
    )

    y = _yaml()
    doc: CommentedMap = y.load(raw_yaml)
    if not isinstance(doc, CommentedMap) or "models" not in doc:
        raise ValueError("Invalid llama-swap-config.yaml: missing 'models' mapping")
    models: CommentedMap = doc["models"]

    existing = models.get(clean_spec.id)
    entry = CommentedMap()
    entry["name"] = DoubleQuotedScalarString(clean_spec.name)
    entry["env"] = _cuda_env(gpus)

    existing_filters = existing.get("filters") if isinstance(existing, dict) else None
    meta_dict: dict[str, Any] = {"gpus": _flow_list(gpus)}
    if clean_spec.aliases or existing_filters:
        meta_dict["base"] = DoubleQuotedScalarString(clean_spec.id)
    entry["metadata"] = _flow_map(meta_dict)

    if clean_spec.aliases is not None:
        if clean_spec.aliases:
            fmap = CommentedMap()
            sp = CommentedMap()
            for alias_name, params in clean_spec.aliases.items():
                sp[DoubleQuotedScalarString(alias_name)] = _flow_map(params)
            fmap["setParamsByID"] = sp
            entry["filters"] = fmap
    elif existing_filters:
        entry["filters"] = existing_filters

    if clean_spec.ttl is not None:
        entry["ttl"] = int(clean_spec.ttl)

    entry["cmd"] = build_cmd(clean_spec)
    models[DoubleQuotedScalarString(clean_spec.id) if clean_spec.id not in models else clean_spec.id] = entry

    _rebuild_matrix(doc)

    buf = io.StringIO()
    y.dump(doc, buf)
    return buf.getvalue()


def apply_remove_to_yaml(raw_yaml: str, model_id: str) -> str:
    """Remove `model_id` from `raw_yaml` and rebuild the routing matrix."""
    y = _yaml()
    doc: CommentedMap = y.load(raw_yaml)
    if not isinstance(doc, CommentedMap) or "models" not in doc:
        raise ValueError("Invalid llama-swap-config.yaml: missing 'models' mapping")
    models: CommentedMap = doc["models"]
    if model_id not in models:
        raise KeyError(f"Model '{model_id}' not found in llama-swap-config.yaml")
    del models[model_id]
    _rebuild_matrix(doc)
    buf = io.StringIO()
    y.dump(doc, buf)
    return buf.getvalue()


class GitOpsManager:
    """Thread-safe GitOps reader/writer for `apps/llm/llama-swap-config.yaml`."""

    def __init__(
        self,
        *,
        repo_url: str,
        branch: str,
        work_dir: str,
        config_rel_path: str,
        ssh_key_path: str,
        author_name: str,
        author_email: str,
        models_dir: str,
    ) -> None:
        self.repo_url = repo_url
        self.branch = branch
        self.work_dir = work_dir
        self.config_rel_path = config_rel_path
        self.ssh_key_path = ssh_key_path
        self.author_name = author_name
        self.author_email = author_email
        self.models_dir = models_dir
        self._lock = threading.Lock()
        self._ssh_ready = False

    def _git_env(self) -> dict[str, str]:
        env = os.environ.copy()
        if self.ssh_key_path and os.path.exists(self.ssh_key_path):
            ssh_dir = "/tmp/.ssh"
            key_copy = os.path.join(ssh_dir, "id_ed25519")
            known_hosts = os.path.join(ssh_dir, "known_hosts")
            os.makedirs(ssh_dir, mode=0o700, exist_ok=True)
            shutil.copyfile(self.ssh_key_path, key_copy)
            os.chmod(key_copy, 0o600)
            if not os.path.exists(known_hosts):
                with open(known_hosts, "w", encoding="utf-8") as fh:
                    fh.write(GITHUB_KNOWN_HOST)
                os.chmod(known_hosts, 0o644)
            env["GIT_SSH_COMMAND"] = (
                f"ssh -i {key_copy} -o IdentitiesOnly=yes "
                f"-o StrictHostKeyChecking=yes -o UserKnownHostsFile={known_hosts}"
            )
        return env

    def _run_git(self, args: list[str], cwd: str | None = None) -> str:
        res = subprocess.run(
            ["git", *args],
            cwd=cwd or self.work_dir,
            env=self._git_env(),
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or res.stdout.strip() or f"git {' '.join(args)} failed")
        return res.stdout

    def _sync_unlocked(self) -> None:
        if not self.repo_url:
            raise RuntimeError("GITOPS_REPO_URL is not configured")
        git_dir = os.path.join(self.work_dir, ".git")
        if not os.path.isdir(git_dir):
            os.makedirs(os.path.dirname(self.work_dir) or "/tmp", exist_ok=True)
            self._run_git(
                ["clone", "--depth", "1", "--branch", self.branch, self.repo_url, self.work_dir],
                cwd="/tmp",
            )
            self._run_git(["config", "user.name", self.author_name])
            self._run_git(["config", "user.email", self.author_email])
        else:
            self._run_git(["fetch", "origin", self.branch, "--depth", "1"])
            self._run_git(["reset", "--hard", f"origin/{self.branch}"])

    def _config_file(self) -> str:
        return os.path.join(self.work_dir, self.config_rel_path)

    def read_config(self) -> dict[str, Any]:
        with self._lock:
            self._sync_unlocked()
            with open(self._config_file(), "r", encoding="utf-8") as fh:
                raw = fh.read()
            head = self._run_git(["rev-parse", "--short", "HEAD"]).strip()
        parsed = parse_config_document(raw)
        parsed["commit"] = head
        return parsed

    def _commit_and_push_unlocked(self, new_yaml: str, commit_msg: str) -> dict[str, Any]:
        cfg_path = self._config_file()
        with open(cfg_path, "w", encoding="utf-8") as fh:
            fh.write(new_yaml)
        diff = self._run_git(["diff", "--", self.config_rel_path])
        if not diff.strip():
            head = self._run_git(["rev-parse", "--short", "HEAD"]).strip()
            return {"changed": False, "commit": head, "diff": ""}
        self._run_git(["add", self.config_rel_path])
        self._run_git(["commit", "-m", commit_msg])
        self._run_git(["push", "origin", self.branch])
        head = self._run_git(["rev-parse", "--short", "HEAD"]).strip()
        return {"changed": True, "commit": head, "diff": diff}

    def _apply_edit(self, transform, commit_msg: str) -> dict[str, Any]:
        with self._lock:
            for attempt in range(2):
                self._sync_unlocked()
                with open(self._config_file(), "r", encoding="utf-8") as fh:
                    raw = fh.read()
                new_yaml = transform(raw)
                try:
                    return self._commit_and_push_unlocked(new_yaml, commit_msg)
                except RuntimeError as exc:
                    if attempt == 0 and ("non-fast-forward" in str(exc) or "fetch first" in str(exc)):
                        continue
                    raise

    def upsert_model(self, spec: ModelSpec) -> dict[str, Any]:
        if not spec.allow_missing_file:
            gguf_path = os.path.join(self.models_dir, validate_filename(spec.gguf_file))
            if not os.path.isfile(gguf_path):
                raise FileNotFoundError(f"GGUF file '{spec.gguf_file}' does not exist in {self.models_dir}")
            if spec.mmproj_file:
                mm_path = os.path.join(self.models_dir, validate_filename(spec.mmproj_file))
                if not os.path.isfile(mm_path):
                    raise FileNotFoundError(f"mmproj file '{spec.mmproj_file}' does not exist in {self.models_dir}")
        return self._apply_edit(
            lambda raw: apply_upsert_to_yaml(raw, spec),
            f"llm: register/update {spec.id} in llama-swap-config",
        )

    def remove_model(self, model_id: str) -> dict[str, Any]:
        return self._apply_edit(
            lambda raw: apply_remove_to_yaml(raw, model_id),
            f"llm: remove {model_id} from llama-swap-config",
        )

    def save_raw_yaml(self, raw_text: str) -> dict[str, Any]:
        y = _yaml()
        doc = y.load(raw_text)
        if not isinstance(doc, dict) or not isinstance(doc.get("models"), dict):
            raise ValueError("Invalid YAML: top-level 'models' mapping is required")
        normalized = raw_text if raw_text.endswith("\n") else raw_text + "\n"
        return self._apply_edit(
            lambda _raw: normalized,
            "llm: update llama-swap-config.yaml via model UI",
        )
