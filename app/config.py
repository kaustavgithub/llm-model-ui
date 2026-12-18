"""Runtime configuration loaded from environment variables."""

from dataclasses import dataclass
import os


def _bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _csv_set(name: str, default: str) -> set[str]:
    raw = os.environ.get(name, default)
    return {item.strip() for item in raw.split(",") if item.strip()}


@dataclass(frozen=True)
class Settings:
    """Application settings."""

    models_dir: str
    llm_gate_url: str
    llm_admin_token: str
    dcgm_metrics_url: str
    gitops_repo_url: str
    gitops_branch: str
    gitops_work_dir: str
    gitops_config_path: str
    git_ssh_key_path: str
    git_author_name: str
    git_author_email: str
    allowed_groups: set[str]
    allowed_users: set[str]
    require_auth_headers: bool
    min_free_bytes: int
    hf_token: str
    llama_swap_ui_url: str


def load_settings() -> Settings:
    """Build Settings from the current environment."""
    return Settings(
        models_dir=os.environ.get("MODELS_DIR", "/models/gguf"),
        llm_gate_url=os.environ.get("LLM_GATE_URL", "http://llm:8080").rstrip("/"),
        llm_admin_token=os.environ.get("LLM_ADMIN_TOKEN", "").strip(),
        dcgm_metrics_url=os.environ.get("DCGM_METRICS_URL", "").strip(),
        gitops_repo_url=os.environ.get("GITOPS_REPO_URL", "").strip(),
        gitops_branch=os.environ.get("GITOPS_BRANCH", "main").strip(),
        gitops_work_dir=os.environ.get("GITOPS_WORK_DIR", "/tmp/gitops").strip(),
        gitops_config_path=os.environ.get("GITOPS_CONFIG_PATH", "apps/llm/llama-swap-config.yaml").strip(),
        git_ssh_key_path=os.environ.get("GIT_SSH_KEY_PATH", "/etc/git-secret/ssh-privatekey").strip(),
        git_author_name=os.environ.get("GIT_AUTHOR_NAME", "llm-model-ui").strip(),
        git_author_email=os.environ.get("GIT_AUTHOR_EMAIL", "llm-model-ui@kdcloudtek.com").strip(),
        allowed_groups=_csv_set("ALLOWED_GROUPS", "authentik Admins"),
        allowed_users=_csv_set("ALLOWED_USERS", "kaustav,akadmin"),
        require_auth_headers=_bool("REQUIRE_AUTH_HEADERS", True),
        min_free_bytes=int(os.environ.get("MIN_FREE_BYTES", str(512 * 1024 * 1024))),
        hf_token=os.environ.get("HF_TOKEN", "").strip(),
        llama_swap_ui_url=os.environ.get("LLAMA_SWAP_UI_URL", "https://llm.kdcloudtek.com").strip(),
    )
