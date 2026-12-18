"""Defense-in-depth authorization using authentik forward-auth headers."""

from dataclasses import dataclass
from fastapi import HTTPException, Request, status

from app.config import Settings


@dataclass(frozen=True)
class Caller:
    username: str
    email: str
    groups: set[str]


def _parse_groups(raw: str) -> set[str]:
    """Authentik joins groups with '|' (some proxies use ',')."""
    if not raw:
        return set()
    sep = "|" if "|" in raw else ","
    return {g.strip() for g in raw.split(sep) if g.strip()}


def authorize_request(request: Request, settings: Settings) -> Caller:
    """Verify the request carries an authorized authentik identity."""
    username = request.headers.get("X-authentik-username", "").strip()
    email = request.headers.get("X-authentik-email", "").strip()
    groups = _parse_groups(request.headers.get("X-authentik-groups", ""))

    if not settings.require_auth_headers:
        return Caller(username=username or "local-dev", email=email, groups=groups)

    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentik identity header",
        )

    user_ok = not settings.allowed_users or username in settings.allowed_users
    group_ok = not settings.allowed_groups or bool(groups & settings.allowed_groups)

    if not (user_ok and group_ok):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access restricted to authorized user",
        )

    return Caller(username=username, email=email, groups=groups)
