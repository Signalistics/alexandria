"""Authentication & role resolution for `none`, `api_keys`, and `proxy` modes."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import re
import secrets
from collections.abc import Callable, Mapping

from ..config import AuthConfig
from ..errors import AuthError
from ..model import ADMIN, EVERYONE, Caller, Role, sha256
from ..text import strip_invisible_and_marks

SESSION_COOKIE = "alexandria_session"
_USER_SLUG = re.compile(r"[^a-z0-9._-]+")


def generate_key() -> str:
    return "ax_" + secrets.token_urlsafe(32)


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def personal_group(name: str | None, *, prefix: str = "user") -> str | None:
    """Return a collision-safe per-caller private ACL group (`user:<id>` or `key:<id>`).

    Clean ASCII usernames (`sam`, `alice.smith`) map deterministically to `user:sam` / `user:alice.smith`.
    Names with stripped punctuation or non-ASCII scripts append a stable hash suffix so distinct
    usernames never collide and non-ASCII users never fall back to `everyone`.
    """
    if not name:
        return None
    cleaned = strip_invisible_and_marks(name, preserve_newlines=False).strip().lower()
    if not cleaned or cleaned == "anonymous":
        return None
    slug = _USER_SLUG.sub("-", cleaned).strip("-")
    if not slug:
        return f"{prefix}:u-{sha256(cleaned)[:12]}"
    if slug != cleaned:
        return f"{prefix}:{slug}-{sha256(cleaned)[:8]}"
    return f"{prefix}:{slug}"


def normalize_caller_groups(
    groups: list[str],
    role: Role,
    *,
    name: str | None = None,
    personal_prefix: str = "user",
) -> list[str]:
    """Strip wildcard/spoofed personal groups, attach caller's own personal group, and grant `*` iff ADMIN."""
    pg = personal_group(name, prefix=personal_prefix)
    cleaned: list[str] = []
    for raw in groups:
        g = strip_invisible_and_marks(raw, preserve_newlines=False).strip()
        if not g or g == ADMIN:
            continue
        # Block external injection of another user's private `user:*` / `key:*` group.
        if (g.startswith("user:") or g.startswith("key:")) and g != pg:
            continue
        cleaned.append(g)
    extras = [pg] if pg else []
    out = list(dict.fromkeys([EVERYONE, *cleaned, *extras]))
    if role == Role.ADMIN:
        out.append(ADMIN)
    return out


def _is_loopback(ip: str | None) -> bool:
    if not ip:
        return False
    if ip in ("testclient", "localhost"):
        return True
    try:
        return ipaddress.ip_address(ip).is_loopback
    except ValueError:
        return False


def _is_trusted_proxy(ip: str | None, trusted: list[str]) -> bool:
    if not ip:
        return False
    if ip in trusted:
        return True
    if ip == "testclient" and ("127.0.0.1" in trusted or "::1" in trusted):
        return True
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return False
    for entry in trusted:
        try:
            if "/" in entry and addr in ipaddress.ip_network(entry, strict=False):
                return True
            if addr == ipaddress.ip_address(entry):
                return True
        except ValueError:
            continue
    return False


def _header(headers: Mapping[str, str], name: str) -> str | None:
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            val = strip_invisible_and_marks(v, preserve_newlines=False).strip()
            return val or None
    return None


def _extract_bearer(headers: Mapping[str, str]) -> str | None:
    auth = _header(headers, "authorization")
    if auth and auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        return tok or None
    return None


KeyLookup = Callable[[str], Caller | None]


class AuthResolver:
    """Resolves HTTP/MCP headers into a `Caller` according to `AuthConfig`."""

    def __init__(self, cfg: AuthConfig) -> None:
        self.cfg = cfg

    def _match_config_key(self, token: str) -> Caller | None:
        for entry in self.cfg.api_keys:
            expected = os.environ.get(entry.key_env, "").strip()
            if expected and hmac.compare_digest(token, expected):
                groups = normalize_caller_groups(entry.groups, entry.role, name=entry.name, personal_prefix="key")
                return Caller(name=entry.name, groups=groups, role=entry.role)
        return None

    def resolve_token(self, token: str, key_lookup: KeyLookup | None = None) -> Caller | None:
        caller = self._match_config_key(token)
        if caller is not None:
            return caller
        if key_lookup is not None:
            return key_lookup(hash_key(token))
        return None

    def resolve_headers(
        self,
        headers: Mapping[str, str],
        *,
        client_ip: str | None = None,
        cookie_token: str | None = None,
        key_lookup: KeyLookup | None = None,
    ) -> Caller:
        if self.cfg.mode == "none":
            if not _is_loopback(client_ip):
                raise AuthError("auth.mode=none only allows loopback clients")
            return Caller(name="local", groups=normalize_caller_groups([], Role.ADMIN, name="local"), role=Role.ADMIN)

        # Bearer API keys work in both `api_keys` and `proxy` modes (for headless agents / MCP).
        token = _extract_bearer(headers) or cookie_token
        if token:
            caller = self.resolve_token(token, key_lookup=key_lookup)
            if caller is not None:
                return caller
            raise AuthError("invalid API key")

        if self.cfg.mode == "proxy":
            pcfg = self.cfg.proxy
            if not _is_trusted_proxy(client_ip, pcfg.trusted_proxies):
                raise AuthError("untrusted proxy client IP")
            user = _header(headers, pcfg.user_header)
            if not user:
                raise AuthError(f"missing proxy identity header {pcfg.user_header}")
            raw_groups = _header(headers, pcfg.groups_header) or ""
            parsed_groups = [
                g.strip() for g in raw_groups.replace(";", ",").split(",") if g.strip() and g.strip() != ADMIN
            ]
            role = pcfg.default_role
            if user in pcfg.admin_users or any(g in pcfg.admin_groups for g in parsed_groups):
                role = Role.ADMIN
            elif any(g in pcfg.reviewer_groups for g in parsed_groups):
                role = Role.REVIEWER
            groups = normalize_caller_groups(parsed_groups, role, name=user, personal_prefix="user")
            return Caller(name=user, groups=groups, role=role)

        raise AuthError("authentication required")
