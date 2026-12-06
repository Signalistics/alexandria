"""Domain exception hierarchy for Alexandria."""

from __future__ import annotations


class AlexandriaError(Exception):
    """Base error for all Alexandria operations."""


class ConfigError(AlexandriaError):
    """Invalid or missing configuration."""


class AuthError(AlexandriaError):
    """Caller failed authentication."""


class ForbiddenError(AlexandriaError):
    """Authenticated caller lacks permission for an action."""


class StoreError(AlexandriaError):
    """Storage, index, or lock failure."""


class LLMError(AlexandriaError):
    """Model server or structured-output failure."""


class LLMTruncated(LLMError):
    """Model output was truncated at token limit."""
