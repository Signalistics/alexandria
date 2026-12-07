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


class LLMTimeout(LLMError):
    """Model server timed out before completing the request."""


class LLMCancelled(AlexandriaError):
    """In-flight LLM request was cancelled cooperatively by job control."""


class ReviewError(AlexandriaError):
    """Review gate or change-application error."""


class StaleChange(ReviewError):
    """Target unit changed version or status after the change was decided."""
