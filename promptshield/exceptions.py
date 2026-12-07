"""Custom exceptions for PromptShield."""

from __future__ import annotations

from typing import Optional


class PromptShieldError(Exception):
    """Base exception for all PromptShield errors."""


class ConfigurationError(PromptShieldError):
    """Raised when security policy configuration is invalid or unreadable."""


class SecurityBlockError(PromptShieldError):
    """Raised when a request, context chunk, tool call, or output is blocked."""

    def __init__(
        self,
        message: str,
        *,
        stage: str,
        risk_score: float = 1.0,
        categories: Optional[list[str]] = None,
        request_id: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.risk_score = risk_score
        self.categories = categories or []
        self.request_id = request_id
