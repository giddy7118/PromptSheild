"""Structured, secret-safe security audit logging."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from promptshield.models import GuardResult


def _mask_snippet(value: Optional[str], max_len: int = 80) -> Optional[str]:
    if not value:
        return None
    cleaned = " ".join(value.split())
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[:max_len]}...[truncated]"


class AuditLogger:
    """Emits structured JSON security events without leaking raw sensitive payloads."""

    def __init__(self, logger_name: str = "promptshield.audit") -> None:
        self._logger = logging.getLogger(logger_name)
        if not self._logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(logging.Formatter("%(message)s"))
            self._logger.addHandler(handler)
            self._logger.setLevel(logging.INFO)
            self._logger.propagate = False

    def log_event(
        self,
        *,
        stage: str,
        request_id: str,
        result: GuardResult,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        event: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "stage": stage,
            "decision": result.decision.value,
            "risk_score": round(result.risk_score, 4),
            "blocked_reason": result.blocked_reason,
            "findings": [
                {
                    "detector": f.detector,
                    "category": f.category,
                    "severity": f.severity.value,
                    "score": round(f.score, 4),
                    "message": f.message,
                    "evidence": _mask_snippet(f.evidence),
                }
                for f in result.findings
            ],
        }
        if extra:
            event["extra"] = extra

        level = logging.WARNING if result.is_blocked else logging.INFO
        self._logger.log(level, json.dumps(event, ensure_ascii=False))
        return event
