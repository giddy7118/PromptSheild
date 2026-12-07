"""Structured, secret-safe security audit logging and user behavior monitoring."""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from promptshield.models import BehaviorPolicy, Decision, GuardResult


def _mask_snippet(value: Optional[str], max_len: int = 80) -> Optional[str]:
    if not value:
        return None
    cleaned = " ".join(value.split())
    if len(cleaned) <= max_len:
        return cleaned
    return f"{cleaned[:max_len]}...[truncated]"


class UserBehaviorMonitor:
    """Tracks per-actor security violations over a sliding window and enforces cooldowns."""

    def __init__(
        self,
        policy: Optional[BehaviorPolicy] = None,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.policy = policy or BehaviorPolicy()
        self._clock = clock
        self._lock = threading.Lock()
        self._strikes: dict[str, deque[float]] = {}
        self._cooldowns: dict[str, float] = {}

    def is_blocked(self, actor_id: Optional[str]) -> bool:
        if not self.policy.enabled or not actor_id:
            return False
        now = self._clock()
        with self._lock:
            until = self._cooldowns.get(actor_id)
            if until is None:
                return False
            if now >= until:
                del self._cooldowns[actor_id]
                return False
            return True

    def record(self, actor_id: Optional[str], decision: Decision) -> bool:
        """Record a decision for `actor_id`; returns True if actor entered cooldown."""
        if not self.policy.enabled or not actor_id or decision != Decision.BLOCK:
            return False
        now = self._clock()
        cutoff = now - self.policy.window_seconds
        with self._lock:
            bucket = self._strikes.setdefault(actor_id, deque())
            bucket.append(now)
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.policy.max_strikes:
                self._cooldowns[actor_id] = now + self.policy.cooldown_seconds
                return True
        return False

    def summary(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            active = sum(1 for until in self._cooldowns.values() if now < until)
            return {
                "enabled": self.policy.enabled,
                "tracked_actors": len(self._strikes),
                "active_cooldowns": active,
            }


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
        self._lock = threading.Lock()
        self._decision_counts: Counter[str] = Counter()
        self._stage_counts: Counter[str] = Counter()

    def log_event(
        self,
        *,
        stage: str,
        request_id: str,
        result: GuardResult,
        actor_id: Optional[str] = None,
        policy_version: Optional[str] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        with self._lock:
            self._decision_counts[result.decision.value] += 1
            self._stage_counts[stage] += 1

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
        if actor_id:
            event["actor_id"] = actor_id
        if policy_version:
            event["policy_version"] = policy_version
        if extra:
            event["extra"] = extra

        level = logging.WARNING if result.is_blocked else logging.INFO
        self._logger.log(level, json.dumps(event, ensure_ascii=False))
        return event

    def metrics(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_events": sum(self._decision_counts.values()),
                "decisions": dict(self._decision_counts),
                "stages": dict(self._stage_counts),
            }
