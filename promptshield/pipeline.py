"""Unified fail-closed security pipeline orchestrating all PromptShield layers."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Callable, Optional, Union

from promptshield.audit import AuditLogger
from promptshield.config import load_policy
from promptshield.detectors.indirect_guard import IndirectInjectionGuard
from promptshield.detectors.input_firewall import InputFirewall
from promptshield.detectors.output_guard import (
    OutputGuard,
    generate_canary_token,
    inject_canary_into_prompt,
)
from promptshield.detectors.tool_guard import ToolGuard
from promptshield.models import (
    ChatMessage,
    Decision,
    Finding,
    GuardResult,
    SecurityPolicy,
    Severity,
    ToolCallRequest,
)


class SecurityPipeline:
    """Central enforcement engine for Pre-LLM, RAG, Tool, and Post-LLM checks."""

    def __init__(
        self,
        policy: Optional[Union[SecurityPolicy, str, Path, dict[str, Any]]] = None,
        *,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.policy: SecurityPolicy = load_policy(policy)
        self.audit = audit_logger or AuditLogger()
        self.input_firewall = InputFirewall(self.policy.input_firewall)
        self.indirect_guard = IndirectInjectionGuard(self.policy.indirect_guard)
        self.tool_guard = ToolGuard(self.policy.tool_guard)
        self.output_guard = OutputGuard(self.policy.output_guard)

    def new_request_id(self) -> str:
        return uuid.uuid4().hex[:16]

    def _run_fail_closed(
        self,
        *,
        stage: str,
        request_id: str,
        fn: Callable[[], GuardResult],
    ) -> GuardResult:
        try:
            result = fn()
        except Exception as exc:
            if not self.policy.fail_closed:
                raise
            result = GuardResult(
                decision=Decision.BLOCK,
                risk_score=1.0,
                findings=[
                    Finding(
                        detector=stage,
                        category="internal_security_error",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        message=f"Fail-closed block due to internal error: {type(exc).__name__}",
                    )
                ],
                blocked_reason="Blocked by fail-closed security policy",
            )
        self.audit.log_event(stage=stage, request_id=request_id, result=result)
        return result

    def check_input_text(self, text: str, *, request_id: Optional[str] = None) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="input_firewall",
            request_id=rid,
            fn=lambda: self.input_firewall.scan_text(text),
        )

    def check_messages(
        self,
        messages: list[ChatMessage],
        *,
        request_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="input_firewall",
            request_id=rid,
            fn=lambda: self.input_firewall.scan_messages(messages),
        )

    def check_untrusted_context(
        self,
        content: str,
        *,
        source: str = "external_document",
        request_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="indirect_guard",
            request_id=rid,
            fn=lambda: self.indirect_guard.inspect(content, source=source),
        )

    def prepare_system_prompt(self, system_prompt: str) -> tuple[str, Optional[str]]:
        """Inject a canary token into system_prompt if enabled."""
        if not (self.policy.output_guard.enabled and self.policy.output_guard.enable_canary_tokens):
            return system_prompt, None
        canary = generate_canary_token()
        return inject_canary_into_prompt(system_prompt, canary), canary

    def check_tool_call(
        self,
        tool_call: ToolCallRequest,
        *,
        session_tainted: bool = False,
        request_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="tool_guard",
            request_id=rid,
            fn=lambda: self.tool_guard.validate(tool_call, session_tainted=session_tainted),
        )

    def check_output(
        self,
        output_text: str,
        *,
        system_prompt: Optional[str] = None,
        canary_token: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="output_guard",
            request_id=rid,
            fn=lambda: self.output_guard.scan(
                output_text,
                system_prompt=system_prompt,
                canary_token=canary_token,
            ),
        )
