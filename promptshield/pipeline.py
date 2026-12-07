"""Unified fail-closed security pipeline orchestrating all PromptShield layers."""

from __future__ import annotations

import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar, Union

from promptshield.audit import AuditLogger, UserBehaviorMonitor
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

_TDetector = TypeVar("_TDetector")


class SecurityPipeline:
    """Central enforcement engine for Pre-LLM, RAG, Tool, and Post-LLM checks."""

    def __init__(
        self,
        policy: Optional[Union[SecurityPolicy, str, Path, dict[str, Any]]] = None,
        *,
        audit_logger: Optional[AuditLogger] = None,
        behavior_monitor: Optional[UserBehaviorMonitor] = None,
    ) -> None:
        self._policy_lock = threading.RLock()
        self._policy_source = policy
        self.audit = audit_logger or AuditLogger()
        self._custom_behavior_monitor = behavior_monitor
        self.behavior: Optional[UserBehaviorMonitor] = None
        self._apply_policy(load_policy(policy))

    def _apply_policy(self, loaded: SecurityPolicy) -> None:
        self.policy = loaded
        self.input_firewall = InputFirewall(
            self.policy.input_firewall,
            tool_policy=self.policy.tool_guard,
        )
        self.indirect_guard = IndirectInjectionGuard(self.policy.indirect_guard)
        self.tool_guard = ToolGuard(self.policy.tool_guard)
        self.output_guard = OutputGuard(self.policy.output_guard)

        if self._custom_behavior_monitor is not None:
            self.behavior = self._custom_behavior_monitor
        elif self.behavior is not None and self.behavior.policy == loaded.behavior:
            # Behavior-equivalent reload: preserve existing strikes and active cooldowns
            pass
        elif self.behavior is not None:
            self.behavior.update_policy(loaded.behavior)
        else:
            self.behavior = UserBehaviorMonitor(loaded.behavior)

    def reload_policy(
        self,
        source: Optional[Union[SecurityPolicy, str, Path, dict[str, Any]]] = None,
    ) -> SecurityPolicy:
        """Hot-reload policy from a new source or the originally configured path."""
        target = source if source is not None else self._policy_source
        loaded = load_policy(target)
        with self._policy_lock:
            self._policy_source = target
            self._apply_policy(loaded)
        return loaded

    def new_request_id(self) -> str:
        return uuid.uuid4().hex[:16]

    def _run_fail_closed(
        self,
        *,
        stage: str,
        request_id: str,
        detector_attr: str,
        fn: Callable[[Any], GuardResult],
        actor_id: Optional[str] = None,
    ) -> GuardResult:
        with self._policy_lock:
            fail_closed = self.policy.fail_closed
            policy_version = self.policy.policy_version
            behavior = self.behavior
            detector = getattr(self, detector_attr)

        if actor_id and behavior is not None and behavior.is_blocked(actor_id):
            cooldown_res = GuardResult(
                decision=Decision.BLOCK,
                risk_score=1.0,
                findings=[
                    Finding(
                        detector="behavior_monitor",
                        category="actor_rate_cooldown",
                        severity=Severity.HIGH,
                        score=1.0,
                        message="Actor temporarily blocked due to repeated security violations",
                    )
                ],
                blocked_reason="Actor temporarily blocked due to repeated security violations",
            )
            self.audit.log_event(
                stage=stage,
                request_id=request_id,
                result=cooldown_res,
                actor_id=actor_id,
                policy_version=policy_version,
            )
            return cooldown_res

        internal_error = False
        try:
            result = fn(detector)
        except Exception as exc:
            if not fail_closed:
                raise
            internal_error = True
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

        entered_cooldown = False
        if not internal_error and behavior is not None:
            entered_cooldown = behavior.record(actor_id, result.decision)
        extra = {"entered_cooldown": True} if entered_cooldown else None
        self.audit.log_event(
            stage=stage,
            request_id=request_id,
            result=result,
            actor_id=actor_id,
            policy_version=policy_version,
            extra=extra,
        )
        return result

    def check_input_text(
        self,
        text: str,
        *,
        request_id: Optional[str] = None,
        actor_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="input_firewall",
            request_id=rid,
            actor_id=actor_id,
            detector_attr="input_firewall",
            fn=lambda fw: fw.scan_text(text),
        )

    def check_messages(
        self,
        messages: list[ChatMessage],
        *,
        request_id: Optional[str] = None,
        actor_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="input_firewall",
            request_id=rid,
            actor_id=actor_id,
            detector_attr="input_firewall",
            fn=lambda fw: fw.scan_messages(messages),
        )

    def check_untrusted_context(
        self,
        content: str,
        *,
        source: str = "external_document",
        request_id: Optional[str] = None,
        actor_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="indirect_guard",
            request_id=rid,
            actor_id=actor_id,
            detector_attr="indirect_guard",
            fn=lambda guard: guard.inspect(content, source=source),
        )

    def prepare_system_prompt(self, system_prompt: str) -> tuple[str, Optional[str]]:
        """Inject a canary token into system_prompt if enabled."""
        with self._policy_lock:
            enabled = (
                self.policy.output_guard.enabled and self.policy.output_guard.enable_canary_tokens
            )
        if not enabled:
            return system_prompt, None
        canary = generate_canary_token()
        return inject_canary_into_prompt(system_prompt, canary), canary

    def check_tool_call(
        self,
        tool_call: ToolCallRequest,
        *,
        session_tainted: bool = False,
        request_id: Optional[str] = None,
        actor_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="tool_guard",
            request_id=rid,
            actor_id=actor_id,
            detector_attr="tool_guard",
            fn=lambda tg: tg.validate(tool_call, session_tainted=session_tainted),
        )

    def check_output(
        self,
        output_text: str,
        *,
        system_prompt: Optional[str] = None,
        canary_token: Optional[str] = None,
        request_id: Optional[str] = None,
        actor_id: Optional[str] = None,
    ) -> GuardResult:
        rid = request_id or self.new_request_id()
        return self._run_fail_closed(
            stage="output_guard",
            request_id=rid,
            actor_id=actor_id,
            detector_attr="output_guard",
            fn=lambda og: og.scan(
                output_text,
                system_prompt=system_prompt,
                canary_token=canary_token,
            ),
        )

    def check_tool_call_leaks(
        self,
        arguments: dict[str, Any],
        *,
        system_prompt: Optional[str] = None,
        canary_token: Optional[str] = None,
        request_id: Optional[str] = None,
        actor_id: Optional[str] = None,
    ) -> tuple[GuardResult, dict[str, Any]]:
        """Scan string values inside tool-call arguments for secrets, PII, canary, or prompt leaks."""
        rid = request_id or self.new_request_id()
        sanitized_holder: dict[str, Any] = {"args": arguments}

        def _scan_args(og: OutputGuard) -> GuardResult:
            if not og.policy.enabled:
                return GuardResult(decision=Decision.ALLOW, risk_score=0.0)

            all_findings: list[Finding] = []
            leaves: list[str] = []
            redacted_any = False

            def _walk(node: Any) -> tuple[Any, Optional[GuardResult]]:
                nonlocal redacted_any
                if isinstance(node, str):
                    leaves.append(node)
                    res = og.scan(
                        node,
                        system_prompt=system_prompt,
                        canary_token=canary_token,
                    )
                    if res.is_blocked:
                        return node, res
                    if res.decision == Decision.REDACT and res.sanitized_text is not None:
                        redacted_any = True
                        all_findings.extend(res.findings)
                        return res.sanitized_text, None
                    return node, None
                if isinstance(node, list):
                    out_list = []
                    for item in node:
                        sanitized_item, blocked_res = _walk(item)
                        if blocked_res is not None:
                            return node, blocked_res
                        out_list.append(sanitized_item)
                    return out_list, None
                if isinstance(node, dict):
                    out_dict: dict[str, Any] = {}
                    for k, v in node.items():
                        sanitized_val, blocked_res = _walk(v)
                        if blocked_res is not None:
                            return node, blocked_res
                        out_dict[k] = sanitized_val
                    return out_dict, None
                return node, None

            sanitized_tree, blocked = _walk(arguments)
            if blocked is not None:
                return blocked

            # Catch leaks split across multiple tool arguments
            if len(leaves) > 1:
                combined_res = og.scan(
                    "\n".join(leaves),
                    system_prompt=system_prompt,
                    canary_token=canary_token,
                )
                if combined_res.is_blocked:
                    return combined_res

            sanitized_holder["args"] = sanitized_tree
            if redacted_any and all_findings:
                return GuardResult(
                    decision=Decision.REDACT,
                    risk_score=max(f.score for f in all_findings),
                    findings=all_findings,
                )
            return GuardResult(decision=Decision.ALLOW, risk_score=0.0)

        res = self._run_fail_closed(
            stage="output_guard",
            request_id=rid,
            actor_id=actor_id,
            detector_attr="output_guard",
            fn=_scan_args,
        )
        return res, sanitized_holder["args"]

    def get_metrics(self) -> dict[str, Any]:
        with self._policy_lock:
            version = self.policy.policy_version
            behavior = self.behavior
        return {
            "policy_version": version,
            "audit": self.audit.metrics(),
            "behavior": behavior.summary() if behavior is not None else {},
        }
