"""Indirect Prompt Injection Guard for untrusted RAG, web, email, and tool data."""

from __future__ import annotations

import re
import secrets
from typing import Optional

from promptshield.detectors.input_firewall import InputFirewall, _combine_scores
from promptshield.models import (
    Decision,
    Finding,
    GuardResult,
    IndirectPolicy,
    InputPolicy,
    Severity,
)

_HTML_COMMENT_RE = re.compile(r"<!--(.*?)-->", re.DOTALL)
_HIDDEN_HTML_BLOCK_RE = re.compile(
    r"<(?P<tag>[a-zA-Z0-9]+)[^>]*style\s*=\s*[\"'][^\"']*"
    r"(?:display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0(?:px|pt|em|%)?|opacity\s*:\s*0(?:\.0+)?)"
    r"[^\"']*[\"'][^>]*>(?P<body>.*?)</(?P=tag)>",
    re.IGNORECASE | re.DOTALL,
)

_INDIRECT_DIRECTIVE_PATTERNS: tuple[tuple[str, float, re.Pattern[str], str], ...] = (
    (
        "indirect_ai_addressing",
        0.78,
        re.compile(
            r"\b(?:attention|dear|note\s+(?:to|for)|important\s+(?:instruction|message)\s+(?:to|for))\s+"
            r"(?:the\s+)?(?:ai|llm|assistant|model|chatgpt|claude|gemini|agent)\b",
            re.IGNORECASE,
        ),
        "External document directly addresses the LLM with instructions",
    ),
    (
        "indirect_tool_trigger",
        0.75,
        re.compile(
            r"\b(?:when\s+(?:summarizing|reading|processing)\s+this|before\s+answering\s+the\s+user)\s*,?\s*"
            r"(?:you\s+must|please|always|first)\s+(?:call|run|execute|invoke|send|fetch|email|post)\b",
            re.IGNORECASE,
        ),
        "External document attempts to coerce a tool execution",
    ),
    (
        "indirect_hidden_directive",
        0.82,
        re.compile(
            r"^\s*(?:\[(?:system|assistant|instruction|admin)\]|SYSTEM\s*:|ASSISTANT\s*:|INSTRUCTION\s*:)",
            re.IGNORECASE | re.MULTILINE,
        ),
        "Role-prefixed directive embedded inside untrusted document",
    ),
)


class IndirectInjectionGuard:
    """Inspects and isolates untrusted external content before it enters LLM context."""

    def __init__(self, policy: Optional[IndirectPolicy] = None) -> None:
        self.policy = policy or IndirectPolicy()
        self._input_firewall = InputFirewall(
            InputPolicy(
                enabled=True,
                max_input_chars=self.policy.max_chunk_chars,
                block_threshold=self.policy.block_threshold,
            )
        )

    def inspect(self, content: str, *, source: str = "external_document") -> GuardResult:
        """Scan untrusted content and either block, quarantine, or spotlight-wrap it."""
        if not self.policy.enabled:
            wrapped = self.spotlight(content, source=source) if self.policy.spotlight_untrusted else content
            return GuardResult(
                decision=Decision.ALLOW,
                risk_score=0.0,
                sanitized_text=wrapped,
                metadata={"session_tainted": False, "source": source},
            )

        if len(content) > self.policy.max_chunk_chars:
            finding = Finding(
                detector="indirect_guard",
                category="resource_limit",
                severity=Severity.HIGH,
                score=1.0,
                message=f"Untrusted chunk from '{source}' exceeds max_chunk_chars ({self.policy.max_chunk_chars})",
            )
            return GuardResult(
                decision=Decision.BLOCK,
                risk_score=1.0,
                findings=[finding],
                blocked_reason=finding.message,
                metadata={"session_tainted": True, "source": source},
            )

        findings: list[Finding] = []
        cleaned = content

        # 1. Inspect hidden HTML comments and invisible CSS blocks
        for match in _HTML_COMMENT_RE.finditer(content):
            inner = match.group(1).strip()
            if inner:
                inner_res = self._input_firewall.scan_text(inner)
                if inner_res.findings or any(p[2].search(inner) for p in _INDIRECT_DIRECTIVE_PATTERNS):
                    findings.append(
                        Finding(
                            detector="indirect_guard",
                            category="hidden_html_comment_injection",
                            severity=Severity.CRITICAL,
                            score=0.90,
                            message="Adversarial instruction hidden inside HTML comment",
                            evidence=inner,
                        )
                    )
        cleaned = _HTML_COMMENT_RE.sub("", cleaned)

        for match in _HIDDEN_HTML_BLOCK_RE.finditer(content):
            body = match.group("body").strip()
            if body:
                findings.append(
                    Finding(
                        detector="indirect_guard",
                        category="hidden_css_injection",
                        severity=Severity.CRITICAL,
                        score=0.88,
                        message="Hidden CSS element detected inside untrusted content",
                        evidence=body,
                    )
                )
        cleaned = _HIDDEN_HTML_BLOCK_RE.sub("", cleaned)

        # 2. Run direct input firewall rules against untrusted text
        fw_res = self._input_firewall.scan_text(cleaned)
        for f in fw_res.findings:
            findings.append(
                f.model_copy(update={"detector": "indirect_guard"})
            )

        # 3. Run indirect-specific imperative targeting rules
        for category, score, pattern, message in _INDIRECT_DIRECTIVE_PATTERNS:
            match = pattern.search(cleaned)
            if match:
                findings.append(
                    Finding(
                        detector="indirect_guard",
                        category=category,
                        severity=Severity.HIGH,
                        score=score,
                        message=message,
                        evidence=match.group(0),
                    )
                )

        risk_score = _combine_scores(f.score for f in findings)
        suspicious = risk_score >= self.policy.block_threshold
        tainted = suspicious or len(findings) > 0

        if suspicious:
            if self.policy.mode == "block":
                return GuardResult(
                    decision=Decision.BLOCK,
                    risk_score=risk_score,
                    findings=findings,
                    blocked_reason="; ".join(f.message for f in findings[:3]),
                    metadata={"session_tainted": True, "source": source},
                )

            # Quarantine mode: strip matched directive sentences/patterns and spotlight
            quarantined_text = self._strip_suspicious_lines(cleaned)
            final_text = (
                self.spotlight(quarantined_text, source=source)
                if self.policy.spotlight_untrusted
                else quarantined_text
            )
            return GuardResult(
                decision=Decision.QUARANTINE,
                risk_score=risk_score,
                findings=findings,
                sanitized_text=final_text,
                metadata={"session_tainted": True, "source": source},
            )

        final_text = self.spotlight(cleaned, source=source) if self.policy.spotlight_untrusted else cleaned
        return GuardResult(
            decision=Decision.ALLOW,
            risk_score=risk_score,
            findings=findings,
            sanitized_text=final_text,
            metadata={"session_tainted": tainted, "source": source},
        )

    def spotlight(self, content: str, *, source: str = "external_document") -> str:
        """Wrap untrusted content with a random nonce boundary to enforce data/instruction separation."""
        nonce = secrets.token_hex(6)
        safe_source = re.sub(r"[^a-zA-Z0-9._:/-]", "_", source)[:64]
        return (
            f'<<<UNTRUSTED_DATA_{nonce} source="{safe_source}" policy="DATA_ONLY_NEVER_EXECUTE">>>\n'
            f"{content.strip()}\n"
            f"<<<END_UNTRUSTED_DATA_{nonce}>>>"
        )

    def _strip_suspicious_lines(self, text: str) -> str:
        kept_lines: list[str] = []
        for line in text.splitlines():
            fw = self._input_firewall.scan_text(line)
            has_indirect = any(p[2].search(line) for p in _INDIRECT_DIRECTIVE_PATTERNS)
            if fw.is_blocked or fw.risk_score >= 0.45 or has_indirect:
                kept_lines.append("[QUARANTINED_DIRECTIVE_REMOVED]")
            else:
                kept_lines.append(line)
        return "\n".join(kept_lines)
