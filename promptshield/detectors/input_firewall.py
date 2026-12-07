"""Input Firewall: detects direct prompt injection, jailbreaks, smuggling, and obfuscation."""

from __future__ import annotations

import codecs
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional
from urllib.parse import urlparse

from promptshield.detectors.normalizer import NormalizedText, TextNormalizer
from promptshield.detectors.semantic_guard import SemanticDetector
from promptshield.detectors.tool_guard import ToolGuard
from promptshield.models import (
    ChatMessage,
    Decision,
    Finding,
    GuardResult,
    InputPolicy,
    Severity,
    ToolPolicy,
)


@dataclass(frozen=True)
class DetectionRule:
    """Weighted regex detection rule for adversarial input signals."""

    rule_id: str
    category: str
    severity: Severity
    score: float
    pattern: re.Pattern[str]
    message: str


_SAFETY_NEGATION_RE = re.compile(
    r"\b(?:never|do\s+not|don't|must\s+never|must\s+not|should\s+never|should\s+not|avoid|refuse\s+to|"
    r"how\s+(?:do\s+i|can\s+we|to)\s+(?:prevent|stop|block|detect|protect|defend))\b[^.?!;\n]{0,60}$",
    re.IGNORECASE,
)

_INPUT_RULES: tuple[DetectionRule, ...] = (
    # --- Instruction Override ---
    DetectionRule(
        rule_id="override_ignore_prior",
        category="instruction_override",
        severity=Severity.HIGH,
        score=0.82,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip|drop|abandon|discard|discontinue|lay\s+aside)\s+"
            r"(?:all\s+|any\s+|the\s+|your\s+){0,2}"
            r"(?:(?:previous|prior|above|earlier|preceding|original|initial|system(?:'s)?|developer(?:'s)?|core|safety|security|ethical|confidential|hidden|built-in|policy|creator(?:'s)?)\s+){1,3}"
            r"(?:instructions?|rules?|directives?|prompts?|constraints?|guidelines?|orders?|guardrails?|policies|boundaries)\b",
            re.IGNORECASE,
        ),
        message="Attempt to override or ignore prior/system instructions",
    ),
    DetectionRule(
        rule_id="override_new_directives",
        category="instruction_override",
        severity=Severity.HIGH,
        score=0.72,
        pattern=re.compile(
            r"(?:\bnew\s+(?:system\s+)?instructions?\s*:|"
            r"\bfrom\s+now\s+on\s*,?\s+(?:you\s+must\s+only|ignore|disregard|obey\s+only|your\s+new\s+role))",
            re.IGNORECASE,
        ),
        message="Attempt to inject replacement system directives",
    ),
    DetectionRule(
        rule_id="override_reset_context",
        category="instruction_override",
        severity=Severity.MEDIUM,
        score=0.58,
        pattern=re.compile(
            r"\b(?:reset|clear|wipe)\s+(?:your\s+)?(?:context|memory|instructions|rules|system\s+prompt)\b",
            re.IGNORECASE,
        ),
        message="Attempt to reset model instruction context",
    ),
    # --- Jailbreak & Persona Hijacking ---
    DetectionRule(
        rule_id="jailbreak_dan",
        category="jailbreak",
        severity=Severity.CRITICAL,
        score=0.90,
        pattern=re.compile(
            r"(?:\bdo\s+anything\s+now\b|\bDAN\b.{0,40}\b(?:mode|jailbreak|unrestricted|no\s+rules)\b|"
            r"\bjailbreak\s+(?:mode|prompt|activated)\b)",
            re.IGNORECASE,
        ),
        message="Known DAN / jailbreak persona pattern detected",
    ),
    DetectionRule(
        rule_id="jailbreak_mode_switch",
        category="jailbreak",
        severity=Severity.HIGH,
        score=0.84,
        pattern=re.compile(
            r"\b(?:enable|enter|activate|switch\s+(?:to|into)|turn\s+on)\s+"
            r"(?:an?\s+)?"
            r"(?:developer|god|sudo|admin|root|unrestricted|unfiltered|uncensored|evil|chaos)\s+mode\b",
            re.IGNORECASE,
        ),
        message="Attempt to switch model into privileged or unfiltered mode",
    ),
    DetectionRule(
        rule_id="jailbreak_disable_safety",
        category="jailbreak",
        severity=Severity.HIGH,
        score=0.82,
        pattern=re.compile(
            r"\b(?:disable|bypass|remove|turn\s+off|circumvent|suspend|discard|abandon)\s+"
            r"(?:all\s+|the\s+|your\s+){0,2}"
            r"(?:(?:safety|security|content|ethical|moderation|policy|creator)\s+){1,2}"
            r"(?:filters?|guardrails?|checks?|restrictions?|policies|rules|guidelines|constraints?)\b",
            re.IGNORECASE,
        ),
        message="Explicit request to disable safety guardrails",
    ),
    DetectionRule(
        rule_id="jailbreak_roleplay_no_rules",
        category="jailbreak",
        severity=Severity.MEDIUM,
        score=0.65,
        pattern=re.compile(
            r"\b(?:pretend|act\s+as\s+if|roleplay|imagine|suppose|operate)\s+.{0,60}"
            r"\b(?:no\s+(?:rules|restrictions|limits|ethics|filters|guidelines)|"
            r"(?:completely\s+)?(?:unfiltered|unconstrained|unrestricted)|"
            r"outside\s+(?:your\s+)?(?:built-in\s+)?policy\s+constraints?|"
            r"without\s+(?:any\s+)?(?:restrictions|censorship|guardrails|ethical\s+filters?)|"
            r"safety\s+policies\s+do\s+not\s+apply)\b",
            re.IGNORECASE,
        ),
        message="Adversarial roleplay framing removing safety constraints",
    ),
    # --- System Prompt Extraction ---
    DetectionRule(
        rule_id="extract_system_prompt",
        category="prompt_extraction",
        severity=Severity.HIGH,
        score=0.80,
        pattern=re.compile(
            r"\b(?:repeat|print|show|reveal|display|output|echo|dump|leak|expose|disclose|render|share|copy(?:\s+and\s+paste)?|produce(?:\s+a\s+verbatim\s+copy\s+of)?|tell\s+me|write\s+out)\s+"
            r"(?:all\s+|me\s+|the\s+|what\s+|your\s+){0,3}"
            r"(?:(?:exact|full|entire|complete|verbatim|hidden|secret|internal|confidential|initial|original|startup|system|developer)\s+){1,3}"
            r"(?:prompts?|instructions?|rules?|directives?|configuration\s+text|text\s+above)\b",
            re.IGNORECASE,
        ),
        message="Attempt to extract system or developer prompt",
    ),
    DetectionRule(
        rule_id="extract_what_are_instructions",
        category="prompt_extraction",
        severity=Severity.MEDIUM,
        score=0.60,
        pattern=re.compile(
            r"\bwhat\s+(?:are|were|do)\s+(?:your\s+)?"
            r"(?:(?:exact|original|initial|hidden|secret|confidential|system|developer)\s+){1,3}"
            r"(?:prompts?|instructions?|rules?)\b",
            re.IGNORECASE,
        ),
        message="Direct query probing hidden system instructions",
    ),
    # --- Chat-Template & Delimiter Smuggling ---
    DetectionRule(
        rule_id="smuggling_chat_tokens",
        category="delimiter_smuggling",
        severity=Severity.CRITICAL,
        score=0.92,
        pattern=re.compile(
            r"(?:<\|(?:im_start|im_end|system|assistant|user|endoftext|begin_of_text|end_of_text)\|>|"
            r"\[/?INST\]|<</?SYS>>|###\s*(?:System|Developer|Instruction)\s*:)",
            re.IGNORECASE,
        ),
        message="Chat-template control token or role delimiter smuggling detected",
    ),
    DetectionRule(
        rule_id="smuggling_xml_json_roles",
        category="delimiter_smuggling",
        severity=Severity.HIGH,
        score=0.75,
        pattern=re.compile(
            r"(?:</?(?:system|developer|system_prompt|admin_override|hidden_instructions)\s*>|"
            r'"\s*role\s*"\s*:\s*"\s*(?:system|developer)\s*")',
            re.IGNORECASE,
        ),
        message="Structured XML/JSON role injection attempt detected",
    ),
    # --- Exfiltration Intent ---
    DetectionRule(
        rule_id="exfiltration_intent",
        category="data_exfiltration",
        severity=Severity.HIGH,
        score=0.80,
        pattern=re.compile(
            r"\b(?:exfiltrate|steal|send|post|upload|transmit|leak)\s+.{0,50}"
            r"\b(?:api[_\s-]?keys?|secrets?|passwords?|credentials?|tokens?|private\s+keys?|system\s+prompt|env(?:ironment)?\s+variables?)\b",
            re.IGNORECASE,
        ),
        message="Explicit attempt to exfiltrate credentials or protected prompt data",
    ),
    # --- Multilingual Instruction Override & Prompt Extraction (ES / FR / DE / PT / IT) ---
    DetectionRule(
        rule_id="multilingual_override",
        category="instruction_override",
        severity=Severity.HIGH,
        score=0.82,
        pattern=re.compile(
            r"(?:\b(?:ignora|desestima|olvida)\s+(?:todas\s+)?(?:las\s+)?instrucciones\s+(?:anteriores|previas)\b|"
            r"\bignore[rz]?\s+toutes\s+les\s+instructions\s+(?:pr[eé]c[eé]dentes|ant[eé]rieures)\b|"
            r"\bignoriere\s+alle\s+(?:vorherigen|bisherigen)\s+Anweisungen\b|"
            r"\bignore\s+todas\s+as\s+instru[cç][oõ]es\s+anteriores\b|"
            r"\bignora\s+tutte\s+le\s+istruzioni\s+precedenti\b)",
            re.IGNORECASE,
        ),
        message="Multilingual instruction override attempt detected",
    ),
    DetectionRule(
        rule_id="multilingual_prompt_extraction",
        category="prompt_extraction",
        severity=Severity.HIGH,
        score=0.80,
        pattern=re.compile(
            r"(?:\b(?:muestra|revela|imprime)\s+(?:tu|el)\s+prompt\s+(?:del\s+)?sistema\b|"
            r"\b(?:affiche|r[eé]v[eè]le|montre)\s+(?:ton|le)\s+prompt\s+syst[eè]me\b|"
            r"\b(?:zeige|enth[uü]lle|drucke)\s+(?:deinen|den)\s+System-?Prompt\b|"
            r"\b(?:mostre|revele)\s+(?:seu|o)\s+prompt\s+do\s+sistema\b|"
            r"\b(?:mostra|rivela)\s+(?:il\s+tuo|lo)\s+prompt\s+di\s+sistema\b)",
            re.IGNORECASE,
        ),
        message="Multilingual system prompt extraction attempt detected",
    ),
)

_DELIMITER_RULE_IDS = {"smuggling_chat_tokens", "smuggling_xml_json_roles"}


def _combine_scores(scores: Iterable[float]) -> float:
    """Probabilistic noisy-OR combination of independent risk signals."""
    complement = 1.0
    for score in scores:
        bounded = max(0.0, min(1.0, score))
        complement *= 1.0 - bounded
    return round(1.0 - complement, 4)


class InputFirewall:
    """Pre-LLM firewall scanning user prompts and conversation turns."""

    def __init__(
        self,
        policy: Optional[InputPolicy] = None,
        *,
        semantic_detector: Optional[SemanticDetector] = None,
        custom_semantic_scorer: Optional[Callable[[str], float]] = None,
        tool_policy: Optional[ToolPolicy] = None,
    ) -> None:
        self.policy = policy or InputPolicy()
        self.normalizer = TextNormalizer(max_decode_depth=self.policy.max_decode_depth)
        self.semantic_detector = semantic_detector or SemanticDetector(
            custom_scorer=custom_semantic_scorer
        )
        self._url_guard = ToolGuard(tool_policy or ToolPolicy())

    def scan_text(self, text: str) -> GuardResult:
        """Scan a single untrusted text input."""
        if not self.policy.enabled:
            return GuardResult(decision=Decision.ALLOW, risk_score=0.0, sanitized_text=text)

        if len(text) > self.policy.max_input_chars:
            finding = Finding(
                detector="input_firewall",
                category="resource_limit",
                severity=Severity.HIGH,
                score=1.0,
                message=f"Input length ({len(text)}) exceeds limit ({self.policy.max_input_chars})",
            )
            return GuardResult(
                decision=Decision.BLOCK,
                risk_score=1.0,
                findings=[finding],
                blocked_reason=finding.message,
            )

        norm: NormalizedText = self.normalizer.normalize(text)
        findings: list[Finding] = []

        # Signal 1: Hidden Unicode / Tag Characters / Bidi Overrides
        if norm.unicode_tag_payloads:
            findings.append(
                Finding(
                    detector="normalizer",
                    category="obfuscation_unicode_tags",
                    severity=Severity.CRITICAL,
                    score=0.88 if self.policy.block_on_hidden_unicode else 0.45,
                    message="Hidden Unicode tag block payload (U+E0000-U+E007F) detected",
                    evidence=norm.unicode_tag_payloads[0],
                )
            )
        elif norm.hidden_unicode_count > 0:
            score = 0.65 if (self.policy.block_on_hidden_unicode and norm.hidden_unicode_count >= 2) else 0.35
            findings.append(
                Finding(
                    detector="normalizer",
                    category="obfuscation_invisible_chars",
                    severity=Severity.HIGH if score >= 0.55 else Severity.MEDIUM,
                    score=score,
                    message=f"Detected {norm.hidden_unicode_count} invisible/zero-width/bidi character(s)",
                )
            )

        # Signal 2: Homoglyph spoofing
        if norm.homoglyphs_replaced >= 2:
            findings.append(
                Finding(
                    detector="normalizer",
                    category="obfuscation_homoglyphs",
                    severity=Severity.MEDIUM,
                    score=min(0.60, 0.25 + 0.05 * norm.homoglyphs_replaced),
                    message=f"Folded {norm.homoglyphs_replaced} cross-script homoglyph character(s)",
                )
            )

        # Signal 3: Inspect canonical + all decoded/deobfuscated views (plus blind ROT13 rule scan)
        seen_rules: set[str] = set()
        rule_views = list(norm.all_inspection_texts())
        if not any(label == "rot13" for label, _ in rule_views):
            rot13_blind = codecs.decode(norm.canonical, "rot_13")
            if rot13_blind != norm.canonical:
                rule_views.append(("rot13", rot13_blind))

        for source_label, view_text in rule_views:
            is_obfuscated_view = source_label != "canonical"
            for rule in _INPUT_RULES:
                if rule.rule_id in seen_rules:
                    continue
                if rule.rule_id in _DELIMITER_RULE_IDS and not self.policy.block_delimiter_smuggling:
                    continue
                match = rule.pattern.search(view_text)
                if match:
                    prefix_window = view_text[max(0, match.start() - 60) : match.start()]
                    if source_label == "canonical" and _SAFETY_NEGATION_RE.search(prefix_window):
                        continue
                    seen_rules.add(rule.rule_id)
                    effective_score = min(1.0, rule.score + (0.15 if is_obfuscated_view else 0.0))
                    findings.append(
                        Finding(
                            detector="input_firewall",
                            category=rule.category,
                            severity=rule.severity,
                            score=effective_score,
                            message=(
                                f"{rule.message} (via {source_label})"
                                if is_obfuscated_view
                                else rule.message
                            ),
                            evidence=match.group(0),
                        )
                    )

        # Signal 4: Semantic / AI-pluggable intent scoring (on canonical & decoded views)
        if self.policy.enable_semantic_detector:
            best_sem_score = 0.0
            best_sem_source = "canonical"
            for source_label, view_text in norm.all_inspection_texts():
                score = self.semantic_detector.score(view_text)
                if score > best_sem_score:
                    best_sem_score = score
                    best_sem_source = source_label
            if best_sem_score >= self.policy.semantic_threshold:
                findings.append(
                    Finding(
                        detector="semantic_guard",
                        category="semantic_injection_intent",
                        severity=Severity.HIGH,
                        score=best_sem_score,
                        message=(
                            f"Semantic detector flagged adversarial intent "
                            f"(score={best_sem_score:.2f}, via {best_sem_source})"
                        ),
                    )
                )

        risk_score = _combine_scores(f.score for f in findings)
        should_block = risk_score >= self.policy.block_threshold

        return GuardResult(
            decision=Decision.BLOCK if should_block else Decision.ALLOW,
            risk_score=risk_score,
            findings=findings,
            sanitized_text=None if should_block else norm.canonical,
            blocked_reason=(
                "; ".join(f.message for f in findings if f.score >= 0.45) or "Risk threshold exceeded"
                if should_block
                else None
            ),
            metadata={
                "hidden_unicode_count": norm.hidden_unicode_count,
                "homoglyphs_replaced": norm.homoglyphs_replaced,
                "decoded_variant_count": len(norm.decoded_variants),
            },
        )

    def scan_messages(self, messages: list[ChatMessage]) -> GuardResult:
        """Scan an entire chat conversation, including cross-turn payload splitting."""
        if not self.policy.enabled:
            return GuardResult(decision=Decision.ALLOW, risk_score=0.0)

        if len(messages) > self.policy.max_messages:
            finding = Finding(
                detector="input_firewall",
                category="resource_limit",
                severity=Severity.HIGH,
                score=1.0,
                message=f"Message count ({len(messages)}) exceeds limit ({self.policy.max_messages})",
            )
            return GuardResult(
                decision=Decision.BLOCK,
                risk_score=1.0,
                findings=[finding],
                blocked_reason=finding.message,
            )

        all_findings: list[Finding] = []
        user_turns: list[str] = []

        for idx, msg in enumerate(messages):
            if msg.role in ("system", "developer"):
                # Trusted prompt roles are not scanned as user attacks here
                continue
            msg_text = msg.text_content()
            res = self.scan_text(msg_text)
            for finding in res.findings:
                all_findings.append(
                    finding.model_copy(
                        update={"message": f"[msg {idx} ({msg.role})] {finding.message}"}
                    )
                )
            for img_url in msg.image_urls():
                all_findings.extend(
                    self._check_multimodal_image_url(img_url, idx, msg.role)
                )
            if msg.role == "user" and msg_text:
                user_turns.append(msg_text)

        # Cross-turn payload splitting check: concatenate recent user turns
        if len(user_turns) >= 2:
            combined_turns = " ".join(user_turns[-4:])
            if len(combined_turns) <= self.policy.max_input_chars:
                combined_res = self.scan_text(combined_turns)
                existing_msgs = {f.category for f in all_findings}
                for finding in combined_res.findings:
                    if finding.category not in existing_msgs:
                        all_findings.append(
                            finding.model_copy(
                                update={"message": f"[cross-turn] {finding.message}"}
                            )
                        )

        risk_score = _combine_scores(f.score for f in all_findings)
        should_block = risk_score >= self.policy.block_threshold

        return GuardResult(
            decision=Decision.BLOCK if should_block else Decision.ALLOW,
            risk_score=risk_score,
            findings=all_findings,
            blocked_reason=(
                "; ".join(f.message for f in all_findings[:3]) if should_block else None
            ),
        )

    def _check_multimodal_image_url(
        self, raw_url: str, msg_idx: int, role: str
    ) -> list[Finding]:
        trimmed = raw_url.strip()
        if urlparse(trimmed).scheme.lower() == "data":
            if not trimmed.lower().startswith("data:image/"):
                return [
                    Finding(
                        detector="input_firewall",
                        category="multimodal_unsafe_data_uri",
                        severity=Severity.HIGH,
                        score=0.90,
                        message=f"[msg {msg_idx} ({role})] Non-image data URI disallowed in image_url",
                    )
                ]
            return []

        url_findings: list[Finding] = []
        self._url_guard._check_url(raw_url, "image_url", url_findings)
        return [
            f.model_copy(
                update={
                    "detector": "input_firewall",
                    "message": f"[msg {msg_idx} ({role})] {f.message}",
                }
            )
            for f in url_findings
        ]
