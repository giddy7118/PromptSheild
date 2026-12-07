"""Core data models for PromptShield requests, verdicts, findings, and policies."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


class Decision(str, Enum):
    """Final enforcement action taken by a guard or pipeline stage."""

    ALLOW = "allow"
    REDACT = "redact"
    QUARANTINE = "quarantine"
    BLOCK = "block"


class Severity(str, Enum):
    """Severity level for an individual security finding."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Finding(BaseModel):
    """Individual detection signal emitted by a security detector."""

    detector: str
    category: str
    severity: Severity
    score: float = Field(ge=0.0, le=1.0)
    message: str
    evidence: Optional[str] = None  # Redacted/truncated snippet only


class GuardResult(BaseModel):
    """Result returned by a single security layer or pipeline stage."""

    decision: Decision
    risk_score: float = Field(ge=0.0, le=1.0, default=0.0)
    findings: list[Finding] = Field(default_factory=list)
    sanitized_text: Optional[str] = None
    blocked_reason: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_blocked(self) -> bool:
        return self.decision == Decision.BLOCK


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message representation (supports text, multimodal parts, and None)."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: Optional[Union[str, list[dict[str, Any]]]] = ""
    name: Optional[str] = None
    tool_call_id: Optional[str] = None

    def text_content(self) -> str:
        """Extract concatenated text from string or multimodal content parts."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type", "")).lower()
            if item_type in ("text", "input_text", "") and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item.get("input_text"), str):
                parts.append(item["input_text"])
        return "\n".join(parts)

    def image_urls(self) -> list[str]:
        """Extract image_url targets from multimodal content parts."""
        if not isinstance(self.content, list):
            return []
        urls: list[str] = []
        for item in self.content:
            if not isinstance(item, dict):
                continue
            img = item.get("image_url")
            if isinstance(img, dict) and isinstance(img.get("url"), str):
                urls.append(img["url"])
            elif isinstance(img, str):
                urls.append(img)
        return urls


class ToolCallRequest(BaseModel):
    """Normalized representation of an LLM-requested tool invocation."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    id: Optional[str] = None


class ToolRule(BaseModel):
    """Allowlist policy for a single permitted tool."""

    allowed_args: list[str] = Field(default_factory=list)
    required_args: list[str] = Field(default_factory=list)
    url_args: list[str] = Field(default_factory=list)
    path_args: list[str] = Field(default_factory=list)
    command_args: list[str] = Field(default_factory=list)
    max_arg_length: int = 2048
    sensitive: bool = False


class InputPolicy(BaseModel):
    """Policy governing the Input Firewall and normalizer."""

    enabled: bool = True
    max_input_chars: int = 16000
    max_messages: int = 64
    block_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    max_decode_depth: int = 2
    block_on_hidden_unicode: bool = True
    block_delimiter_smuggling: bool = True
    enable_semantic_detector: bool = True
    semantic_threshold: float = Field(default=0.68, ge=0.0, le=1.0)


class IndirectPolicy(BaseModel):
    """Policy governing untrusted external RAG/web/document content."""

    enabled: bool = True
    mode: Literal["block", "quarantine"] = "block"
    block_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    spotlight_untrusted: bool = True
    max_chunk_chars: int = 24000


class ToolPolicy(BaseModel):
    """Policy governing LLM tool/function call validation."""

    enabled: bool = True
    default_deny: bool = True
    strict_arg_allowlist: bool = True
    block_sensitive_when_tainted: bool = True
    resolve_dns_for_ssrf: bool = True
    fail_closed_on_dns_error: bool = False
    allowed_url_ports: list[int] = Field(default_factory=lambda: [80, 443])
    allowed_url_domains: list[str] = Field(default_factory=list)
    blocked_url_domains: list[str] = Field(
        default_factory=lambda: ["localhost", "metadata.google.internal"]
    )
    allowed_path_prefixes: list[str] = Field(default_factory=list)
    tools: dict[str, ToolRule] = Field(default_factory=dict)


class OutputPolicy(BaseModel):
    """Policy governing Post-LLM output and data leak protection."""

    enabled: bool = True
    pii_action: Literal["block", "redact"] = "redact"
    secret_action: Literal["block", "redact"] = "block"
    enable_canary_tokens: bool = True
    block_system_prompt_leak: bool = True
    system_prompt_overlap_threshold: float = Field(default=0.35, ge=0.05, le=1.0)
    block_markdown_exfiltration: bool = True
    allowed_image_domains: list[str] = Field(default_factory=list)


class BehaviorPolicy(BaseModel):
    """Policy governing user/actor anomaly tracking and strike-based blocking."""

    enabled: bool = True
    max_strikes: int = Field(default=5, ge=1)
    window_seconds: int = Field(default=300, ge=10)
    cooldown_seconds: int = Field(default=300, ge=10)


class SecurityPolicy(BaseModel):
    """Top-level PromptShield security policy configuration."""

    policy_version: str = "1.0.0"
    fail_closed: bool = True
    input_firewall: InputPolicy = Field(default_factory=InputPolicy)
    indirect_guard: IndirectPolicy = Field(default_factory=IndirectPolicy)
    tool_guard: ToolPolicy = Field(default_factory=ToolPolicy)
    output_guard: OutputPolicy = Field(default_factory=OutputPolicy)
    behavior: BehaviorPolicy = Field(default_factory=BehaviorPolicy)
