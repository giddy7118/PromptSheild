"""Tool-Call Guard: enforces strict allowlisting, SSRF, path traversal, and taint rules."""

from __future__ import annotations

import ipaddress
import posixpath
import re
import socket
from typing import Optional
from urllib.parse import unquote, urlparse

from promptshield.models import (
    Decision,
    Finding,
    GuardResult,
    Severity,
    ToolCallRequest,
    ToolPolicy,
)

_SHELL_META_RE = re.compile(r"(?:[;&|`$><\r\n]|\$\()")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_SENSITIVE_PATH_RE = re.compile(
    r"(?:(?:^|/)(?:"
    r"\.env(?:\.|$)|\.ssh(?:/|$)|\.aws(?:/|$)|\.git(?:/|$)|\.kube(?:/|$)|"
    r"\.npmrc$|\.pypirc$|id_rsa(?:\.pub)?$|id_ed25519(?:\.pub)?$|"
    r"etc/passwd$|etc/shadow$"
        r")|^/*(?:"
    r"proc/(?:self|\d+)(?:/|$)|sys(?:/|$)|dev(?:/|$)"
    r"))",
    re.IGNORECASE,
)


def _is_blocked_ip(host: str) -> bool:
    """Check whether a host string represents an unsafe/internal IP address.

    Handles standard IPv4/IPv6, IPv4-mapped IPv6, decimal integers, hex integers,
    and POSIX/BSD octal or shorthand IPv4 forms (e.g., 0177.0.0.1, 127.1, 0x7f.0.0.1).
    """
    stripped = host.strip("[]")
    if not stripped:
        return False

    if stripped.isdigit():
        try:
            ip = ipaddress.ip_address(int(stripped))
            return _ip_is_internal(ip)
        except ValueError:
            return True

    if stripped.lower().startswith("0x") and "." not in stripped:
        try:
            ip = ipaddress.ip_address(int(stripped, 16))
            return _ip_is_internal(ip)
        except ValueError:
            return True

    # POSIX inet_aton catches octal (0177.0.0.1), shorthand (127.1), and mixed-radix IPv4
    try:
        packed = socket.inet_aton(stripped)
        return _ip_is_internal(ipaddress.IPv4Address(packed))
    except OSError:
        pass

    try:
        ip = ipaddress.ip_address(stripped)
        return _ip_is_internal(ip)
    except ValueError:
        return False


def _ip_is_internal(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return _ip_is_internal(ip.ipv4_mapped)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _host_matches_domain(host: str, domain: str) -> bool:
    host_l = host.lower().rstrip(".")
    dom_l = domain.lower().rstrip(".")
    return host_l == dom_l or host_l.endswith(f".{dom_l}")


def _decode_path_bounded(raw_path: str, max_passes: int = 2) -> str:
    current = raw_path
    for _ in range(max_passes):
        decoded = unquote(current)
        if decoded == current:
            break
        current = decoded
    return current


class ToolGuard:
    """Validates LLM-requested tool calls before execution."""

    def __init__(self, policy: Optional[ToolPolicy] = None) -> None:
        self.policy = policy or ToolPolicy()

    def validate(
        self,
        tool_call: ToolCallRequest,
        *,
        session_tainted: bool = False,
    ) -> GuardResult:
        if not self.policy.enabled:
            return GuardResult(decision=Decision.ALLOW, risk_score=0.0)

        findings: list[Finding] = []
        rule = self.policy.tools.get(tool_call.name)

        # 1. Default-deny tool allowlist
        if rule is None:
            if self.policy.default_deny:
                finding = Finding(
                    detector="tool_guard",
                    category="unlisted_tool",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Tool '{tool_call.name}' is not in the security allowlist",
                )
                return GuardResult(
                    decision=Decision.BLOCK,
                    risk_score=1.0,
                    findings=[finding],
                    blocked_reason=finding.message,
                )
            return GuardResult(decision=Decision.ALLOW, risk_score=0.0)

        # 2. Taint-based privilege escalation block
        if session_tainted and rule.sensitive and self.policy.block_sensitive_when_tainted:
            finding = Finding(
                detector="tool_guard",
                category="tainted_sensitive_tool",
                severity=Severity.CRITICAL,
                score=1.0,
                message=(
                    f"Sensitive tool '{tool_call.name}' blocked because session contains "
                    "suspicious untrusted content"
                ),
            )
            return GuardResult(
                decision=Decision.BLOCK,
                risk_score=1.0,
                findings=[finding],
                blocked_reason=finding.message,
            )

        args = tool_call.arguments

        # 3. Required & allowed argument checks
        for req in rule.required_args:
            if req not in args or args[req] is None or args[req] == "":
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="missing_required_arg",
                        severity=Severity.HIGH,
                        score=0.90,
                        message=f"Missing required argument '{req}' for tool '{tool_call.name}'",
                    )
                )

        if rule.allowed_args or self.policy.strict_arg_allowlist:
            allowed_set = set(rule.allowed_args)
            for key in args:
                if key not in allowed_set:
                    findings.append(
                        Finding(
                            detector="tool_guard",
                            category="unexpected_arg",
                            severity=Severity.HIGH,
                            score=0.90,
                            message=f"Disallowed argument '{key}' for tool '{tool_call.name}'",
                        )
                    )

        # 4. General argument bounds, type checks, & null-byte check
        typed_string_args = set(rule.url_args) | set(rule.path_args) | set(rule.command_args)
        for key, value in args.items():
            if key in typed_string_args and not isinstance(value, str):
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="invalid_arg_type",
                        severity=Severity.HIGH,
                        score=0.95,
                        message=f"Argument '{key}' must be a string, got {type(value).__name__}",
                    )
                )
                continue

            str_val = value if isinstance(value, str) else str(value)
            if "\x00" in str_val:
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="null_byte_injection",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        message=f"Null byte detected in argument '{key}'",
                    )
                )
            if len(str_val) > rule.max_arg_length:
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="arg_length_exceeded",
                        severity=Severity.HIGH,
                        score=0.85,
                        message=(
                            f"Argument '{key}' length ({len(str_val)}) exceeds limit ({rule.max_arg_length})"
                        ),
                    )
                )

        # 5. SSRF checks for URL arguments
        for url_arg in rule.url_args:
            if url_arg in args and isinstance(args[url_arg], str):
                self._check_url(args[url_arg], url_arg, findings)

        # 6. Path traversal checks for path arguments
        for path_arg in rule.path_args:
            if path_arg in args and isinstance(args[path_arg], str):
                self._check_path(args[path_arg], path_arg, findings)

        # 7. Command/shell injection checks for command arguments
        for cmd_arg in rule.command_args:
            if cmd_arg in args and isinstance(args[cmd_arg], str):
                self._check_command(args[cmd_arg], cmd_arg, findings)

        if findings:
            max_score = max(f.score for f in findings)
            return GuardResult(
                decision=Decision.BLOCK,
                risk_score=max_score,
                findings=findings,
                blocked_reason="; ".join(f.message for f in findings[:3]),
            )

        return GuardResult(decision=Decision.ALLOW, risk_score=0.0)

    def _check_url(self, raw_url: str, arg_name: str, findings: list[Finding]) -> None:
        if _CONTROL_CHAR_RE.search(raw_url):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="url_control_chars",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Control characters disallowed in URL argument '{arg_name}'",
                )
            )
            return

        try:
            parsed = urlparse(raw_url.strip())
            parsed_port = parsed.port
        except Exception:
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="invalid_url",
                    severity=Severity.HIGH,
                    score=0.95,
                    message=f"Malformed URL in argument '{arg_name}'",
                )
            )
            return

        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="ssrf_disallowed_scheme",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Disallowed URL scheme '{parsed.scheme}' in '{arg_name}'",
                )
            )
            return

        effective_port = parsed_port if parsed_port is not None else (443 if scheme == "https" else 80)
        if self.policy.allowed_url_ports and effective_port not in self.policy.allowed_url_ports:
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="ssrf_disallowed_port",
                    severity=Severity.HIGH,
                    score=0.95,
                    message=f"Disallowed port {effective_port} in URL argument '{arg_name}'",
                )
            )
            return

        if parsed.username or parsed.password:
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="ssrf_userinfo_smuggling",
                    severity=Severity.HIGH,
                    score=0.95,
                    message=f"URL userinfo credentials disallowed in '{arg_name}'",
                )
            )
            return

        host = parsed.hostname
        if not host:
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="invalid_url_host",
                    severity=Severity.HIGH,
                    score=0.95,
                    message=f"Missing hostname in URL argument '{arg_name}'",
                )
            )
            return

        if _is_blocked_ip(host):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="ssrf_private_ip",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"SSRF blocked: private/loopback/metadata IP '{host}' in '{arg_name}'",
                )
            )
            return

        if host.lower().endswith((".local", ".internal", ".localhost")):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="ssrf_internal_domain",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"SSRF blocked: internal hostname '{host}' in '{arg_name}'",
                )
            )
            return

        for blocked in self.policy.blocked_url_domains:
            if _host_matches_domain(host, blocked):
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="ssrf_blocked_domain",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        message=f"URL host '{host}' is on blocked domain list",
                    )
                )
                return

        if self.policy.allowed_url_domains:
            if not any(_host_matches_domain(host, allowed) for allowed in self.policy.allowed_url_domains):
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="ssrf_domain_not_allowlisted",
                        severity=Severity.HIGH,
                        score=0.95,
                        message=f"URL host '{host}' is not in allowed_url_domains",
                    )
                )
                return

        if self.policy.resolve_dns_for_ssrf:
            self._check_resolved_dns(host, effective_port, arg_name, findings)

    def _check_resolved_dns(
        self,
        host: str,
        port: int,
        arg_name: str,
        findings: list[Finding],
    ) -> None:
        """Resolve hostname to IPs and block if any resolved address is internal/private."""
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except UnicodeError:
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="ssrf_dns_invalid_hostname",
                    severity=Severity.HIGH,
                    score=0.95,
                    message=f"Hostname encoding failed for '{host}' in '{arg_name}'",
                )
            )
            return
        except OSError:
            if self.policy.fail_closed_on_dns_error:
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="ssrf_dns_resolution_failed",
                        severity=Severity.HIGH,
                        score=0.95,
                        message=f"DNS resolution failed for '{host}' in '{arg_name}'",
                    )
                )
            return

        for info in infos:
            sockaddr = info[4]
            if not sockaddr:
                continue
            resolved_ip = str(sockaddr[0]).split("%", 1)[0]
            if _is_blocked_ip(resolved_ip):
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="ssrf_dns_private_ip",
                        severity=Severity.CRITICAL,
                        score=1.0,
                        message=(
                            f"SSRF blocked: host '{host}' resolved to internal IP '{resolved_ip}' in '{arg_name}'"
                        ),
                    )
                )
                return

    def _check_path(self, raw_path: str, arg_name: str, findings: list[Finding]) -> None:
        if _CONTROL_CHAR_RE.search(raw_path):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="path_control_chars",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Control characters rejected in path argument '{arg_name}'",
                )
            )
            return

        decoded_path = _decode_path_bounded(raw_path)
        if "\\" in decoded_path or ".." in decoded_path.split("/") or decoded_path.startswith("~"):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="path_traversal",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Path traversal pattern rejected in '{arg_name}'",
                )
            )
            return

        normalized = posixpath.normpath(decoded_path)
        if normalized.startswith("//"):
            normalized = "/" + normalized.lstrip("/")
        if ".." in normalized.split("/"):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="path_traversal",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Normalized path escapes boundary in '{arg_name}'",
                )
            )
            return

        if _SENSITIVE_PATH_RE.search(normalized):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="sensitive_path_access",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Access to sensitive path blocked in '{arg_name}'",
                )
            )
            return

        if self.policy.allowed_path_prefixes:
            allowed = any(
                normalized == prefix.rstrip("/") or normalized.startswith(prefix.rstrip("/") + "/")
                for prefix in self.policy.allowed_path_prefixes
            )
            if not allowed:
                findings.append(
                    Finding(
                        detector="tool_guard",
                        category="path_outside_sandbox",
                        severity=Severity.HIGH,
                        score=0.95,
                        message=f"Path '{normalized}' is outside allowed_path_prefixes",
                    )
                )

    def _check_command(self, raw_cmd: str, arg_name: str, findings: list[Finding]) -> None:
        if _SHELL_META_RE.search(raw_cmd):
            findings.append(
                Finding(
                    detector="tool_guard",
                    category="command_injection",
                    severity=Severity.CRITICAL,
                    score=1.0,
                    message=f"Shell metacharacters detected in command argument '{arg_name}'",
                )
            )
