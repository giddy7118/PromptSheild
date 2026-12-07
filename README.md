# PromptShield

A defense-in-depth Python security layer (Reverse Proxy + SDK) that protects LLM applications against **direct prompt injection**, **jailbreaks**, **obfuscated attacks**, **indirect RAG/web injection**, **tool abuse (SSRF, path traversal, shell injection)**, and **data leaks (PII, secrets, canary & system prompt extraction)**.

For a full walkthrough of how each layer works and how to build/extend it from scratch, read [STEP_BY_STEP_GUIDE.md](file:///home/arindam/Projects/PROMPRSHEILD/STEP_BY_STEP_GUIDE.md).

## Features

- **Text Canonicalizer** ([normalizer.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/detectors/normalizer.py)): Strips zero-width/bidi characters, extracts `U+E0000` Unicode tag payloads, applies NFKC + Cyrillic/Greek homoglyph folding, and decodes Base64, URL, HTML, Hex, leetspeak, and spaced-letter evasions.
- **Input Firewall** ([input_firewall.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/detectors/input_firewall.py)): Multi-signal scoring for instruction overrides, jailbreaks, prompt extraction, chat-template smuggling, and cross-turn payload splitting.
- **Indirect Injection Guard** ([indirect_guard.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/detectors/indirect_guard.py)): Scans untrusted RAG/web chunks for hidden HTML comments, invisible CSS, and AI-targeting directives, then isolates data with random-nonce Spotlighting delimiters.
- **Tool-Call Guard** ([tool_guard.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/detectors/tool_guard.py)): Default-deny tool allowlisting, session taint gating, SSRF blocking (private/loopback/metadata/IPv4-mapped IPv6/integer/hex IPs), path traversal blocking, and shell metacharacter filtering.
- **Output & Data Leak Guard** ([output_guard.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/detectors/output_guard.py)): Canary token traps, n-gram system prompt leakage detection, secret/credential blocking, Luhn-verified PII redaction, and markdown image exfiltration blocking.
- **Fail-Closed Pipeline, SDK & Proxy** ([pipeline.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/pipeline.py), [sdk.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/sdk.py), [fastapi_app.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/proxy/fastapi_app.py), [aiohttp_app.py](file:///home/arindam/Projects/PROMPRSHEILD/promptshield/proxy/aiohttp_app.py)).

## Quick Start

### In-App SDK Usage

```python
from promptshield import PromptShieldGuard

guard = PromptShieldGuard("config/policy.yaml")

outcome = guard.guard_chat(
    messages=[{"role": "user", "content": "Summarize our Q3 metrics."}],
    untrusted_chunks=[{"source": "q3_report.txt", "content": "Revenue grew 15%."}],
    llm_fn=my_llm_callable,
)
print(outcome.response_text)
```

### Run the Reverse Proxy

```bash
# Built-in aiohttp server
python3 -m promptshield.proxy.aiohttp_app

# Or FastAPI + Uvicorn (requires `pip install -e ".[server]"`)
uvicorn promptshield.proxy.fastapi_app:app --host 127.0.0.1 --port 8080
```

### Run Tests

```bash
python3 -m unittest discover -s tests -v
```
