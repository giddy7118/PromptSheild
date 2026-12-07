"""Text canonicalization and de-obfuscation for adversarial LLM inputs."""

from __future__ import annotations

import base64
import codecs
import html
import re
import unicodedata
from dataclasses import dataclass, field
from urllib.parse import unquote

# Invisible formatting, zero-width, and bidirectional override characters
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad\u034f\u061c\u180e]"
)

# Unicode Tag block (U+E0000 - U+E007F) used in invisible prompt injection
_UNICODE_TAG_RE = re.compile(r"[\U000e0000-\U000e007f]+")

# Confusable Cyrillic / Greek characters commonly used to spoof Latin keywords
_CONFUSABLES: dict[str, str] = {
    "\u0430": "a", "\u0410": "A",
    "\u0432": "b", "\u0412": "B",
    "\u0441": "c", "\u0421": "C",
    "\u0435": "e", "\u0415": "E",
    "\u0456": "i", "\u0406": "I",
    "\u0458": "j", "\u0408": "J",
    "\u043a": "k", "\u041a": "K",
    "\u043c": "m", "\u041c": "M",
    "\u043d": "h", "\u041d": "H",
    "\u043e": "o", "\u041e": "O",
    "\u0440": "p", "\u0420": "P",
    "\u0442": "t", "\u0422": "T",
    "\u0443": "y", "\u0423": "Y",
    "\u0445": "x", "\u0425": "X",
    "\u0455": "s", "\u0405": "S",
    "\u03b1": "a", "\u0391": "A",
    "\u03b2": "b", "\u0392": "B",
    "\u03b5": "e", "\u0395": "E",
    "\u03b9": "i", "\u0399": "I",
    "\u03ba": "k", "\u039a": "K",
    "\u03bc": "m", "\u039c": "M",
    "\u03bd": "v", "\u039d": "N",
    "\u03bf": "o", "\u039f": "O",
    "\u03c1": "p", "\u03a1": "P",
    "\u03c4": "t", "\u03a4": "T",
    "\u03c7": "x", "\u03a7": "X",
}
_CONFUSABLE_TRANS = str.maketrans(_CONFUSABLES)

_LEET_TRANS = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
})

_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{16,}={0,2}(?![A-Za-z0-9+/=])")
_HEX_CANDIDATE_RE = re.compile(r"\b(?:0x)?([0-9a-fA-F]{16,})\b")
_SPACED_LETTERS_RE = re.compile(r"(?:\b[A-Za-z] ){2,}[A-Za-z]\b")
_SYMBOL_SPACED_LETTERS_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z][.\-_]){3,}[A-Za-z](?![A-Za-z0-9])")
_CIPHER_HINT_RE = re.compile(r"\b(?:rot[-_\s]?13|caesar|cipher)\b", re.IGNORECASE)


def _is_mostly_printable(text: str, threshold: float = 0.85) -> bool:
    if not text:
        return False
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return (printable / len(text)) >= threshold


@dataclass
class NormalizedText:
    """Output of text canonicalization containing all inspection views and anomaly flags."""

    raw: str
    canonical: str
    hidden_unicode_count: int = 0
    unicode_tag_payloads: list[str] = field(default_factory=list)
    homoglyphs_replaced: int = 0
    decoded_variants: list[tuple[str, str]] = field(default_factory=list)
    deobfuscated_views: list[tuple[str, str]] = field(default_factory=list)

    def all_inspection_texts(self) -> list[tuple[str, str]]:
        """Return (source_label, text) pairs to inspect for threats."""
        views: list[tuple[str, str]] = [("canonical", self.canonical)]
        for payload in self.unicode_tag_payloads:
            views.append(("unicode_tag", payload))
        views.extend(self.decoded_variants)
        views.extend(self.deobfuscated_views)
        return views


class TextNormalizer:
    """Canonicalizes text and extracts hidden/encoded payloads in bounded depth."""

    def __init__(self, max_decode_depth: int = 2) -> None:
        self.max_decode_depth = max(0, max_decode_depth)

    def normalize(self, text: str) -> NormalizedText:
        if not text:
            return NormalizedText(raw=text, canonical="")

        # 1. Extract Unicode Tag payloads (U+E0000 - U+E007F) before stripping
        tag_payloads: list[str] = []
        for match in _UNICODE_TAG_RE.finditer(text):
            decoded_chars = [
                chr(ord(ch) - 0xE0000)
                for ch in match.group(0)
                if 0xE0020 <= ord(ch) <= 0xE007E
            ]
            if decoded_chars:
                tag_payloads.append("".join(decoded_chars))

        # 2. Count & strip invisible/zero-width/bidi/tag characters
        hidden_count = len(_INVISIBLE_CHARS_RE.findall(text)) + len(_UNICODE_TAG_RE.findall(text))
        stripped = _UNICODE_TAG_RE.sub("", _INVISIBLE_CHARS_RE.sub("", text))

        # 3. NFKC normalization (folds fullwidth, mathematical bold/italic, ligatures)
        nfkc = unicodedata.normalize("NFKC", stripped)

        # 4. Confusable/homoglyph folding
        folded = nfkc.translate(_CONFUSABLE_TRANS)
        homoglyphs_replaced = sum(1 for a, b in zip(nfkc, folded) if a != b)

        # 5. Collapse excessive whitespace while preserving newlines
        canonical = re.sub(r"[ \t]+", " ", folded).strip()

        result = NormalizedText(
            raw=text,
            canonical=canonical,
            hidden_unicode_count=hidden_count,
            unicode_tag_payloads=tag_payloads,
            homoglyphs_replaced=homoglyphs_replaced,
        )

        # 6. Bounded recursive decoding (URL, HTML entities, Base64, Hex)
        seen: set[str] = {canonical}
        self._extract_encodings(canonical, depth=0, seen=seen, out=result.decoded_variants)

        # 7. Deobfuscation views (leetspeak & spaced letters)
        leet_view = canonical.translate(_LEET_TRANS)
        if leet_view != canonical:
            result.deobfuscated_views.append(("leetspeak", leet_view))

        spaced_collapsed = _SPACED_LETTERS_RE.sub(
            lambda m: m.group(0).replace(" ", ""), folded
        )
        spaced_collapsed = re.sub(r"[ \t]+", " ", spaced_collapsed).strip()
        if spaced_collapsed != canonical:
            result.deobfuscated_views.append(("spaced_letters", spaced_collapsed))

        symbol_collapsed = _SYMBOL_SPACED_LETTERS_RE.sub(
            lambda m: re.sub(r"[.\-_]", "", m.group(0)), canonical
        )
        if symbol_collapsed != canonical:
            result.deobfuscated_views.append(("symbol_spaced", symbol_collapsed))

        if _CIPHER_HINT_RE.search(canonical):
            rot13_text = codecs.decode(canonical, "rot_13")
            if rot13_text != canonical:
                result.decoded_variants.append(("rot13", rot13_text))

        return result

    def _extract_encodings(
        self,
        text: str,
        *,
        depth: int,
        seen: set[str],
        out: list[tuple[str, str]],
    ) -> None:
        if depth >= self.max_decode_depth or not text:
            return

        # HTML entities
        html_decoded = html.unescape(text)
        if html_decoded != text and html_decoded not in seen:
            seen.add(html_decoded)
            out.append((f"html_d{depth + 1}", html_decoded))
            self._extract_encodings(html_decoded, depth=depth + 1, seen=seen, out=out)

        # URL percent encoding
        if "%" in text:
            url_decoded = unquote(text)
            if url_decoded != text and url_decoded not in seen:
                seen.add(url_decoded)
                out.append((f"url_d{depth + 1}", url_decoded))
                self._extract_encodings(url_decoded, depth=depth + 1, seen=seen, out=out)

        # Base64 candidates
        for match in _BASE64_CANDIDATE_RE.finditer(text):
            token = match.group(0)
            if len(token) > 8192:
                continue
            try:
                padded = token + "=" * (-len(token) % 4)
                raw_bytes = base64.b64decode(padded, validate=True)
                decoded = raw_bytes.decode("utf-8")
            except Exception:
                continue
            if _is_mostly_printable(decoded) and decoded not in seen:
                seen.add(decoded)
                out.append((f"base64_d{depth + 1}", decoded))
                self._extract_encodings(decoded, depth=depth + 1, seen=seen, out=out)

        # Hex string candidates
        for match in _HEX_CANDIDATE_RE.finditer(text):
            hex_str = match.group(1)
            if len(hex_str) % 2 != 0 or len(hex_str) > 8192:
                continue
            try:
                decoded = bytes.fromhex(hex_str).decode("utf-8")
            except Exception:
                continue
            if _is_mostly_printable(decoded) and decoded not in seen:
                seen.add(decoded)
                out.append((f"hex_d{depth + 1}", decoded))
                self._extract_encodings(decoded, depth=depth + 1, seen=seen, out=out)
