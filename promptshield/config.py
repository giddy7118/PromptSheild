"""Policy configuration loader and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Union
import yaml
from pydantic import ValidationError

from promptshield.exceptions import ConfigurationError
from promptshield.models import SecurityPolicy


def load_policy(source: Optional[Union[str, Path, dict[str, Any]]] = None) -> SecurityPolicy:
    """Load and validate a SecurityPolicy from a YAML path, dict, or strict defaults."""
    if source is None:
        return SecurityPolicy()

    if isinstance(source, SecurityPolicy):
        return source

    if isinstance(source, dict):
        try:
            return SecurityPolicy.model_validate(source)
        except ValidationError as exc:
            raise ConfigurationError(f"Invalid policy dictionary: {exc}") from exc

    path = Path(source)
    if not path.is_file():
        raise ConfigurationError(f"Policy file not found: {path}")

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ConfigurationError(f"Failed to read policy file {path}: {exc}") from exc

    if raw is None:
        return SecurityPolicy()
    if not isinstance(raw, dict):
        raise ConfigurationError(f"Policy YAML root must be a mapping, got {type(raw).__name__}")

    try:
        return SecurityPolicy.model_validate(raw)
    except ValidationError as exc:
        raise ConfigurationError(f"Invalid policy schema in {path}: {exc}") from exc
