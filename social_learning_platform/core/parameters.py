"""Declarative parameter specifications.

A ``Parameter`` describes one tunable quantity once; the UI controls, the
parameter glossary and the sweep axes are all generated from it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

ParamKind = Literal["int", "float", "choice", "bool"]
Section = Literal["model", "network", "agents"]


@dataclass(frozen=True)
class Parameter:
    """Specification of a single tunable parameter.

    ``section`` is the scenario section it belongs to; ``role`` narrows an
    ``"agents"`` parameter to a single role (``None``: several roles).
    """

    key: str
    label: str
    kind: ParamKind
    default: Any
    help: str = ""
    symbol: str = ""
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    choices: tuple[tuple[Any, str], ...] = ()
    section: Section = "model"
    role: str | None = None

    @property
    def is_numeric(self) -> bool:
        return self.kind in ("int", "float")

    def coerce(self, value: Any) -> Any:
        """Cast ``value`` to the parameter type and clip it into range."""
        if value is None:
            return self.default
        if self.kind == "bool":
            return bool(value)
        if self.kind == "choice":
            allowed = [c[0] for c in self.choices]
            return value if value in allowed else self.default
        number = int(round(float(value))) if self.kind == "int" else float(value)
        if self.minimum is not None:
            number = max(number, type(number)(self.minimum))
        if self.maximum is not None:
            number = min(number, type(number)(self.maximum))
        return number

    def describe_range(self) -> str:
        """Human-readable admissible range, used by the glossary."""
        if self.kind == "choice":
            return " / ".join(label for _, label in self.choices)
        if self.kind == "bool":
            return "on / off"
        return f"[{self.minimum:g}, {self.maximum:g}]"


def resolve(parameters: Iterable[Parameter], values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return a complete, validated value dict (missing keys take defaults)."""
    values = values or {}
    return {p.key: p.coerce(values.get(p.key, p.default)) for p in parameters}
