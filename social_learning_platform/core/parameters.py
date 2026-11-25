"""Declarative parameter specifications.

A ``Parameter`` describes one tunable quantity once; the UI controls, the
parameter glossary and the sweep axes are all generated from it.

``coerce`` and ``resolve`` repair values (clip into range, fall back to the
default); ``required_number`` and ``check_values`` reject them instead, for
values typed by the user or read from a file.
"""

from __future__ import annotations

import math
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

    ``help`` is the full explanation (Learn tables, and the playground's info
    popover). ``hint`` is a one-line summary shown under the control when ``help``
    is longer than one sentence; it keeps any constraint needed to fill the field.
    Without a ``hint`` the control shows ``help`` itself.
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
    hint: str = ""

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


def required_number(value: Any, param: Parameter) -> int | float:
    """Value of a numeric control, or ``ValueError`` saying what the control accepts.

    Browsers send ``None`` both for an empty field and for any value the field
    rejects (out of range, or not a whole number), so ``None`` is an error here,
    never a cue to substitute a default.
    """
    expected = "a whole number" if param.kind == "int" else "a number"
    message = f"{param.label}: enter {expected} between {param.minimum:g} and {param.maximum:g}."
    if value is None or isinstance(value, bool):
        raise ValueError(message)
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(message) from None
    if not math.isfinite(number) or not param.minimum <= number <= param.maximum:
        raise ValueError(message)
    if param.kind == "int":
        if number != int(number):
            raise ValueError(message)
        return int(number)
    return number


def check_values(parameters: Iterable[Parameter], values: Any, what: str) -> None:
    """Reject values a control could not hold (instead of letting them be clipped silently)."""
    if not isinstance(values, Mapping):
        raise ValueError(f"The {what} parameters must be a JSON object.")
    for param in parameters:
        if param.key not in values:
            continue
        value = values[param.key]
        if param.kind == "choice":
            if value not in [key for key, _ in param.choices]:
                raise ValueError(f"{param.label}: '{value}' is not one of the options.")
        elif param.kind == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{param.label}: expected true or false.")
        else:
            required_number(value, param)
