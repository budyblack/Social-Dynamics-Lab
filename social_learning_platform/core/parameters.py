"""Declarative parameter specifications.

A ``Parameter`` describes one tunable quantity once; the UI controls, the
parameter glossary and the sweep axes are all generated from it.

``coerce`` and ``resolve`` repair values (clip into range, fall back to the
default); ``required_number`` and ``check_values`` reject them instead, for
values typed by the user or read from a file.

A ``"distribution"`` parameter holds per-agent values drawn from a distribution
per group of agents (see ``distributions``). It belongs to a ``"choice"``
parameter, its ``owner``, and is used when the owner is set to ``CUSTOM``.

A ``LocalParameter`` is a value a single agent or tie holds instead of the scenario's.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

ParamKind = Literal["int", "float", "choice", "bool", "distribution"]
Section = Literal["model", "network", "agents"]

CUSTOM = "custom"  # choice value that hands the values over to the owned "distribution" parameter


@dataclass(frozen=True)
class Parameter:
    """Specification of a single tunable parameter.

    ``section`` is the scenario section it belongs to; ``role`` narrows an
    ``"agents"`` parameter to a single role (``None``: several roles).

    ``help`` is the full explanation (Learn tables, and the playground's info
    popover). ``hint`` is a one-line summary shown under the control when ``help``
    is longer than one sentence; it keeps any constraint needed to fill the field.
    Without a ``hint`` the control shows ``help`` itself.

    A ``"distribution"`` parameter stores agent groups as ``{"mode", "rows"}`` (see
    ``distributions.DistributionPlan``). ``minimum`` and ``maximum`` bound the values it
    draws, ``owner`` is the key of the choice parameter that selects it, and ``layout`` is
    the key of what each row defines (``distributions.LAYOUTS``).

    ``shown_when`` is ``(key, values)`` for a parameter used only while the choice parameter
    ``key`` has one of ``values``. The panel hides it otherwise.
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
    owner: str = ""
    layout: str = "single"
    shown_when: tuple[str, tuple[Any, ...]] | None = None

    def shown(self, values: Mapping[str, Any]) -> bool:
        """Whether the parameter is used given the other parameter ``values``."""
        if self.shown_when is None:
            return True
        key, allowed = self.shown_when
        return values.get(key) in allowed

    @property
    def is_numeric(self) -> bool:
        return self.kind in ("int", "float")

    def coerce(self, value: Any) -> Any:
        """Cast ``value`` to the parameter type and clip it into range."""
        if value is None:
            return self.default
        if self.kind == "bool":
            return bool(value)
        if self.kind == "distribution":
            return value if isinstance(value, Mapping) else self.default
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
        if self.kind == "distribution":
            return f"a distribution per group of agents, on [{self.minimum:g}, {self.maximum:g}]"
        return f"[{self.minimum:g}, {self.maximum:g}]"


Options = Callable[[Mapping[str, Any]], tuple[tuple[Any, str], ...]]


@dataclass(frozen=True)
class LocalParameter:
    """A value one agent or one tie can hold instead of the scenario's (set in the inspector).

    ``parameter`` describes the value; its key is the model parameter it replaces, if any.
    ``roles`` are the agents that can hold one; a tie parameter has none. ``options``, if
    set, lists the allowed values given the model parameters. ``fallback``, if set, describes
    the value used without an own one (default: the model parameter with the same key), and
    ``applies``, if set, tells whether the value is used at all, both given the model parameters.
    ``section``, if set, names the part of the model the value belongs to (such as a second
    network), under which the inspector groups it. ``channel``, if set, is the key of the channel
    whose network the value weighs: unused for a listener stubborn in that channel.
    """

    parameter: Parameter
    roles: tuple[str, ...] = ()
    options: Options | None = None
    fallback: Callable[[Mapping[str, Any]], str] | None = None
    applies: Callable[[Mapping[str, Any]], bool] | None = None
    section: str | None = None
    channel: str | None = None

    def used(self, context: Mapping[str, Any]) -> bool:
        """Whether the model uses this value given the model parameters ``context``."""
        return self.applies is None or self.applies(context)

    @property
    def key(self) -> str:
        return self.parameter.key

    @property
    def on_ties(self) -> bool:
        return not self.roles

    def check(self, value: Any, context: Mapping[str, Any]) -> Any:
        """``value`` if allowed, else ``ValueError`` saying what is accepted."""
        if self.options is None:
            return required_number(value, self.parameter)
        allowed = self.options(context)
        if value not in [key for key, _ in allowed]:
            names = ", ".join(label for _, label in allowed)
            raise ValueError(f"{self.parameter.label}: choose one of {names}.")
        return value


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
        elif param.kind == "distribution":
            # the groups themselves are checked by ``distributions.DistributionPlan.from_rows``
            if value is not None and not isinstance(value, Mapping):
                raise ValueError(f"{param.label}: expected an object with the agent groups.")
        else:
            required_number(value, param)
