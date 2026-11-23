"""Generate input controls from ``Parameter`` specs and read their values back.

Controls use pattern-matching ids ``{"type": <group>, "key": <parameter key>}``
so a callback can collect a whole panel with ``ALL``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

from ...core.parameters import Parameter

GREEK = {
    "lambda": "λ", "varepsilon": "ε", "epsilon": "ε", "mu": "μ", "gamma": "γ", "beta": "β",
    "theta": "θ", "varphi": "φ", "rho": "ρ",
}
SLIDER_MAX_TICKS = 20
# base, then one subscript: either braced (``p_{in}``) or a single run of letters/digits (``x_i(0)``)
_SUBSCRIPT = re.compile(r"^(.*?)_(\{[^}]*\}|[A-Za-z0-9]+)(.*)$")


def symbol(latex: str) -> html.Span:
    """Render a simple LaTeX symbol (Greek letters, one subscript) without MathJax."""
    if not latex:
        return html.Span()
    match = _SUBSCRIPT.match(latex)
    base, sub, rest = match.groups() if match else (latex, "", "")
    base = re.sub(r"\\(\w+)", lambda m: GREEK.get(m.group(1), m.group(1)), base)
    return html.Span([base, html.Sub(sub.strip("{}")) if sub else None, rest or None],
                     className="param-symbol")


def _input(param: Parameter, value: Any, component_id: str | dict) -> Any:
    if param.kind == "bool":
        return dbc.Switch(id=component_id, value=bool(value), className="mb-0")
    if param.kind == "choice":
        # Long option labels are cut with an ellipsis in a narrow panel; the hover text and the
        # open list show them in full.
        return html.Div(dbc.Select(
            id=component_id, value=value, size="sm", style={"textOverflow": "ellipsis"},
            options=[{"label": label, "value": key} for key, label in param.choices],
        ), title="\n".join(label for _, label in param.choices))
    ticks = (param.maximum - param.minimum) / (param.step or 1)
    if param.kind == "float" or ticks <= SLIDER_MAX_TICKS:
        return dcc.Slider(
            id=component_id, min=param.minimum, max=param.maximum, step=param.step, value=value,
            marks=None, updatemode="mouseup", className="param-slider",
        )
    return dbc.Input(
        id=component_id, type="number", value=value, size="sm", debounce=True,
        min=param.minimum, max=param.maximum, step=param.step,
    )


def parameter_control(param: Parameter, value: Any, component_id: str | dict) -> html.Div:
    """Labelled control with the parameter's symbol and plain-language help."""
    return html.Div(
        [
            dbc.Label([param.label, " ", symbol(param.symbol)], className="param-label"),
            _input(param, value, component_id),
            dbc.FormText(param.help, className="param-help") if param.help else None,
        ],
        className="param-control",
    )


def parameter_controls(parameters: Iterable[Parameter], values: Mapping[str, Any],
                       group: str) -> list:
    return [parameter_control(p, values.get(p.key, p.default), {"type": group, "key": p.key})
            for p in parameters]


def parameter_panel(parameters: Iterable[Parameter], values: Mapping[str, Any], group: str) -> list:
    """Controls for ``parameters``, or a note when there are none."""
    note = html.P("No parameters to set.", className="text-muted small mb-0")
    return parameter_controls(parameters, values, group) or [note]


def collect(ids: Sequence[Mapping[str, str]], values: Sequence[Any]) -> dict[str, Any]:
    """Turn ``ALL``-matched ids and values into a ``{key: value}`` dict."""
    return {component_id["key"]: value for component_id, value in zip(ids, values, strict=True)}
