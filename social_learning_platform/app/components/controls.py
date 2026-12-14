"""Generate input controls from ``Parameter`` specs and read their values back.

Controls use pattern-matching ids ``{"type": <group>, "key": <parameter key>}``
so a callback can collect a whole panel with ``ALL``.

Help follows two levels: a short line always visible under the control, and the
full explanation in an info popover (a "toggletip": opened by clicking or tapping
the ⓘ button, closed by clicking it again or anywhere outside the popover).

A ``"distribution"`` parameter has no control of its own: it is the editor button
next to its owner choice (see ``distribution_editor``), and its value is the
``data`` of the editor's ``PLAN`` store, read with ``collect`` like any other.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

from ...core.parameters import Parameter
from .common import icon, symbol  # noqa: F401  (symbol is re-exported)
from .distribution_editor import distribution_editor

SLIDER_MAX_TICKS = 20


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


def info_id(component_id: str | dict) -> str:
    """Id of the info button that explains ``component_id`` (a popover target needs a string)."""
    # "-about", not "-info": ids such as "pg-topology-info" already exist
    if isinstance(component_id, Mapping):
        return f"{component_id['type']}-{component_id['key']}-about"
    return f"{component_id}-about"


def info_button(button_id: str, topic: str, content: Any) -> list:
    """ⓘ button that opens ``content`` in a popover until the next click outside it."""
    return [
        html.Button(icon("info-circle"), id=button_id, type="button", className="info-button",
                    **{"aria-label": f"More about {topic}"}),
        dbc.Popover(dbc.PopoverBody(content), target=button_id, trigger="legacy",
                    placement="auto", class_name="info-popover"),
    ]


def label_row(label: Any, info: list | None = None) -> html.Div:
    """Control label followed by an optional info button.

    The button stays outside the ``<label>``: a button inside a label would become
    the control the label refers to.
    """
    return html.Div([dbc.Label(label, className="param-label"), *(info or [])], className="label-row")


def help_line(text: Any, info: list | None = None, className: str = "") -> html.Div:
    """Short visible help, ending with an optional info button."""
    return html.Div([text, *(info or [])], className=f"param-help help-line {className}".strip())


def wrap_type(group: str) -> str:
    """Id type of the wrappers of a group's controls, which ``shown_when`` hides."""
    return f"{group}-wrap"


def parameter_control(param: Parameter, value: Any, component_id: str | dict,
                      addon: Any = None, hidden: bool = False) -> html.Div:
    """Labelled control with the parameter's symbol and plain-language help.

    With a ``hint``, the hint is shown and the full ``help`` is in the info popover;
    without one, ``help`` itself is shown. ``addon`` is placed right of the input.
    A pattern id (``{"type", "key"}``) gives the wrapper the id ``wrap_type(type)``.
    """
    info = (info_button(info_id(component_id), param.label, param.help)
            if param.hint and param.help else None)
    text = param.hint or param.help
    control = _input(param, value, component_id)
    if addon is not None:
        control = html.Div([html.Div(control, className="control-main"), addon],
                           className="control-with-addon")
    return html.Div(
        [
            label_row([param.label, " ", symbol(param.symbol)], info),
            control,
            help_line(text) if text else None,
        ],
        className="param-control", hidden=hidden,
        **({"id": {"type": wrap_type(component_id["type"]), "key": param.key}}
           if isinstance(component_id, dict) else {}),
    )


def parameter_controls(parameters: Iterable[Parameter], values: Mapping[str, Any],
                       group: str) -> list:
    """Controls of ``parameters``; a ``"distribution"`` one becomes the editor of its owner."""
    parameters = list(parameters)
    owned = {p.owner: p for p in parameters if p.kind == "distribution"}
    shown_with = {**{p.key: p.default for p in parameters}, **values}
    controls = []
    for p in parameters:
        if p.kind == "distribution":
            if p.owner not in {q.key for q in parameters}:
                raise ValueError(f"The distribution parameter '{p.key}' needs its owner "
                                 f"'{p.owner}' among the parameters shown.")
            continue
        editor = owned.get(p.key)
        addon = (distribution_editor(editor, values.get(editor.key, editor.default), group,
                                     axis_label=p.label) if editor else None)
        controls.append(parameter_control(p, values.get(p.key, p.default),
                                          {"type": group, "key": p.key}, addon,
                                          hidden=not p.shown(shown_with)))
    return controls


def parameter_panel(parameters: Iterable[Parameter], values: Mapping[str, Any], group: str) -> list:
    """Controls for ``parameters``, or a note when there are none."""
    note = html.P("No parameters to set.", className="text-muted small mb-0")
    return parameter_controls(parameters, values, group) or [note]


def collect(ids: Sequence[Mapping[str, str]], values: Sequence[Any]) -> dict[str, Any]:
    """Turn ``ALL``-matched ids and values into a ``{key: value}`` dict."""
    return {component_id["key"]: value for component_id, value in zip(ids, values, strict=True)}
