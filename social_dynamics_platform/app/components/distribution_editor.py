"""Popup editor for a ``"distribution"`` parameter: distributions per group of agents.

Each row of the popup is a group: the agents it contains (``"0-19, 25"``) and, for each
component of the parameter's layout (``core.distributions.Layout``), a distribution with its
parameters. When the layout has targets (e.g. states), each row also picks the one it is
for, and every agent must be in exactly one row of each target. A layout with modes shows
them as an option at the top; changing the mode changes the components and targets. The
plot shows the density of the distribution being edited.
Accept is enabled only when every row is valid and every agent of the network is in exactly
one row (of each target).

The editor is generic: ``distribution_editor`` builds one for any ``"distribution"``
parameter, and its callbacks (registered once, below) serve every instance through
pattern-matching ids ``{"type": <part>, "group": <control group>, "key": <parameter key>}``.

Contract with the page that hosts an editor:

- it writes the agent numbers of the network and the current values of the other
  parameters into the ``CONTEXT`` store (see ``context_data``);
- it reads the accepted plan ``{"mode", "rows"}`` from the ``data`` of the ``PLAN`` store,
  the parameter's value;
- the ``ACCEPTED`` store gets a new token on every Accept, for example to select the
  Custom option of the owner choice (its initial value is ``None``).
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import dash_bootstrap_components as dbc
from dash import ALL, MATCH, Input, Output, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ...core.distributions import (
    DISTRIBUTIONS,
    LAYOUTS,
    AgentGroup,
    Component,
    DistributionPlan,
    Domain,
    domain_of,
    format_agents,
    parse_agents,
    parse_group,
    parse_part,
    target_coverage,
)
from ...core.parameters import Parameter
from ..figures import density_figure, empty_figure
from .common import compact_alert, icon, symbol

_PREFIX = "distribution-editor"
# Parts of one editor instance (each is the "type" of a pattern-matching id).
OPEN, MODAL, ROWS, ADD, CANCEL, ACCEPT = "open", "modal", "rows", "add", "cancel", "accept"
MESSAGE, GRAPH, SPEC, ACTIVE, MODE, MODE_HELP = "message", "graph", "spec", "active", "mode", "mode-help"
INTRO = "intro"
PLAN, CONTEXT, ACCEPTED = "plan", "context", "accepted"
# Parts of one row (ids also carry "row", a token that survives re-rendering) and of one
# component line of a row (ids also carry "part", the component key).
ROW, AGENTS, TARGET, REMOVE = "row", "agents", "target", "remove"
LINE, KIND, PARAMS, PARAM = "line", "kind", "params", "param"

TYPING_DELAY = 400  # ms after the last keystroke before a typed value is checked
ACTIVE_ROW_CLASS = "dist-row active"
ACTIVE_LINE_CLASS = "dist-line active"


def part_id(name: str, group: str, key: Any, **extra: Any) -> dict[str, Any]:
    """Pattern-matching id of the part ``name`` of the editor of parameter ``key`` in ``group``.

    ``key`` may be a wildcard (``ALL``) for a host callback that serves every editor of a group.
    """
    return {"type": f"{_PREFIX}-{name}", "group": group, "key": key, **extra}


def _match(name: str, **extra: Any) -> dict[str, Any]:
    """Wildcard id of the part ``name`` for the editor instance a callback is serving."""
    return {"type": f"{_PREFIX}-{name}", "group": MATCH, "key": MATCH, **extra}


def context_data(agents: Sequence[int], params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Value the host writes into the ``CONTEXT`` store: the network's agents, other parameters."""
    return {"agents": [int(a) for a in agents], "params": dict(params or {})}


# --------------------------------------------------------------------------- rows

# A row as the editor keeps it: {"token", "agents", "values": {component key: part}} and, when
# the layout has targets, "target" (an index); a part is {"distribution", "params"}.


def _new_token() -> str:
    return uuid.uuid4().hex[:8]


def components_for(spec: Mapping[str, Any], mode: str | None, context: Any) -> tuple[Component, ...]:
    """Components of each row for the layout in ``spec``, ``mode`` and the host's ``context``."""
    params = context.get("params") if isinstance(context, Mapping) else None
    return LAYOUTS.get(spec["layout"]).components(_domain(spec), mode, params or {})


def targets_for(spec: Mapping[str, Any], mode: str | None, context: Any) -> tuple[str, ...]:
    """Targets a row can be for (empty when rows do not choose one)."""
    params = context.get("params") if isinstance(context, Mapping) else None
    return LAYOUTS.get(spec["layout"]).targets(mode, params or {})


def new_row(agents: str, components: Sequence[Component], target: int | None = None) -> dict[str, Any]:
    row = {"token": _new_token(), "agents": agents,
           "values": {c.key: c.default_part() for c in components}}
    return row if target is None else {**row, "target": target}


def _claimed(rows: Sequence[Mapping[str, Any]], target: int | None) -> set[int]:
    """Agents listed (readably) in the rows for ``target``."""
    claimed = set()
    for row in rows:
        if row.get("target") == target and not _agents_error(row):
            claimed.update(parse_agents(row["agents"]))
    return claimed


def next_row(rows: Sequence[Mapping[str, Any]], components: Sequence[Component],
             targets: Sequence[str], agents: Sequence[int]) -> dict[str, Any]:
    """Row to add: for the first target with agents in no row, with those agents."""
    for target in range(len(targets)) if targets else [None]:
        missing = [a for a in agents if a not in _claimed(rows, target)]
        if missing:
            return new_row(format_agents(missing), components, target)
    return new_row("", components, 0 if targets else None)


def fill(rows: list[dict[str, Any]], components: Sequence[Component], targets: Sequence[str],
         agents: Sequence[int]) -> list[dict[str, Any]]:
    """``rows`` plus, for each target, a row with the agents no row of that target has."""
    for target in range(len(targets)):
        missing = [a for a in agents if a not in _claimed(rows, target)]
        if missing:
            rows.append(new_row(format_agents(missing), components, target))
    return rows


def reshape(rows: Sequence[Mapping[str, Any]], components: Sequence[Component],
            targets: Sequence[str] = ()) -> list[dict[str, Any]]:
    """Rows with exactly ``components``: values kept by component key, defaults for new ones.

    A kept value whose distribution is unknown falls back to the component's default. With
    ``targets``, a row without a valid target is for the first one; without targets, only
    the rows for the first target (or for none) are kept.
    """
    shaped = []
    for row in rows:
        target = _target(row.get("target"))
        if targets:
            target = target if target is not None and target < len(targets) else 0
        elif target not in (None, 0):
            continue
        values = row.get("values") if isinstance(row.get("values"), Mapping) else {}
        parts = {}
        for component in components:
            part = values.get(component.key)
            if isinstance(part, Mapping) and part.get("distribution") in DISTRIBUTIONS:
                params = part.get("params") if isinstance(part.get("params"), Mapping) else {}
                default = DISTRIBUTIONS.get(part["distribution"]).parameters(component.domain)
                parts[component.key] = {"distribution": part["distribution"],
                                        "params": {**{p.key: p.default for p in default}, **params}}
            else:
                parts[component.key] = component.default_part()
        shaped.append({"token": row.get("token") or _new_token(),
                       "agents": str(row.get("agents") or ""), "values": parts,
                       **({"target": target} if targets else {})})
    return shaped


def rows_from_plan(plan: Any, components: Sequence[Component], targets: Sequence[str],
                   agents: Sequence[int]) -> list[dict[str, Any]]:
    """Editor rows for a stored plan; when there is none, default rows with every agent (one
    per target when there are targets).

    A malformed stored row is shown as far as it can be, so the user can repair it.
    """
    rows = plan.get("rows") if isinstance(plan, Mapping) else None
    if not isinstance(rows, list) or not rows:
        if targets:
            return fill([], components, targets, agents)
        return [new_row(format_agents(agents), components)]
    return reshape([r if isinstance(r, Mapping) else {} for r in rows], components, targets)


def _target(value: Any) -> int | None:
    """Target index from a selector, which sends the chosen option as text."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return int(value) if isinstance(value, str) and value.isdigit() else None


def rows_from_inputs(agent_ids: Sequence[Mapping], agents: Sequence[Any], kind_ids: Sequence[Mapping],
                     kinds: Sequence[Any], param_ids: Sequence[Mapping], params: Sequence[Any],
                     target_ids: Sequence[Mapping] = (),
                     targets: Sequence[Any] = ()) -> list[dict[str, Any]]:
    """The rows as currently typed in the popup, in screen order."""
    values: dict[str, dict[str, dict[str, Any]]] = {}
    for component_id, kind in zip(kind_ids, kinds, strict=True):
        values.setdefault(component_id["row"], {})[component_id["part"]] = {"distribution": kind,
                                                                            "params": {}}
    for component_id, value in zip(param_ids, params, strict=True):
        part = values.get(component_id["row"], {}).get(component_id["part"])
        if part is not None:
            part["params"][component_id["param"]] = value
    chosen = {target_id["row"]: _target(value) for target_id, value in zip(target_ids, targets, strict=True)}
    rows = []
    for agents_id, text in zip(agent_ids, agents, strict=True):
        row = {"token": agents_id["row"], "agents": text, "values": values.get(agents_id["row"], {})}
        rows.append({**row, "target": chosen[agents_id["row"]]} if agents_id["row"] in chosen else row)
    return rows


def _stored(row: Mapping[str, Any]) -> dict[str, Any]:
    """Row without its token, in the form ``core.distributions`` reads."""
    stored = {"agents": row["agents"], "values": dict(row["values"])}
    return {**stored, "target": row["target"]} if "target" in row else stored


@dataclass(frozen=True)
class Review:
    """Outcome of checking the rows: each row's group or error, and the coverage problems."""

    groups: tuple[AgentGroup | None, ...]
    errors: tuple[str | None, ...]
    coverage: tuple[str, ...]
    agents_known: bool

    @property
    def valid(self) -> bool:
        return (self.agents_known and bool(self.groups) and all(self.groups)
                and not self.coverage)

    def plan(self, components: Sequence[Component], mode: str | None,
             targets: Sequence[str] = ()) -> dict[str, Any]:
        """Stored value ``{"mode", "rows"}`` in canonical form (agent lists compacted)."""
        groups = tuple(group for group in self.groups if group is not None)
        return DistributionPlan(groups, tuple(components), mode, tuple(targets)).to_value()


def review(rows: Sequence[Mapping[str, Any]], components: Sequence[Component],
           agents: Sequence[int] | None, targets: Sequence[str] = (),
           target_name: str = "target") -> Review:
    """Check every row, then whether the rows put each agent in exactly one group (of each
    target, when there are targets).

    ``agents`` is ``None`` when the host has not said which agents exist; the rows can then be
    checked one by one, but the plan cannot be accepted.
    """
    groups, errors = [], []
    for row in rows:
        try:
            groups.append(parse_group(_stored(row), components, targets, target_name))
            errors.append(None)
        except ValueError as error:
            groups.append(None)
            errors.append(str(error))
    coverage: list[str] = []
    if agents is not None:
        members = []
        for row, group in zip(rows, groups, strict=True):
            if group is not None:
                members.append(group.agents)
            else:  # a row with a parameter error still claims its agents
                try:
                    members.append(parse_agents(row["agents"]))
                except ValueError:
                    members.append([])
        coverage = target_coverage(members, [row.get("target") for row in rows], targets, agents)
    return Review(tuple(groups), tuple(errors), tuple(coverage), agents is not None)


def _agents_error(row: Mapping[str, Any]) -> bool:
    try:
        parse_agents(row["agents"])
    except ValueError:
        return True
    return False


# --------------------------------------------------------------------------- layout


def _field(label: Any, control: Any, className: str = "", title: str | None = None) -> html.Div:
    return html.Div([html.Div(label, className="dist-field-label"), control],
                    className=f"dist-field {className}".strip(), title=title)


def _param_fields(group: str, key: str, token: str, component: Component, kind: str,
                  values: Mapping[str, Any]) -> list[html.Div]:
    fields = []
    for spec in DISTRIBUTIONS.get(kind).parameters(component.domain):
        # step="any" and no min/max: an out-of-range value must reach the server and be reported
        control = dbc.Input(
            id=part_id(PARAM, group, key, row=token, part=component.key, param=spec.key),
            type="number", step="any", value=values.get(spec.key, spec.default), size="sm",
            debounce=TYPING_DELAY,
        )
        fields.append(_field([spec.label, " ", symbol(spec.symbol)] if spec.symbol else spec.label,
                             control, "dist-field-param",
                             title=f"{spec.label}, from {spec.minimum:g} to {spec.maximum:g}"))
    return fields


def _line_label(group: str, key: str, token: str, component: Component,
                target: Any = None, targets: Sequence[str] = ()) -> html.Div | None:
    """The label of a line, followed by the row's target selector when ``targets`` is given."""
    if not targets:
        return html.Div(component.label, className="dist-line-label") if component.label else None
    selector = dbc.Select(id=part_id(TARGET, group, key, row=token), value=str(target or 0), size="sm",
                          options=[{"label": label, "value": str(i)} for i, label in enumerate(targets)],
                          className="dist-line-target")
    return html.Div([html.Span(component.label), selector], className="dist-line-label")


def _line(group: str, key: str, token: str, component: Component, part: Mapping[str, Any],
          target: Any = None, targets: Sequence[str] = ()) -> html.Div:
    """One component of a row: its label (if any), distribution and parameters."""
    options = [{"label": d.label, "value": d.key} for d in DISTRIBUTIONS]
    return html.Div([
        _line_label(group, key, token, component, target, targets),
        _field("Distribution", dbc.Select(id=part_id(KIND, group, key, row=token, part=component.key),
                                          value=part["distribution"], options=options, size="sm"),
               "dist-field-kind"),
        html.Div(_param_fields(group, key, token, component, part["distribution"], part["params"]),
                 id=part_id(PARAMS, group, key, row=token, part=component.key),
                 className="dist-row-params"),
    ], id=part_id(LINE, group, key, row=token, part=component.key), n_clicks=0, className="dist-line")


def _row(group: str, key: str, number: int, row: Mapping[str, Any],
         components: Sequence[Component], targets: Sequence[str] = ()) -> html.Div:
    token = row["token"]
    # The target selector goes on the first line, after its label
    lines = [_line(group, key, token, c, row["values"][c.key], row.get("target"), targets if k == 0 else ())
             for k, c in enumerate(components)]
    return html.Div([
        html.Div(str(number), className="dist-row-number", title=f"Row {number}"),
        _field("Agents", dbc.Input(id=part_id(AGENTS, group, key, row=token), value=row["agents"],
                                   type="text", size="sm", debounce=TYPING_DELAY,
                                   placeholder="e.g. 0-19, 25"), "dist-field-agents"),
        html.Div(lines, className="dist-lines"),
        dbc.Button([icon("trash"), html.Span(f"Remove row {number}", className="visually-hidden")],
                   id=part_id(REMOVE, group, key, row=token), size="sm", color="secondary",
                   outline=True, className="dist-row-remove", title=f"Remove row {number}"),
    ], id=part_id(ROW, group, key, row=token), n_clicks=0, className="dist-row")


def _rows(group: str, key: str, rows: Sequence[Mapping[str, Any]], components: Sequence[Component],
          targets: Sequence[str] = ()) -> list[html.Div]:
    return [_row(group, key, number, row, components, targets) for number, row in enumerate(rows, start=1)]


def mode_help(layout_key: str, mode: str | None) -> list:
    """Explanation of ``mode`` and the layout's note, shown under the mode option."""
    layout = LAYOUTS.get(layout_key)
    chosen = next((m for m in layout.modes if m.key == mode), None)
    return [html.Div(chosen.explanation) if chosen else None,
            html.Div(layout.note, className="text-muted") if layout.note else None]


def intro(layout_key: str, mode: str | None) -> str:
    """How to fill in the rows; the coverage rule depends on whether rows pick a target."""
    layout = LAYOUTS.get(layout_key)
    rule = (f"Every agent must be in exactly one row for each {layout.target_name}."
            if layout.targets(mode, {}) else "Every agent must be in exactly one row.")
    return ("Split the agents into groups, one per row. Agents are numbered as on the network: "
            f"list agents and ranges, e.g. 0-19, 25-29. {rule} Each distribution is restricted "
            "to its range and rescaled to total probability 1. Click a distribution to plot it.")


def distribution_editor(param: Parameter, value: Any, group: str, axis_label: str = "Value") -> html.Span:
    """Button that opens the editor of ``param``, with the (portalled) popup and its stores.

    ``value`` is the stored plan (``{"mode", "rows"}``, or ``None``); ``axis_label`` names the
    plotted quantity of a component without a label.
    """
    key = param.key
    layout = LAYOUTS.get(param.layout)
    domain = domain_of(param)
    mode = layout.default_mode
    modes = html.Div([
        html.Div(layout.modes_label, className="dist-field-label"),
        dbc.RadioItems(id=part_id(MODE, group, key), value=mode, inline=True,
                       options=[{"label": m.label, "value": m.key} for m in layout.modes]),
        html.Div(mode_help(param.layout, mode), id=part_id(MODE_HELP, group, key),
                 className="param-help"),
    ], className="dist-modes", hidden=not layout.modes)
    modal = dbc.Modal([
        dbc.ModalHeader(dbc.ModalTitle(param.label)),
        dbc.ModalBody([
            modes,
            html.P(intro(param.layout, mode), id=part_id(INTRO, group, key), className="param-help mb-1"),
            html.Details([
                html.Summary("About the distributions", className="param-help"),
                html.Ul([html.Li([html.Strong(d.label), ": ", d.description]) for d in DISTRIBUTIONS],
                        className="param-help mb-0 mt-1"),
            ], className="mb-2"),
            html.Div(id=part_id(ROWS, group, key), className="dist-rows"),
            dbc.Button([icon("plus-lg", "me-1"), "Add row"], id=part_id(ADD, group, key), size="sm",
                       color="primary", outline=True, className="mt-2",
                       title="Add a group; it starts with the agents that are in no row yet"),
            html.Div(id=part_id(MESSAGE, group, key), className="mt-2"),
            dcc.Graph(id=part_id(GRAPH, group, key), figure=empty_figure(""),
                      config={"displaylogo": False, "displayModeBar": False},
                      className="dist-graph"),
        ]),
        dbc.ModalFooter([
            dbc.Button("Cancel", id=part_id(CANCEL, group, key), color="secondary", outline=True),
            dbc.Button("Accept", id=part_id(ACCEPT, group, key), color="primary", disabled=True),
        ]),
    ], id=part_id(MODAL, group, key), is_open=False, size="xl", scrollable=True)
    spec = {"layout": param.layout, "low": domain.low, "high": domain.high, "axis": axis_label}
    return html.Span([
        dbc.Button([icon("bar-chart-steps"),
                    html.Span(f"Define {param.label.lower()}", className="visually-hidden")],
                   id=part_id(OPEN, group, key), size="sm", color="secondary", outline=True,
                   className="dist-open", title=f"Define {param.label.lower()}"),
        modal,
        dcc.Store(id=part_id(PLAN, group, key), data=value),
        dcc.Store(id=part_id(CONTEXT, group, key)),
        dcc.Store(id=part_id(ACCEPTED, group, key)),
        dcc.Store(id=part_id(SPEC, group, key), data=spec),
        dcc.Store(id=part_id(ACTIVE, group, key)),
    ], className="dist-editor")


def _domain(spec: Mapping[str, Any]) -> Domain:
    return Domain(float(spec["low"]), float(spec["high"]))


def _agents(context: Any) -> list[int] | None:
    agents = context.get("agents") if isinstance(context, Mapping) else None
    return [int(a) for a in agents] if isinstance(agents, list) else None


# --------------------------------------------------------------------------- callbacks

# Everything typed in the popup, read whenever the rows are rebuilt or checked.
ROW_STATE = dict(
    agent_ids=State(_match(AGENTS, row=ALL), "id"),
    agents=State(_match(AGENTS, row=ALL), "value"),
    kind_ids=State(_match(KIND, row=ALL, part=ALL), "id"),
    kinds=State(_match(KIND, row=ALL, part=ALL), "value"),
    param_ids=State(_match(PARAM, row=ALL, part=ALL, param=ALL), "id"),
    params=State(_match(PARAM, row=ALL, part=ALL, param=ALL), "value"),
    target_ids=State(_match(TARGET, row=ALL), "id"),
    targets=State(_match(TARGET, row=ALL), "value"),
)


@callback(
    output=dict(is_open=Output(_match(MODAL), "is_open"), plan=Output(_match(PLAN), "data"),
                accepted=Output(_match(ACCEPTED), "data")),
    inputs=dict(opened=Input(_match(OPEN), "n_clicks"), cancelled=Input(_match(CANCEL), "n_clicks"),
                accepted_clicks=Input(_match(ACCEPT), "n_clicks")),
    state=dict(context=State(_match(CONTEXT), "data"), spec=State(_match(SPEC), "data"),
               mode=State(_match(MODE), "value"), **ROW_STATE),
    prevent_initial_call=True,
)
def toggle(opened, cancelled, accepted_clicks, context, spec, mode, **typed):
    """Open the popup, close it on Cancel, and store the rows on Accept if they are valid."""
    part = ctx.triggered_id["type"].removeprefix(f"{_PREFIX}-")
    if part == OPEN:
        return dict(is_open=True, plan=no_update, accepted=no_update)
    if part == CANCEL:
        return dict(is_open=False, plan=no_update, accepted=no_update)
    components, targets = components_for(spec, mode, context), targets_for(spec, mode, context)
    result = review(rows_from_inputs(**typed), components, _agents(context), targets,
                    LAYOUTS.get(spec["layout"]).target_name)
    if not result.valid:  # Accept is disabled then; a click can only race the last check
        raise PreventUpdate
    return dict(is_open=False, plan=result.plan(components, mode, targets), accepted=_new_token())


@callback(
    output=dict(rows=Output(_match(ROWS), "children"),
                active=Output(_match(ACTIVE), "data", allow_duplicate=True),
                mode=Output(_match(MODE), "value")),
    inputs=dict(opened=Input(_match(OPEN), "n_clicks"), added=Input(_match(ADD), "n_clicks"),
                removed=Input(_match(REMOVE, row=ALL), "n_clicks"), mode=Input(_match(MODE), "value")),
    state=dict(plan=State(_match(PLAN), "data"), context=State(_match(CONTEXT), "data"),
               spec=State(_match(SPEC), "data"), active=State(_match(ACTIVE), "data"), **ROW_STATE),
    prevent_initial_call=True,
)
def edit_rows(opened, added, removed, mode, plan, context, spec, active, **typed):
    """Rows of the popup: the stored plan on opening, plus added rows, minus removed ones.

    A new mode keeps each row's agents and the distributions of the components it still has;
    with targets, rows are then added so that every target starts with every agent.
    """
    trigger = ctx.triggered_id
    if not ctx.triggered or not ctx.triggered[0]["value"]:
        raise PreventUpdate  # a remove button re-created with the rows, not a click
    group, key = trigger["group"], trigger["key"]
    agents = _agents(context) or []
    part = trigger["type"].removeprefix(f"{_PREFIX}-")
    shown_mode = no_update
    if part == OPEN:
        layout = LAYOUTS.get(spec["layout"])
        try:
            mode = layout.mode(plan.get("mode") if isinstance(plan, Mapping) else None)
        except ValueError:
            mode = layout.default_mode
        shown_mode = mode
        components, targets = components_for(spec, mode, context), targets_for(spec, mode, context)
        rows = rows_from_plan(plan, components, targets, agents)
    else:
        components, targets = components_for(spec, mode, context), targets_for(spec, mode, context)
        rows = reshape(rows_from_inputs(**typed), components, targets)
        if part == MODE:
            rows = fill(rows, components, targets, agents)
        elif part == ADD:
            rows.append(next_row(rows, components, targets, agents))
        elif part == REMOVE:
            rows = [row for row in rows if row["token"] != trigger["row"]]
    tokens = [row["token"] for row in rows]
    if part in (OPEN, ADD):
        active = {"row": tokens[-1] if part == ADD else tokens[0], "part": components[0].key}
    elif not isinstance(active, Mapping) or active.get("row") not in tokens:
        active = {"row": tokens[0], "part": components[0].key} if tokens else None
    return dict(rows=_rows(group, key, rows, components, targets), active=active, mode=shown_mode)


@callback(
    Output(_match(MODE_HELP), "children"),
    Output(_match(INTRO), "children"),
    Input(_match(MODE), "value"),
    State(_match(SPEC), "data"),
    prevent_initial_call=True,
)
def explain_mode(mode, spec):
    return mode_help(spec["layout"], mode), intro(spec["layout"], mode)


@callback(
    Output(_match(PARAMS, row=MATCH, part=MATCH), "children"),
    Input(_match(KIND, row=MATCH, part=MATCH), "value"),
    State(_match(PARAM, row=MATCH, part=MATCH, param=ALL), "id"),
    State(_match(PARAM, row=MATCH, part=MATCH, param=ALL), "value"),
    State(_match(SPEC), "data"),
    State(_match(MODE), "value"),
    State(_match(CONTEXT), "data"),
    prevent_initial_call=True,
)
def change_distribution(kind, param_ids, values, spec, mode, context):
    """Parameter fields of a component whose distribution changed (shared names keep values)."""
    trigger = ctx.triggered_id
    component = next(c for c in components_for(spec, mode, context) if c.key == trigger["part"])
    previous = {component_id["param"]: value for component_id, value in zip(param_ids, values, strict=True)}
    return _param_fields(trigger["group"], trigger["key"], trigger["row"], component, kind, previous)


def _message(result: Review, agents: list[int] | None, per: str = "") -> list:
    """Problems of the rows, or a confirmation; ``per`` names the target, if rows have one."""
    if not result.groups:
        return [compact_alert("Add at least one row.", "danger")]
    notes = [f"Row {n}. {error}" for n, error in enumerate(result.errors, start=1) if error]
    notes += list(result.coverage)
    if agents is None:
        notes.append("The network is not drawn yet, so the agents cannot be checked.")
    if notes:
        return [compact_alert(html.Ul([html.Li(n) for n in notes], className="mb-0 ps-3"), "danger")]
    each = f" for each {per}" if per else ""
    return [compact_alert(f"All {len(agents)} agents are in exactly one row{each}.", "success")]


def preview(row: Mapping[str, Any] | None, number: int, component: Component | None, axis_label: str,
            targets: Sequence[str] = ()):
    """Density plot of one component of a row, or a placeholder saying why there is none."""
    if row is None or component is None:
        return empty_figure("Add a row to see its distribution.")
    name = component.label
    target = row.get("target")
    if targets and isinstance(target, int) and 0 <= target < len(targets):
        name = f"{name} {targets[target]}".strip()
    label = f", {name}" if name else ""
    try:
        part = parse_part(row["values"].get(component.key), component)
    except ValueError:
        return empty_figure(f"Row {number}{label}: fix the values to see the distribution.")
    distribution, values, domain = part.distribution, part.values, component.domain
    x, y = distribution.density(values, domain)
    mass = distribution.mass(values, domain)
    note = ""
    if mass < 1 - 1e-3:
        note = (f"{mass:.1%} of this distribution lies in {domain.describe()}; it is restricted to "
                "that range and rescaled.")
    title = f"Row {number}{label}: {distribution.describe(values, domain)}"
    return density_figure(x, y, domain.low, domain.high, title, name or axis_label, note,
                          point=distribution.key == "constant")


def _active(active: Any, tokens: list[str], keys: list[str]) -> dict[str, str] | None:
    """The row and component to plot: the one last clicked or edited, else the previous one."""
    chosen = dict(active) if isinstance(active, Mapping) else {}
    touched = [i for i in ctx.triggered_prop_ids.values() if isinstance(i, Mapping) and "row" in i]
    if touched:
        with_part = [i for i in touched if "part" in i]
        target = with_part[0] if with_part else touched[0]
        part = target.get("part") or (chosen.get("part") if chosen.get("row") == target["row"] else None)
        chosen = {"row": target["row"], "part": part}
    if chosen.get("row") not in tokens:
        chosen = {"row": tokens[0]} if tokens else {}
    if not chosen:
        return None
    if chosen.get("part") not in keys:
        chosen["part"] = keys[0]
    return chosen


@callback(
    output=dict(
        figure=Output(_match(GRAPH), "figure"),
        message=Output(_match(MESSAGE), "children"),
        disabled=Output(_match(ACCEPT), "disabled"),
        invalid=Output(_match(AGENTS, row=ALL), "invalid"),
        row_classes=Output(_match(ROW, row=ALL), "className"),
        line_classes=Output(_match(LINE, row=ALL, part=ALL), "className"),
        active=Output(_match(ACTIVE), "data"),
    ),
    inputs=dict(
        agents=Input(_match(AGENTS, row=ALL), "value"),
        kinds=Input(_match(KIND, row=ALL, part=ALL), "value"),
        params=Input(_match(PARAM, row=ALL, part=ALL, param=ALL), "value"),
        targets=Input(_match(TARGET, row=ALL), "value"),
        row_clicks=Input(_match(ROW, row=ALL), "n_clicks"),
        line_clicks=Input(_match(LINE, row=ALL, part=ALL), "n_clicks"),
        context=Input(_match(CONTEXT), "data"),
    ),
    state=dict(
        agent_ids=State(_match(AGENTS, row=ALL), "id"),
        kind_ids=State(_match(KIND, row=ALL, part=ALL), "id"),
        param_ids=State(_match(PARAM, row=ALL, part=ALL, param=ALL), "id"),
        target_ids=State(_match(TARGET, row=ALL), "id"),
        line_ids=State(_match(LINE, row=ALL, part=ALL), "id"),
        spec=State(_match(SPEC), "data"),
        mode=State(_match(MODE), "value"),
        active=State(_match(ACTIVE), "data"),
    ),
    prevent_initial_call=True,
)
def check_rows(agents, kinds, params, targets, row_clicks, line_clicks, context, agent_ids,
               kind_ids, param_ids, target_ids, line_ids, spec, mode, active):
    """Check the rows on every change, mark what is being edited and plot its distribution."""
    rows = rows_from_inputs(agent_ids, agents, kind_ids, kinds, param_ids, params, target_ids, targets)
    components, targets = components_for(spec, mode, context), targets_for(spec, mode, context)
    tokens = [row["token"] for row in rows]
    active = _active(active, tokens, [c.key for c in components])
    known = _agents(context)
    result = review(rows, components, known, targets, LAYOUTS.get(spec["layout"]).target_name)
    if active is None:
        figure = preview(None, 0, None, spec["axis"])
    else:
        index = tokens.index(active["row"])
        component = next(c for c in components if c.key == active["part"])
        figure = preview(rows[index], index + 1, component, spec["axis"], targets)
    current = active or {}
    return dict(
        figure=figure, message=_message(result, known, LAYOUTS.get(spec["layout"]).target_name
                                        if targets else ""), disabled=not result.valid,
        invalid=[_agents_error(row) for row in rows],
        row_classes=[ACTIVE_ROW_CLASS if t == current.get("row") else "dist-row" for t in tokens],
        line_classes=[ACTIVE_LINE_CLASS if (i["row"], i["part"]) == (current.get("row"), current.get("part"))
                      else "dist-line" for i in line_ids],
        active=active,
    )
