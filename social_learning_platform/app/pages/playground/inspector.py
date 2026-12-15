"""Inspector: show and edit the selected agent or tie."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

import dash_bootstrap_components as dbc
from dash import ALL, Input, Output, State, callback, ctx, html, no_update
from dash.exceptions import PreventUpdate

from ....core.models import MODELS
from ....core.models.shared_interpretations import (
    LOCAL_INTERPRETATION_SELF_WEIGHT,
    LOCAL_INTERPRETATION_WEIGHT,
    scenario_interpretation_self_weight,
    scenario_interpretation_weight,
)
from ....core.parameters import LocalParameter, resolve
from ....core.roles import GROUPS, REGULAR, STUBBORN, STUBBORN_INTERPRETATIONS, TRAITS
from ... import cyto
from ...components.common import compact_alert
from ...components.controls import collect, help_line, info_button, info_id, symbol
from ...state import RESULTS
from . import ids
from .texts import (
    BELIEF_NETWORK_TITLE,
    LOCAL_HINT,
    LOCAL_NOTE,
    LOCAL_SCENARIO_OPTION,
    LOCAL_SHARE_NOTE,
    LOCAL_TITLES,
)

SHARE_DIGITS = 6  # normalised weights are shown and compared rounded
STALE_SELECTION = "The selected agent or tie is no longer in the network: select it again."

# Outputs that show the selection, written by ``inspect`` and by the network editor.
INSPECTOR_FIELDS = {
    "selection": (ids.SELECTION, "data"),
    "empty": (ids.INSPECTOR_EMPTY, "hidden"),
    "node_hidden": (ids.NODE_PANEL, "hidden"),
    "edge_hidden": (ids.EDGE_PANEL, "hidden"),
    "actions_hidden": (ids.ACTIONS, "hidden"),
    "node_title": (ids.NODE_TITLE, "children"),
    "node_role": (ids.NODE_ROLE, "value"),
    "node_stubborn": (ids.NODE_STUBBORN, "value"),
    "node_self": (ids.NODE_SELF, "value"),
    "node_self_share": (ids.NODE_SELF_SHARE, "value"),
    "node_self_fixed": (ids.NODE_SELF_SHARE, "disabled"),
    "node_initial": (ids.NODE_INITIAL, "value"),
    "node_info": (ids.NODE_INFO, "children"),
    "edge_title": (ids.EDGE_TITLE, "children"),
    "edge_weight": (ids.EDGE_WEIGHT, "value"),
    "edge_share": (ids.EDGE_SHARE, "value"),
    "edge_fixed": (ids.EDGE_SHARE, "disabled"),
}
# Inputs that close the inspector.
CLEARS_SELECTION = {f"{ids.DELETE}.n_clicks", f"{ids.MODE}.value"}


def find_element(elements: cyto.Elements, element_id: str | None) -> dict | None:
    return next((e for e in elements if e["data"]["id"] == element_id), None)


def node_title(data: dict, model: str | None = None) -> str:
    role = data.get("role", REGULAR)
    label = MODELS.get(model).group_label(role) if model else GROUPS[role].label
    return f"Agent {data['id']} · {label}"


def stubborn_groups(data: Mapping[str, Any]) -> list[str]:
    """Stubborn role and traits the node holds: the values of the "Stubborn in" checklist."""
    return [group for group in (STUBBORN, *TRAITS) if cyto.holds(data, group)]


def edge_title(source: str, target: str) -> str:
    return f"Agent {source} → agent {target} (agent {target} listens)"


def non_negative(value: Any, label: str) -> float:
    """Number ≥ 0 typed in the inspector; empty is an error."""
    if value is None or value == "" or isinstance(value, bool):
        raise ValueError(f"{label}: enter a number ≥ 0.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label}: enter a number ≥ 0.")
    return number


def initial_opinion(value: Any) -> float | None:
    """Initial opinion in [0, 1]; empty means drawn by the model."""
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("Initial opinion: enter a number between 0 and 1, or leave the field empty.")
    return number


def _stubborn(elements: cyto.Elements, node_id: str, group: str) -> bool:
    """Whether the node ``node_id`` holds role or trait ``group``: its row of that network is eᵢ."""
    return cyto.holds((find_element(elements, node_id) or {"data": {}})["data"], group)


def _share_of(elements: cyto.Elements, source: str, target: str, weight: float) -> float:
    """Normalised trust weight in A; 0 if the listener is stubborn (in beliefs)."""
    if _stubborn(elements, target, STUBBORN):
        return 0.0
    return round(cyto.normalised_weight(float(weight), cyto.other_trust(elements, source, target)),
                 SHARE_DIGITS)


def _self_share_of(elements: cyto.Elements, node_id: str, self_weight: float) -> float:
    """Normalised self-confidence in A; 1 if the agent is stubborn (in beliefs)."""
    if _stubborn(elements, node_id, STUBBORN):
        return 1.0
    return round(cyto.normalised_self_weight(float(self_weight), cyto.incoming_trust(elements, node_id)),
                 SHARE_DIGITS)


def _node_info(elements: cyto.Elements, node_id: str, result: str | None) -> str:
    """Degrees of the agent, plus its final value in the last run if available."""
    listens = sum(e["data"]["target"] == node_id for e in cyto.edges(elements))
    audience = sum(e["data"]["source"] == node_id for e in cyto.edges(elements))
    info = f"Listens to {listens} agents · influences {audience} agents."
    run = RESULTS.get(result) if result else None
    if run and node_id in run.node_ids:
        finals = run.ensemble.agent_series(run.node_ids.index(node_id))[:, -1]
        label = run.result.model.observable_label.lower()
        if finals.size == 1:
            info += f" Final {label}: {finals[0]:.3f}."
        else:
            info += (f" Final {label}: mean {finals.mean():.3f} over {finals.size} seeds "
                     f"(from {finals.min():.3f} to {finals.max():.3f}).")
    return info


def _closed() -> dict[str, Any]:
    return {**dict.fromkeys(INSPECTOR_FIELDS, no_update), "selection": None, "empty": False,
            "node_hidden": True, "edge_hidden": True, "actions_hidden": True}


def _opened(kind: str, element_id: str) -> dict[str, Any]:
    return {**dict.fromkeys(INSPECTOR_FIELDS, no_update), "selection": {"kind": kind, "id": element_id},
            "empty": True, "actions_hidden": False}


def _edge_view(elements: cyto.Elements, source: str, target: str, weight: float) -> dict[str, Any]:
    return {**_opened("edge", f"{source}>{target}"), "node_hidden": True, "edge_hidden": False,
            "edge_title": edge_title(source, target), "edge_weight": weight,
            "edge_share": _share_of(elements, source, target, weight),
            "edge_fixed": _stubborn(elements, target, STUBBORN)}


def inspector_view(elements: cyto.Elements, selection: Mapping[str, Any] | None,
                   result: str | None = None, model: str | None = None) -> dict[str, Any]:
    """Inspector outputs for ``selection`` in ``elements``; closed if it is not there."""
    element = find_element(elements, (selection or {}).get("id"))
    if element is None:
        return _closed()
    data = element["data"]
    if not cyto.is_node(element):
        return _edge_view(elements, data["source"], data["target"], data.get("weight", 1.0))
    self_weight = data.get("self_weight", 1.0)
    return {**_opened("node", data["id"]), "node_hidden": False, "edge_hidden": True,
            "node_title": node_title(data, model), "node_role": data.get("role", REGULAR),
            "node_stubborn": stubborn_groups(data),
            "node_self": self_weight, "node_self_share": _self_share_of(elements, data["id"], self_weight),
            "node_self_fixed": cyto.holds(data, STUBBORN),
            "node_initial": data.get("initial"), "node_info": _node_info(elements, data["id"], result)}


@callback(
    output=dict(
        **{key: Output(component, prop) for key, (component, prop) in INSPECTOR_FIELDS.items()},
        message=Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    ),
    inputs=dict(
        tap_node=Input(ids.GRAPH, "tapNode"),
        tap_edge=Input(ids.GRAPH, "tapEdge"),
        mode=Input(ids.MODE, "value"),
        delete=Input(ids.DELETE, "n_clicks"),
        reverse=Input(ids.REVERSE, "n_clicks"),
    ),
    state=dict(elements=State(ids.GRAPH, "elements"), selection=State(ids.SELECTION, "data"),
               result=State(ids.RESULT, "data"), model=State(ids.MODEL, "value")),
    prevent_initial_call=True,
)
def inspect(tap_node, tap_edge, mode, elements, selection, result, model=None, **_triggers):
    """Open the tapped agent or tie, or close the inspector."""
    triggered = {t["prop_id"] for t in ctx.triggered}
    elements = elements or []
    if f"{ids.REVERSE}.n_clicks" in triggered:
        if not selection or selection.get("kind") != "edge":
            raise PreventUpdate
        edge = find_element(elements, selection["id"])
        if edge is None:
            return {**_closed(), "message": no_update}  # the editor reports the stale selection
        data = edge["data"]
        # Follow the reversed tie, which keeps its weight.
        return {**_edge_view(elements, data["target"], data["source"], data.get("weight", 1.0)),
                "message": None}
    if mode != "select" or triggered & CLEARS_SELECTION:
        return {**_closed(), "message": no_update}
    if f"{ids.GRAPH}.tapNode" in triggered:
        view = inspector_view(elements, {"kind": "node", "id": tap_node["data"]["id"]}, result, model)
    elif f"{ids.GRAPH}.tapEdge" in triggered:
        view = inspector_view(elements, {"kind": "edge", "id": tap_edge["data"]["id"]})
    else:
        raise PreventUpdate
    return {**view, "message": None}


# --- Own parameter values of the inspected agent or tie ---------------------------------------

LOCAL_GROUPS = {"node": (ids.NODE_LOCAL, ids.NODE_LOCAL_PARAM), "edge": (ids.EDGE_LOCAL, ids.EDGE_LOCAL_PARAM)}
SHARE_GROUPS = {"node": ids.NODE_LOCAL_SHARE, "edge": ids.EDGE_LOCAL_SHARE}


def model_context(model: str, model_ids: list, model_values: list) -> dict[str, Any]:
    """Model parameters of the panel, complete (defaults for missing or empty controls)."""
    values = {k: v for k, v in collect(model_ids or [], model_values or []).items() if v is not None}
    return resolve(MODELS.get(model).parameters, values)


def _choice_key(param: LocalParameter, value: Any, context: dict[str, Any]) -> Any:
    """Option key whose text is ``value`` (a select returns strings); ``value`` if none is."""
    return next((key for key, _ in param.options(context) if str(key) == str(value)), value)


def _is_number(text: Any) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


def _local_control(param: LocalParameter, value: Any, context: dict[str, Any], group: str,
                   used: float | None = None) -> Any:
    """Field for an own value; without one it shows the scenario's, or ``used``, the value the
    last run used, when the scenario only says where it comes from (e.g. drawn)."""
    component_id = {"type": group, "key": param.key}
    if param.options is not None:
        choices = param.options(context)
        options = [{"label": label, "value": str(key)} for key, label in choices]
        if value is not None and str(value) not in {o["value"] for o in options}:
            options.append({"label": f"{value} (not available)", "value": str(value)})
        scenario = LOCAL_SCENARIO_OPTION
        shown = next((label for key, label in choices if used is not None and key == used), None)
        if shown:
            scenario = f"{scenario}: {shown}"
        return dbc.Select(id=component_id, size="sm", value="" if value is None else str(value),
                          options=[{"label": scenario, "value": ""}, *options])
    scenario = param.fallback(context) if param.fallback else context.get(param.key)
    if isinstance(scenario, (int, float)):
        scenario = f"{scenario:g}"
    if used is not None and scenario and not _is_number(scenario):
        placeholder = f"{used:.4g} ({scenario})"
    else:
        placeholder = f"{scenario} (scenario)" if scenario else "scenario"
    # no min/max: an out-of-range value must reach the server and be reported
    return dbc.Input(id=component_id, type="number", step="any", size="sm", value=value,
                     placeholder=placeholder)


def _share_control(kind: str, key: str, share: float | None, used: float | None = None,
                   fixed: bool = False) -> dbc.Col:
    """Normalised twin of an own weight. While it depends on weights drawn at random it is
    empty, showing ``used``, its value in the last run, if known. ``fixed``: set by stubbornness."""
    placeholder = None if share is not None else "random" if used is None else f"{used:.4g} (random)"
    # no min/max: an out-of-range value must reach the server and be reported
    field = dbc.Input(id={"type": SHARE_GROUPS[kind], "key": key}, type="number", step="any",
                      size="sm", value=share, placeholder=placeholder, disabled=fixed)
    return dbc.Col([dbc.Label("Normalised, 0 to 1", className="param-label"), field], xs=6)


def local_fields(kind: str, params: tuple[LocalParameter, ...], local: dict[str, Any],
                 context: dict[str, Any], shares: Mapping[str, float | None] | None = None,
                 used: Mapping[str, float] | None = None, fixed: frozenset[str] = frozenset()) -> list:
    """Fields for the own values ``local`` of the inspected agent or tie that the model uses
    (none if there are no such values).

    Values with a section are grouped under its title. A key of ``shares`` gets a normalised
    field next to it, holding the given value; disabled for a key of ``fixed``. ``used`` holds
    the values the last run used (``share:<key>`` for a normalised one).
    """
    params = tuple(p for p in params if p.used(context))
    if not params:
        return []
    shares, used = shares or {}, used or {}
    container, group = LOCAL_GROUPS[kind]
    sections: dict[str | None, list[LocalParameter]] = {}
    for p in params:
        sections.setdefault(p.section, []).append(p)
    fields = []
    for section in sorted(sections, key=lambda s: s is not None):  # the model's own values first
        columns = []
        for p in sections[section]:
            columns.append(dbc.Col([dbc.Label([p.parameter.label, " ", symbol(p.parameter.symbol)],
                                              className="param-label"),
                                    _local_control(p, local.get(p.key), context, group,
                                                   used.get(p.key))], xs=6))
            if p.key in shares:
                columns.append(_share_control(kind, p.key, shares[p.key], used.get(f"share:{p.key}"),
                                              p.key in fixed))
        fields += [html.Div(section or LOCAL_TITLES[kind], className="local-title"),
                   dbc.Row(columns, className="g-2")]
    note = [html.P(LOCAL_NOTE), *(html.P([html.Strong(p.parameter.label), ": ", p.parameter.help])
                                  for p in params)]
    if shares:
        note.append(html.P(LOCAL_SHARE_NOTE))
    return [*fields, help_line(LOCAL_HINT, info_button(info_id(container), "own values", note))]


def read_local(params: tuple[LocalParameter, ...], field_ids: list, values: list,
               context: dict[str, Any], current: dict[str, Any]) -> dict[str, Any]:
    """``current`` updated with the fields shown for ``params``; an empty field removes its value.

    Raises ``ValueError`` naming the field if a value is not accepted.
    """
    shown = {p.key: p for p in params}
    updated = dict(current or {})
    for key, value in collect(field_ids or [], values or []).items():
        param = shown.get(key)
        if param is None:
            continue
        if value is None or value == "":
            updated.pop(key, None)
            continue
        if param.options is not None:
            value = _choice_key(param, value, context)
        updated[key] = param.check(value, context)
    return updated


@callback(
    Output(ids.NODE_LOCAL, "children"),
    Output(ids.EDGE_LOCAL, "children"),
    Input(ids.SELECTION, "data"),
    Input(ids.NODE_ROLE, "value"),
    Input(ids.MODEL, "value"),
    Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    State(ids.GRAPH, "elements"),
    Input(ids.RESULT, "data"),
)
def show_local_fields(selection, role, model, model_values, model_ids, elements, result=None):
    """Fields for the own values the model lets the inspected agent (in the chosen role) or tie
    hold, showing the values the last run used where the scenario does not give a number."""
    element = find_element(elements or [], (selection or {}).get("id"))
    if element is None:
        return [], []
    spec, context = MODELS.get(model), model_context(model, model_ids, model_values)
    local = element["data"].get(cyto.LOCAL) or {}
    used = _values_used(result, model, element)
    if cyto.is_node(element):
        params = spec.local_parameters_for(role or REGULAR)
        fixed = _fixed(spec, params, element["data"])
        shares = {}
        if LOCAL_INTERPRETATION_SELF_WEIGHT in params and LOCAL_INTERPRETATION_SELF_WEIGHT.used(context):
            shares[LOCAL_INTERPRETATION_SELF_WEIGHT.key] = _interpretation_self_share(
                elements, element["data"]["id"], context, local.get(LOCAL_INTERPRETATION_SELF_WEIGHT.key))
        return local_fields("node", params, local, context, shares, used, fixed), []
    listener = find_element(elements, element["data"]["target"]) or {"data": {}}
    params = spec.local_parameters_for(None)
    fixed = _fixed(spec, params, listener["data"])
    shares = {}
    if LOCAL_INTERPRETATION_WEIGHT in params and LOCAL_INTERPRETATION_WEIGHT.used(context):
        data = element["data"]
        shares[LOCAL_INTERPRETATION_WEIGHT.key] = _interpretation_share(
            elements, data["source"], data["target"], context, local.get(LOCAL_INTERPRETATION_WEIGHT.key))
    return [], local_fields("edge", params, local, context, shares, used, fixed)


def _fixed(spec, params: tuple[LocalParameter, ...], listener: Mapping[str, Any]) -> frozenset[str]:
    """Keys of ``params`` weighing a network the ``listener`` node is stubborn in."""
    stubborn = {c.key for c in spec.channels if cyto.holds(listener, c.stubborn)}
    return frozenset(p.key for p in params if p.channel in stubborn)


def stubborn_note(elements: cyto.Elements, edge_id: str | None, model: str) -> str | None:
    """Which channels do not use the tie ``edge_id``: those its listener is stubborn in."""
    edge = find_element(elements, edge_id)
    if edge is None or cyto.is_node(edge):
        return None
    listener = (find_element(elements, edge["data"]["target"]) or {"data": {}})["data"]
    spec = MODELS.get(model)
    unused = [c.network for c in spec.channels if cyto.holds(listener, c.stubborn)]
    if not unused:
        return None
    return (f"Agent {edge['data']['target']} is stubborn, so it listens to nobody in: "
            f"{', '.join(unused)}. That network does not use this tie; its values are kept for when "
            "the agent stops being stubborn.")


@callback(
    Output(ids.EDGE_NOTE, "children"),
    Input(ids.SELECTION, "data"),
    Input(ids.MODEL, "value"),
    Input(ids.VERSION, "data"),
    State(ids.GRAPH, "elements"),
)
def show_edge_note(selection, model, _, elements):
    """Note on the inspected tie when a channel does not use it."""
    if (selection or {}).get("kind") != "edge":
        return None
    return stubborn_note(elements or [], selection.get("id"), model)


@callback(
    Output(ids.NODE_ROLE, "value", allow_duplicate=True),
    Output(ids.NODE_STUBBORN, "value", allow_duplicate=True),
    Input(ids.NODE_ROLE, "value"),
    Input(ids.NODE_STUBBORN, "value"),
    prevent_initial_call=True,
)
def sync_stubborn(role, stubborn):
    """Keep the role and the "Stubborn in" checklist in step: the first channel's stubborn
    agents are those with the stubborn role."""
    stubborn = list(stubborn or [])
    if ctx.triggered_id == ids.NODE_ROLE:
        wanted = [g for g in stubborn if g != STUBBORN] + ([STUBBORN] if role == STUBBORN else [])
        if sorted(wanted) == sorted(stubborn):
            raise PreventUpdate
        return no_update, wanted
    if STUBBORN in stubborn and role != STUBBORN:
        return STUBBORN, no_update
    if STUBBORN not in stubborn and role == STUBBORN:
        return REGULAR, no_update
    raise PreventUpdate


def _values_used(result: str | None, model: str, element: Mapping[str, Any]) -> dict[str, float]:
    """Values of the local parameters the last run used for the agent or tie ``element``, if
    that run was of ``model`` and had it; ``share:<key>`` holds the normalised A' weight."""
    run = RESULTS.get(result) if result else None
    if run is None or run.result.model.key != model:
        return {}
    simulated, index = run.result.model, {node: i for i, node in enumerate(run.node_ids)}
    matrix = getattr(simulated, "interpretation_weights", None)
    data = element["data"]
    if cyto.is_node(element):
        agent = index.get(str(data["id"]))
        if agent is None:
            return {}
        used = {key: values[agent].item() for key, values in simulated.values_used.items()}
        if matrix is not None:
            used[f"share:{LOCAL_INTERPRETATION_SELF_WEIGHT.key}"] = float(matrix[agent, agent])
        return used
    source, target = index.get(str(data["source"])), index.get(str(data["target"]))
    if source is None or target is None:
        return {}
    used = {key: ties[(source, target)] for key, ties in simulated.tie_values_used.items()
            if (source, target) in ties}
    if matrix is not None:
        used[f"share:{LOCAL_INTERPRETATION_WEIGHT.key}"] = float(matrix[target, source])
    return used


@callback(
    Output(ids.NODE_BELIEF_TITLE, "children"),
    Output(ids.EDGE_BELIEF_TITLE, "children"),
    Input(ids.SELECTION, "data"),
    Input(ids.NODE_ROLE, "value"),
    Input(ids.MODEL, "value"),
    Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
)
def show_belief_title(selection, role, model, model_values, model_ids):
    """Name the belief network above the agent's self-confidence or the tie's trust weight when
    the agent (in the chosen role) or tie also has values in another network."""
    kind = (selection or {}).get("kind")
    if kind not in ("node", "edge"):
        return None, None
    context = model_context(model, model_ids, model_values)
    params = MODELS.get(model).local_parameters_for((role or REGULAR) if kind == "node" else None)
    title = BELIEF_NETWORK_TITLE if any(p.section and p.used(context) for p in params) else None
    return (title, None) if kind == "node" else (None, title)


# --- Interpretation network A' (shared-interpretations model) ---------------------------------

def _interpretation_weight(data: Mapping[str, Any], context: Mapping[str, Any]) -> float | None:
    """A' weight of a tie: its own value, else the scenario's (``None``: drawn at random)."""
    own = (data.get(cyto.LOCAL) or {}).get(LOCAL_INTERPRETATION_WEIGHT.key)
    if own is not None:
        return float(own)
    return scenario_interpretation_weight(context, float(data.get("weight", 1.0)))


def _interpretation_self_weight(elements: cyto.Elements, node_id: str,
                                context: Mapping[str, Any]) -> float:
    """A' weight of an agent on itself: its own value, else the scenario's."""
    data = (find_element(elements, node_id) or {}).get("data", {})
    own = (data.get(cyto.LOCAL) or {}).get(LOCAL_INTERPRETATION_SELF_WEIGHT.key)
    if own is not None:
        return float(own)
    return scenario_interpretation_self_weight(context, float(data.get("self_weight", 1.0)))


def _interpretation_trust(elements: cyto.Elements, target: str, context: Mapping[str, Any],
                          excluding: str | None = None) -> float | None:
    """Total A' weight the listener ``target`` gives to others, the tie from ``excluding`` left
    out (``None``: some of it is drawn at random)."""
    total = 0.0
    for edge in cyto.edges(elements):
        data = edge["data"]
        if data["target"] == target and data["source"] not in (target, excluding):
            weight = _interpretation_weight(data, context)
            if weight is None:
                return None
            total += weight
    return total


def _interpretation_rest(elements: cyto.Elements, source: str, target: str,
                         context: Mapping[str, Any]) -> float | None:
    """What the listener ``target`` weighs in A' besides the tie from ``source`` (``None``: random)."""
    trust = _interpretation_trust(elements, target, context, excluding=source)
    return None if trust is None else trust + _interpretation_self_weight(elements, target, context)


def _interpretation_self_share(elements: cyto.Elements, node_id: str, context: Mapping[str, Any],
                               weight: Any) -> float | None:
    """Normalised A' weight of an agent on itself with own value ``weight`` (``None``: the
    scenario's); 1 if the agent is stubborn in interpretations."""
    if _stubborn(elements, node_id, STUBBORN_INTERPRETATIONS):
        return 1.0
    if weight is None or weight == "":
        weight = _interpretation_self_weight(elements, node_id, context)
    trust = _interpretation_trust(elements, node_id, context)
    if trust is None or not _valid_weight(weight):
        return None
    return round(cyto.normalised_self_weight(float(weight), trust), SHARE_DIGITS)


def _interpretation_share(elements: cyto.Elements, source: str, target: str,
                          context: Mapping[str, Any], weight: Any) -> float | None:
    """Normalised A' weight of a tie with own value ``weight`` (``None``: the scenario's); 0 if
    the listener is stubborn in interpretations."""
    if _stubborn(elements, target, STUBBORN_INTERPRETATIONS):
        return 0.0
    if weight is None or weight == "":
        tie = find_element(elements, f"{source}>{target}")
        weight = _interpretation_weight(tie["data"], context) if tie else None
    rest = _interpretation_rest(elements, source, target, context)
    if weight is None or rest is None or not _valid_weight(weight):
        return None
    return round(cyto.normalised_weight(float(weight), rest), SHARE_DIGITS)


def _valid_weight(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def _sync_weight_and_share(
    weight_changed: bool,
    weight: Any,
    share: Any,
    share_of: Callable[[float], float],
    weight_for: Callable[[float, float], float],
) -> tuple[Any, Any, Any]:
    """Outputs (weight, share, message) keeping a weight and its normalised share in step.

    ``share_of(weight)`` gives the rounded share; ``weight_for(share, current)`` the weight
    giving ``share`` (``ValueError`` if none does). Values that already agree change nothing.
    """
    if weight_changed:
        if not _valid_weight(weight):
            raise PreventUpdate  # Apply reports an invalid weight
        new_share = share_of(weight)
        if _valid_weight(share) and round(share, SHARE_DIGITS) == new_share:
            raise PreventUpdate
        return no_update, new_share, no_update
    if share is None:
        raise PreventUpdate  # field being cleared or typed: wait for a number
    if _valid_weight(weight) and share_of(weight) == round(share, SHARE_DIGITS):
        raise PreventUpdate
    try:
        new_weight = weight_for(float(share), float(weight) if _valid_weight(weight) else 0.0)
    except ValueError as error:
        return no_update, no_update, compact_alert(str(error))
    return float(f"{new_weight:.12g}"), no_update, None


@callback(
    Output(ids.EDGE_WEIGHT, "value", allow_duplicate=True),
    Output(ids.EDGE_SHARE, "value", allow_duplicate=True),
    Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    Input(ids.EDGE_WEIGHT, "value"),
    Input(ids.EDGE_SHARE, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.SELECTION, "data"),
    prevent_initial_call=True,
)
def sync_edge_weight(weight, share, elements, selection):
    """Keep the selected tie's trust weight and normalised weight in step."""
    if not selection or selection.get("kind") != "edge":
        raise PreventUpdate
    source, _, target = selection["id"].partition(">")
    elements = elements or []
    if _stubborn(elements, target, STUBBORN):
        raise PreventUpdate  # its share stays 0
    rest = cyto.other_trust(elements, source, target)
    return _sync_weight_and_share(
        ctx.triggered_id == ids.EDGE_WEIGHT, weight, share,
        share_of=lambda w: _share_of(elements, source, target, w),
        weight_for=lambda s, current: cyto.weight_for_share(s, rest, current),
    )


@callback(
    Output(ids.NODE_SELF, "value", allow_duplicate=True),
    Output(ids.NODE_SELF_SHARE, "value", allow_duplicate=True),
    Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    Input(ids.NODE_SELF, "value"),
    Input(ids.NODE_SELF_SHARE, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.SELECTION, "data"),
    prevent_initial_call=True,
)
def sync_self_weight(self_weight, share, elements, selection):
    """Keep the selected agent's self-confidence and its normalised value in step."""
    if not selection or selection.get("kind") != "node":
        raise PreventUpdate
    node_id = selection["id"]
    elements = elements or []
    if _stubborn(elements, node_id, STUBBORN):
        raise PreventUpdate  # its share stays 1
    trust = cyto.incoming_trust(elements, node_id)
    return _sync_weight_and_share(
        ctx.triggered_id == ids.NODE_SELF, self_weight, share,
        share_of=lambda s: _self_share_of(elements, node_id, s),
        weight_for=lambda share_, current: cyto.self_weight_for_share(share_, trust, current),
    )


INTERPRETATION_WEIGHT_ID = {"type": ids.EDGE_LOCAL_PARAM, "key": LOCAL_INTERPRETATION_WEIGHT.key}
INTERPRETATION_SHARE_ID = {"type": ids.EDGE_LOCAL_SHARE, "key": LOCAL_INTERPRETATION_WEIGHT.key}


@callback(
    Output(INTERPRETATION_WEIGHT_ID, "value", allow_duplicate=True),
    Output(INTERPRETATION_SHARE_ID, "value", allow_duplicate=True),
    Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    Input(INTERPRETATION_WEIGHT_ID, "value"),
    Input(INTERPRETATION_SHARE_ID, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.SELECTION, "data"),
    State(ids.MODEL, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    prevent_initial_call=True,
)
def sync_interpretation_weight(weight, share, elements, selection, model, model_values, model_ids):
    """Keep the selected tie's interpretation weight and its normalised value in step."""
    if not selection or selection.get("kind") != "edge":
        raise PreventUpdate
    source, _, target = selection["id"].partition(">")
    elements = elements or []
    if _stubborn(elements, target, STUBBORN_INTERPRETATIONS):
        raise PreventUpdate  # its share stays 0
    context = model_context(model, model_ids, model_values)
    weight_changed = ctx.triggered_id == INTERPRETATION_WEIGHT_ID
    rest = _interpretation_rest(elements, source, target, context)
    if weight_changed and (weight is None or weight == "" or rest is None):
        # Scenario value or random weights: the share follows, it cannot be edited back.
        new_share = _interpretation_share(elements, source, target, context, weight)
        if new_share == share:
            raise PreventUpdate
        return no_update, new_share, no_update
    if not weight_changed and rest is None:
        return no_update, no_update, compact_alert(
            "The normalised weight is unknown while this listener's other interpretation weights "
            "are drawn at random: set the interpretation weight instead.")
    return _sync_weight_and_share(
        weight_changed, weight, share,
        share_of=lambda w: round(cyto.normalised_weight(float(w), rest), SHARE_DIGITS),
        weight_for=lambda s, current: cyto.weight_for_share(s, rest, current),
    )


INTERPRETATION_SELF_ID = {"type": ids.NODE_LOCAL_PARAM, "key": LOCAL_INTERPRETATION_SELF_WEIGHT.key}
INTERPRETATION_SELF_SHARE_ID = {"type": ids.NODE_LOCAL_SHARE, "key": LOCAL_INTERPRETATION_SELF_WEIGHT.key}


@callback(
    Output(INTERPRETATION_SELF_ID, "value", allow_duplicate=True),
    Output(INTERPRETATION_SELF_SHARE_ID, "value", allow_duplicate=True),
    Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    Input(INTERPRETATION_SELF_ID, "value"),
    Input(INTERPRETATION_SELF_SHARE_ID, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.SELECTION, "data"),
    State(ids.MODEL, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    prevent_initial_call=True,
)
def sync_interpretation_self_weight(weight, share, elements, selection, model, model_values, model_ids):
    """Keep the selected agent's interpretation self-confidence and its normalised value in step."""
    if not selection or selection.get("kind") != "node":
        raise PreventUpdate
    node_id, elements = selection["id"], elements or []
    if _stubborn(elements, node_id, STUBBORN_INTERPRETATIONS):
        raise PreventUpdate  # its share stays 1
    context = model_context(model, model_ids, model_values)
    weight_changed = ctx.triggered_id == INTERPRETATION_SELF_ID
    trust = _interpretation_trust(elements, node_id, context)
    if weight_changed and (weight is None or weight == "" or trust is None):
        new_share = _interpretation_self_share(elements, node_id, context, weight)
        if new_share == share:
            raise PreventUpdate
        return no_update, new_share, no_update
    if not weight_changed and trust is None:
        return no_update, no_update, compact_alert(
            "The normalised value is unknown while this agent's interpretation weights are drawn "
            "at random: set its interpretation self-confidence instead.")
    return _sync_weight_and_share(
        weight_changed, weight, share,
        share_of=lambda w: round(cyto.normalised_self_weight(float(w), trust), SHARE_DIGITS),
        weight_for=lambda s, current: cyto.self_weight_for_share(s, trust, current),
    )
