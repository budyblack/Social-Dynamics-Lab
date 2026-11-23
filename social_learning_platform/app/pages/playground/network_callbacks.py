"""Network editor: generation, editing, inspector, colouring and playback."""

from __future__ import annotations

import math
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import dash_bootstrap_components as dbc
from dash import Input, Output, Patch, State, callback, ctx, html, no_update
from dash.exceptions import PreventUpdate

from ....core.models import MODELS
from ....core.network import TOPOLOGIES
from ....core.roles import REGULAR, ROLES
from ....core.scenario import SCENARIO_PARAMETERS, Scenario, build_population
from ... import cyto
from ...components.common import icon, role_legend
from ...figures import node_colors
from ...state import RESULTS
from ...theme import color_scale
from . import ids
from .layout import MODES
from .scenario_callbacks import (
    GENERATOR_STATE,
    generator_scenario,
    network_signature,
    parse_positions,
    required_number,
)

PLAYBACK_FRAMES = 150
INSPECTOR_COMMANDS = (ids.APPLY, ids.DELETE, ids.REVERSE)
REPLACING = (None, ids.GENERATE, ids.LOADED)  # triggers that put a whole new network on the canvas
# Panel settings that define the generated network: changing one rebuilds the network,
# unless it was edited by hand (then the edits are kept and a warning is shown).
SETTING_INPUTS = {
    key: ([Input(s.component_id, s.component_property) for s in state] if isinstance(state, list)
          else Input(state.component_id, state.component_property))
    for key, state in GENERATOR_STATE.items() if key != "topology_ids"
}
SETTING_IDS = {ids.TOPOLOGY, ids.N_AGENTS, ids.WEIGHTING, ids.SELF_WEIGHT, ids.SEED,
               *ids.SHARE.values(), *ids.PLACE.values()}
EDITED_WARNING = ("These settings no longer match the network on the canvas, which was edited by "
                  "hand. The network is kept: click Regenerate network to apply the settings "
                  "(this discards the hand edits).")


def _is_setting(trigger: Any) -> bool:
    if isinstance(trigger, Mapping):
        return trigger.get("type") == ids.TOPOLOGY_PARAM
    return trigger in SETTING_IDS


STALE_SELECTION = "The selected agent or tie is no longer in the network: select it again."


def _elements_for(scenario: Scenario, layout: str, positions: dict | None = None) -> cyto.Elements:
    population = build_population(scenario, MODELS.get(scenario.model).roles)
    saved = parse_positions(positions, population.n_agents)
    if saved:
        coordinates = {int(k): (x, y) for k, (x, y) in saved.items()}
    else:
        coordinates = cyto.compute_positions(population.network, layout)
    return cyto.to_elements(population.network, list(population.roles), coordinates,
                            population.initial_opinions)


def _fit_layout() -> dict:
    return {"name": "preset", "fit": True, "padding": 20, "nonce": uuid.uuid4().hex}


def _alert(message: str, color: str = "danger") -> dbc.Alert:
    return dbc.Alert(message, color=color, className="small py-2 mb-0")


def _non_negative(value: Any, label: str) -> float:
    """A number ≥ 0 typed in the inspector; ``None`` (empty or rejected by the browser) is an error."""
    if value is None or value == "" or isinstance(value, bool):
        raise ValueError(f"{label}: enter a number ≥ 0.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label}: enter a number ≥ 0.")
    return number


def _initial_opinion(value: Any) -> float | None:
    if value is None or value == "":
        return None  # empty field: the model draws the initial opinion
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("Initial opinion: enter a number between 0 and 1, or leave the field empty.")
    return number


def _element(elements: cyto.Elements, element_id: str | None) -> dict | None:
    return next((e for e in elements if e["data"]["id"] == element_id), None)


def node_title(data: dict) -> str:
    return f"Agent {data['id']} · {ROLES[data.get('role', REGULAR)].label}"


def edge_title(source: str, target: str) -> str:
    return f"Agent {source} → agent {target} (agent {target} listens)"


def network_info(elements: cyto.Elements) -> str:
    text = f"{len(cyto.nodes(elements))} agents · {len(cyto.edges(elements))} directed ties"
    held = cyto.held_roles(elements)
    if held:
        text += (f" · {held} agent{'s' if held > 1 else ''} shown as regular: this model lacks "
                 "their role, which comes back if you switch to a model that has it")
    return text


@callback(
    output=dict(
        elements=Output(ids.GRAPH, "elements"),
        layout=Output(ids.GRAPH, "layout"),
        pending=Output(ids.PENDING, "data"),
        version=Output(ids.VERSION, "data"),
        info=Output(ids.NETWORK_INFO, "children"),
        error=Output(ids.STATUS, "children", allow_duplicate=True),
        network_message=Output(ids.NETWORK_MESSAGE, "children"),
        inspector_message=Output(ids.INSPECTOR_MESSAGE, "children"),
        node_title=Output(ids.NODE_TITLE, "children", allow_duplicate=True),
        source=Output(ids.NETWORK_SOURCE, "data"),
    ),
    inputs=dict(
        generate=Input(ids.GENERATE, "n_clicks"),
        **SETTING_INPUTS,
        loaded=Input(ids.LOADED, "data"),
        relayout=Input(ids.RELAYOUT, "n_clicks"),
        tap_node=Input(ids.GRAPH, "tapNode"),
        tap_edge=Input(ids.GRAPH, "tapEdge"),
        add=Input(ids.ADD_NODE, "n_clicks"),
        apply=Input(ids.APPLY, "n_clicks"),
        delete=Input(ids.DELETE, "n_clicks"),
        reverse=Input(ids.REVERSE, "n_clicks"),
        model=Input(ids.MODEL, "value"),
        mode=Input(ids.MODE, "value"),
    ),
    state=dict(
        elements=State(ids.GRAPH, "elements"),
        pending=State(ids.PENDING, "data"),
        version=State(ids.VERSION, "data"),
        selection=State(ids.SELECTION, "data"),
        paint_role=State(ids.PAINT_ROLE, "value"),
        two_way=State(ids.TWO_WAY, "value"),
        layout_name=State(ids.LAYOUT, "value"),
        node_role=State(ids.NODE_ROLE, "value"),
        node_self=State(ids.NODE_SELF, "value"),
        node_initial=State(ids.NODE_INITIAL, "value"),
        edge_weight=State(ids.EDGE_WEIGHT, "value"),
        topology_ids=GENERATOR_STATE["topology_ids"],
        source=State(ids.NETWORK_SOURCE, "data"),
    ),
    prevent_initial_call="initial_duplicate",
)
def edit_network(**kw):
    """Single reducer for every change to the network shown in the editor."""
    triggered = {t["prop_id"] for t in ctx.triggered}
    # A loaded scenario also changes the model in the same cycle; loading must win.
    trigger = ids.LOADED if f"{ids.LOADED}.data" in triggered else ctx.triggered_id
    before = kw["elements"] or []
    elements, pending, layout, title = before, kw["pending"], no_update, no_update
    allowed = MODELS.get(kw["model"]).roles
    selection = kw["selection"] or {}
    source = kw["source"] or {}
    new_source = no_update
    quiet = dict.fromkeys(("elements", "layout", "pending", "version", "info", "error",
                           "network_message", "inspector_message", "node_title", "source"), no_update)
    try:
        if _is_setting(trigger) and trigger != ids.LOADED:
            scenario = generator_scenario(kw)
            if network_signature(scenario) == source.get("signature"):
                return {**quiet, "network_message": None}  # e.g. controls refreshed after a load
            if source.get("edited"):
                return {**quiet, "network_message": _alert(EDITED_WARNING, "warning")}
            trigger = ids.GENERATE  # rebuild the network from the new settings
        if trigger in (None, ids.GENERATE):
            scenario = generator_scenario(kw)
            elements = _elements_for(scenario, kw["layout_name"])
            layout, pending = _fit_layout(), None
            new_source = {"signature": network_signature(scenario), "edited": False}
        elif trigger == ids.LOADED:
            scenario = Scenario.from_dict(kw["loaded"]["scenario"])
            elements = _elements_for(scenario, TOPOLOGIES.get(scenario.topology).layout,
                                     kw["loaded"].get("positions"))
            layout, pending = _fit_layout(), None
            # Unless the file/session says otherwise, a loaded network counts as hand-edited:
            # settings changes must not silently wipe it.
            edited = kw["loaded"].get("edited")
            new_source = {"signature": network_signature(scenario),
                          "edited": scenario.is_explicit if edited is None else bool(edited)}
        elif trigger == ids.RELAYOUT:
            network = cyto.from_elements(elements)[0]
            elements = cyto.with_positions(elements, cyto.compute_positions(network, kw["layout_name"]))
            layout = _fit_layout()
        elif trigger == ids.MODE:
            pending = None
        elif trigger == ids.MODEL:
            elements, pending = cyto.restrict_roles(elements, allowed), None
        elif trigger == ids.ADD_NODE:
            role = kw["paint_role"] if kw["mode"] == "paint" and kw["paint_role"] in allowed else REGULAR
            self_weight = required_number(kw["self_weight"], SCENARIO_PARAMETERS["self_weight"])
            elements = cyto.add_node(elements, role, self_weight)
        elif trigger == ids.GRAPH and f"{ids.GRAPH}.tapNode" in triggered:
            node_id = kw["tap_node"]["data"]["id"]
            if kw["mode"] == "connect":
                if pending == node_id:
                    pending = None  # clicking the first agent again cancels the tie
                elif cyto.has_element(elements, pending):
                    elements = cyto.add_edge(elements, pending, node_id, mutual=kw["two_way"])
                    pending = None
                else:
                    pending = node_id
            elif kw["mode"] == "paint" and kw["paint_role"] in allowed:
                elements = cyto.update_data(elements, node_id, role=kw["paint_role"],
                                            **{cyto.HELD_ROLE: None})
            elif kw["mode"] == "delete":
                elements = cyto.remove(elements, node_id)
            else:
                raise PreventUpdate
        elif trigger == ids.GRAPH:
            if kw["mode"] != "delete":
                raise PreventUpdate
            elements = cyto.remove(elements, kw["tap_edge"]["data"]["id"])
        elif trigger in INSPECTOR_COMMANDS:
            if not selection:
                raise PreventUpdate
            if not cyto.has_element(elements, selection.get("id")):
                raise ValueError(STALE_SELECTION)
            kind = selection.get("kind")
            if trigger == ids.APPLY and kind == "node":
                elements = cyto.update_data(
                    elements, selection["id"],
                    role=kw["node_role"] if kw["node_role"] in allowed else REGULAR,
                    self_weight=_non_negative(kw["node_self"], "Self-confidence s"),
                    initial=_initial_opinion(kw["node_initial"]),
                    **{cyto.HELD_ROLE: None},
                )
                title = node_title(_element(elements, selection["id"])["data"])
            elif trigger == ids.APPLY and kind == "edge":
                elements = cyto.update_data(elements, selection["id"],
                                            weight=_non_negative(kw["edge_weight"], "Trust weight"))
            elif trigger == ids.DELETE:
                elements = cyto.remove(elements, selection["id"])
            elif trigger == ids.REVERSE and kind == "edge":
                elements = cyto.reverse_edge(elements, selection["id"])
            else:
                raise PreventUpdate
        else:
            raise PreventUpdate
    except ValueError as error:
        target = ("network_message" if trigger in (None, ids.GENERATE) or _is_setting(trigger)
                  else "inspector_message" if trigger in INSPECTOR_COMMANDS else "error")
        return {**quiet, target: _alert(str(error))}

    replaced = trigger in REPLACING
    changed = replaced or elements != before
    # Re-simulate when the network or the model changed; a pure re-layout or a no-op edit
    # (an existing tie, the same role) does not need a new run.
    rerun = replaced or trigger == ids.MODEL or (changed and trigger != ids.RELAYOUT)
    if not replaced and changed and trigger not in (ids.RELAYOUT, ids.MODEL) and source:
        new_source = {**source, "edited": True}  # a hand edit: settings changes no longer rebuild
    return dict(
        elements=elements if changed else no_update,
        layout=layout,
        pending=pending,
        version=(kw["version"] or 0) + 1 if rerun else no_update,
        info=network_info(elements),
        error=None if rerun or trigger == ids.RELAYOUT else no_update,
        network_message=None if trigger in (None, ids.GENERATE) else no_update,
        inspector_message=None if trigger in (*INSPECTOR_COMMANDS, *REPLACING, ids.MODE, ids.MODEL)
        else no_update,
        node_title=title,
        source=new_source,
    )


SHARE_DIGITS = 6  # the normalised weight is shown rounded; equal when rounded = unchanged


def _share_of(elements: cyto.Elements, source: str, target: str, weight: float) -> float:
    return round(cyto.normalised_weight(float(weight), cyto.other_trust(elements, source, target)),
                 SHARE_DIGITS)


def _self_share_of(elements: cyto.Elements, node_id: str, self_weight: float) -> float:
    return round(cyto.normalised_self_weight(float(self_weight), cyto.incoming_trust(elements, node_id)),
                 SHARE_DIGITS)


def _edge_fields(elements: cyto.Elements, source: str, target: str, weight: float) -> dict[str, Any]:
    return dict(edge_title=edge_title(source, target), edge_weight=weight,
                edge_share=_share_of(elements, source, target, weight))


def _node_self_fields(elements: cyto.Elements, node_id: str, self_weight: float) -> dict[str, Any]:
    return dict(node_self=self_weight, node_self_share=_self_share_of(elements, node_id, self_weight))


def _valid_weight(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def _sync_weight_and_share(
    weight_changed: bool,
    weight: Any,
    share: Any,
    share_of: Callable[[float], float],
    weight_for: Callable[[float, float], float],
) -> tuple[Any, Any, Any]:
    """Outputs (weight, share, message) keeping an unnormalised weight and its share in step.

    ``share_of(weight)`` is the rounded normalised weight; ``weight_for(share, current)``
    the weight giving ``share`` (``ValueError`` if none does), everything else fixed.
    Values that already agree (e.g. the echo of the other field's update) change
    nothing, so the pair settles.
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
        return no_update, no_update, _alert(str(error))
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
    """Keep the selected tie's trust weight and normalised weight in step while editing.

    The listener's self-confidence and other trust weights stay fixed.
    """
    if not selection or selection.get("kind") != "edge":
        raise PreventUpdate
    source, _, target = selection["id"].partition(">")
    elements = elements or []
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
    """Keep the selected agent's self-confidence and normalised self-confidence in step.

    The agent's trust weights stay fixed.
    """
    if not selection or selection.get("kind") != "node":
        raise PreventUpdate
    node_id = selection["id"]
    elements = elements or []
    trust = cyto.incoming_trust(elements, node_id)
    return _sync_weight_and_share(
        ctx.triggered_id == ids.NODE_SELF, self_weight, share,
        share_of=lambda s: _self_share_of(elements, node_id, s),
        weight_for=lambda share_, current: cyto.self_weight_for_share(share_, trust, current),
    )


@callback(
    Output(ids.MODE_HINT, "children"),
    Output(ids.PAINT_WRAP, "hidden"),
    Input(ids.MODE, "value"),
)
def describe_mode(mode):
    return MODES[mode][2], mode != "paint"


def _degree_text(elements: cyto.Elements, node_id: str) -> str:
    listens = sum(e["data"]["target"] == node_id for e in cyto.edges(elements))
    audience = sum(e["data"]["source"] == node_id for e in cyto.edges(elements))
    return f"Listens to {listens} agents · influences {audience} agents."


# Inputs after which the inspector must forget its selection: the element may be gone,
# or (after Generate / load) an element with the same id may now be a different agent.
CLEARS_SELECTION = {f"{ids.DELETE}.n_clicks", f"{ids.MODE}.value", f"{ids.GENERATE}.n_clicks",
                    f"{ids.LOADED}.data", f"{ids.MODEL}.value"}


@callback(
    output=dict(
        selection=Output(ids.SELECTION, "data"),
        empty=Output(ids.INSPECTOR_EMPTY, "hidden"),
        node_hidden=Output(ids.NODE_PANEL, "hidden"),
        edge_hidden=Output(ids.EDGE_PANEL, "hidden"),
        actions_hidden=Output(ids.ACTIONS, "hidden"),
        node_title=Output(ids.NODE_TITLE, "children"),
        node_role=Output(ids.NODE_ROLE, "value"),
        node_self=Output(ids.NODE_SELF, "value"),
        node_self_share=Output(ids.NODE_SELF_SHARE, "value"),
        node_initial=Output(ids.NODE_INITIAL, "value"),
        node_info=Output(ids.NODE_INFO, "children"),
        edge_title=Output(ids.EDGE_TITLE, "children"),
        edge_weight=Output(ids.EDGE_WEIGHT, "value"),
        edge_share=Output(ids.EDGE_SHARE, "value"),
        message=Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    ),
    inputs=dict(
        tap_node=Input(ids.GRAPH, "tapNode"),
        tap_edge=Input(ids.GRAPH, "tapEdge"),
        mode=Input(ids.MODE, "value"),
        delete=Input(ids.DELETE, "n_clicks"),
        reverse=Input(ids.REVERSE, "n_clicks"),
        generate=Input(ids.GENERATE, "n_clicks"),
        loaded=Input(ids.LOADED, "data"),
        model=Input(ids.MODEL, "value"),
    ),
    state=dict(elements=State(ids.GRAPH, "elements"), selection=State(ids.SELECTION, "data"),
               result=State(ids.RESULT, "data")),
    prevent_initial_call=True,
)
def inspect(tap_node, tap_edge, mode, elements, selection, result, **_triggers):
    """Show the editable properties of the tapped agent or tie."""
    triggered = {t["prop_id"] for t in ctx.triggered}
    elements = elements or []
    blank = {k: no_update for k in ("node_title", "node_role", "node_self", "node_self_share",
                                    "node_initial", "node_info", "edge_title", "edge_weight",
                                    "edge_share", "message")}
    hidden = dict(selection=None, empty=False, node_hidden=True, edge_hidden=True, actions_hidden=True)
    shown = dict(empty=True, actions_hidden=False, message=None)
    if f"{ids.REVERSE}.n_clicks" in triggered:
        if not selection or selection.get("kind") != "edge":
            raise PreventUpdate
        edge = _element(elements, selection["id"])
        if edge is None:
            return {**blank, **hidden}  # edit_network reports the stale selection
        source, target = edge["data"]["source"], edge["data"]["target"]
        # The selection follows the tie, which keeps its weight (see cyto.reverse_edge).
        return {**blank, **shown, **dict(
            selection={"kind": "edge", "id": f"{target}>{source}"}, node_hidden=True, edge_hidden=False,
            **_edge_fields(elements, target, source, edge["data"].get("weight", 1.0)))}
    if mode != "select" or triggered & CLEARS_SELECTION:
        return {**blank, **hidden}

    if f"{ids.GRAPH}.tapNode" in triggered:
        data = tap_node["data"]
        info = _degree_text(elements, data["id"])
        run = RESULTS.get(result)
        if run and data["id"] in run.node_ids:
            final = run.result.observable[-1, run.node_ids.index(data["id"])]
            info += f" Final {run.result.model.observable_label.lower()}: {final:.3f}."
        return {**blank, **shown, **dict(
            selection={"kind": "node", "id": data["id"]}, node_hidden=False, edge_hidden=True,
            node_title=node_title(data), node_role=data.get("role", REGULAR),
            **_node_self_fields(elements, data["id"], data.get("self_weight", 1.0)),
            node_initial=data.get("initial"), node_info=info,
        )}
    if f"{ids.GRAPH}.tapEdge" in triggered:
        data = tap_edge["data"]
        return {**blank, **shown, **dict(
            selection={"kind": "edge", "id": data["id"]}, node_hidden=True, edge_hidden=False,
            **_edge_fields(elements, data["source"], data["target"], data.get("weight", 1.0)),
        )}
    raise PreventUpdate


def _gradient_legend(kind: str, label: str) -> html.Div:
    stops = ", ".join(f"{color} {position * 100:.0f}%" for position, color in color_scale(kind))
    return html.Div([
        html.Span("0", className="small"),
        html.Span(className="gradient", style={"background": f"linear-gradient(90deg, {stops})"}),
        html.Span("1", className="small"),
        html.Span(label, className="small ms-2"),
    ], className="gradient-legend")


@callback(
    Output(ids.GRAPH, "stylesheet"),
    Output(ids.GRAPH, "elements", allow_duplicate=True),
    Output(ids.LEGEND, "children"),
    Output(ids.TIME_LABEL, "children"),
    Input(ids.FRAME, "value"),
    Input(ids.COLOR_BY, "value"),
    Input(ids.RESULT, "data"),
    Input(ids.VERSION, "data"),
    Input(ids.PENDING, "data"),
    State(ids.GRAPH, "elements"),
    State(ids.MODEL, "value"),
    prevent_initial_call=True,
)
def colour_network(frame, color_by, result, _, pending, elements, model):
    """Colour agents by role, or by their opinion at the selected frame."""
    elements = elements or []
    run = RESULTS.get(result)
    mode = color_by if run else "role"
    style = cyto.stylesheet(mode, len(cyto.nodes(elements)), len(cyto.edges(elements)), pending)
    time_label = None
    if run:
        frame = min(int(frame or 0), len(run.result.times) - 1)
        time_label = f"t = {run.result.times[frame]} / {run.result.times[-1]}"
    if mode == "role":
        roles = [r for r in MODELS.get(model).roles
                 if any(n["data"].get("role") == r for n in cyto.nodes(elements))]
        legend = role_legend(roles)
        if color_by == "opinion":
            note = ("This run is no longer in memory: click Run simulation to colour by opinion."
                    if RESULTS.expired(result) else "Run a simulation to colour by opinion.")
            legend = html.Div([legend, html.Div(note, className="param-help")])
        return style, no_update, legend, time_label
    values = run.result.observable[frame]
    colors = dict(zip(run.node_ids, node_colors(values, run.result.model.observable_kind), strict=True))
    legend = _gradient_legend(run.result.model.observable_kind, run.result.model.observable_label)
    patch = Patch()  # send only node colours, not the whole graph
    for index, element in enumerate(elements):
        if cyto.is_node(element):
            patch[index]["data"]["color"] = colors.get(element["data"]["id"], "#dddddd")
    return style, patch, legend, time_label


@callback(
    Output(ids.FRAME, "max"),
    Output(ids.FRAME, "value", allow_duplicate=True),
    Input(ids.RESULT, "data"),
    prevent_initial_call=True,
)
def reset_playback(result):
    run = RESULTS.get(result)
    if run is None:
        raise PreventUpdate
    last = len(run.result.times) - 1
    return last, last


@callback(
    Output(ids.FRAME, "value", allow_duplicate=True),
    Output(ids.TICK, "disabled"),
    Output(ids.PLAY, "children"),
    Output(ids.COLOR_BY, "value"),
    Input(ids.PLAY, "n_clicks"),
    Input(ids.TICK, "n_intervals"),
    State(ids.FRAME, "value"),
    State(ids.FRAME, "max"),
    State(ids.TICK, "disabled"),
    prevent_initial_call=True,
)
def play(_, __, frame, last, paused):
    """Play/pause button and animation ticks."""
    frame, last = int(frame or 0), int(last or 0)
    if ctx.triggered_id == ids.PLAY:
        if not paused:
            return no_update, True, icon("play-fill"), no_update
        return (0 if frame >= last else frame), False, icon("pause-fill"), "opinion"
    if paused:
        raise PreventUpdate
    step = max(1, math.ceil(last / PLAYBACK_FRAMES))
    if frame + step >= last:
        return last, True, icon("play-fill"), no_update
    return frame + step, no_update, no_update, no_update  # never re-enable: a late tick must not undo Pause
