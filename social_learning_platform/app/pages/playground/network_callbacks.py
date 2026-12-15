"""Network editor: build the canvas network, edit it by hand and keep it in step with the settings."""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from dash import ALL, Input, Output, State, callback, ctx, html, no_update
from dash.exceptions import PreventUpdate

from ....core import PRESETS
from ....core.models import MODELS
from ....core.network import TOPOLOGIES
from ....core.parameters import required_number
from ....core.roles import REGULAR
from ....core.scenario import SCENARIO_PARAMETERS, Scenario, build_population
from ... import cyto
from ...components.common import compact_alert
from . import canvas_sync, ids
from .inspector import (
    INSPECTOR_FIELDS,
    STALE_SELECTION,
    find_element,
    initial_opinion,
    inspector_view,
    model_context,
    non_negative,
    read_local,
)
from .scenario_callbacks import (
    GENERATOR_STATE,
    SETTING_INPUTS,
    generator_scenario,
    network_signature,
    parse_positions,
)
from .texts import MODES

INSPECTOR_COMMANDS = (ids.APPLY, ids.DELETE, ids.REVERSE)
SETTING_IDS = {ids.TOPOLOGY, ids.N_AGENTS, ids.WEIGHTING, ids.SELF_WEIGHT, ids.SEED,
               *ids.SHARE.values(), *ids.PLACE.values()}
STATUS_OUTPUTS = ("network_message", "apply_hidden", "regenerate_hidden")
# Every output unchanged: base for status-only updates and errors.
QUIET = dict.fromkeys(("elements", "layout", "pending", "version", "info", "error", "inspector_message",
                       "source", *INSPECTOR_FIELDS, *STATUS_OUTPUTS), no_update)


@dataclass(frozen=True)
class Request:
    """One editor call: what triggered it and the current state."""

    trigger: Any
    triggered: frozenset[str]
    kw: Mapping[str, Any]
    elements: cyto.Elements
    allowed: tuple[str, ...]  # roles of the model
    traits: tuple[str, ...]
    selection: Mapping[str, Any]
    source: Mapping[str, Any]

    @property
    def groups(self) -> tuple[str, ...]:
        return (*self.allowed, *self.traits)


@dataclass
class Edit:
    """Result of an editor action."""

    elements: cyto.Elements
    pending: str | None
    layout: Any = no_update
    source: Any = no_update
    status: dict[str, Any] = field(default_factory=dict)
    replaced: bool = False  # a new network
    refresh_inspector: bool = False  # show the selection's values in the new network
    hand_edit: bool = True  # a change marks the canvas as edited by hand
    rerun: bool | None = None  # None: re-run if the elements changed
    clear_error: bool = False
    clear_inspector_message: bool = False


NEW_NETWORK = dict(replaced=True, refresh_inspector=True, hand_edit=False, clear_inspector_message=True)


def _elements_for(scenario: Scenario, layout: str, positions: dict | None = None) -> cyto.Elements:
    spec = MODELS.get(scenario.model)
    population = build_population(scenario, spec.roles, spec.traits())
    saved = parse_positions(positions, population.n_agents)
    if saved:
        coordinates = {int(k): (x, y) for k, (x, y) in saved.items()}
    else:
        coordinates = cyto.compute_positions(population.network, layout)
    return cyto.to_elements(population.network, list(population.roles), coordinates,
                            population.initial_opinions, population.agent_params, population.tie_params,
                            population.traits)


def _fit_layout() -> dict:
    return {"name": "preset", "fit": True, "padding": 20, "nonce": uuid.uuid4().hex}


def network_info(elements: cyto.Elements, model: str | None = None) -> str:
    """Agents and ties; per channel, the ties it uses when stubborn agents ignore some."""
    total = len(cyto.edges(elements))
    text = f"{len(cyto.nodes(elements))} agents · {total} directed ties"
    channels = MODELS.get(model).channels if model else ()
    used = [(c.label.lower(), total - len(cyto.ignored_edges(elements, c.stubborn))) for c in channels]
    if any(count < total for _, count in used):
        text += " (used: " + ", ".join(f"{count} in {label}" for label, count in used) + ")"
    held = cyto.held_roles(elements)
    if held:
        text += (f" · {held} agent{'s' if held > 1 else ''} shown as regular: this model lacks "
                 "their role, which comes back if you switch to a model that has it")
    return text


def network_status(edited: bool, applicable: Sequence[canvas_sync.Change] = (),
                   structural: Sequence[str] = (), drawn: bool = False) -> dict[str, Any]:
    """Status bar outputs: message and button visibility."""
    state, text = canvas_sync.status(edited, applicable, structural, drawn)
    color = canvas_sync.STATUS_COLORS[state]
    message = html.Div(text, className="param-help") if color is None else compact_alert(text, color)
    # On an example's own network Regenerate only matters once its ties no longer fit the settings.
    regenerate = edited and not (drawn and not structural)
    return dict(network_message=message, apply_hidden=not applicable, regenerate_hidden=not regenerate)


# --- Settings changes ------------------------------------------------------------------------

def _is_settings_change(req: Request) -> bool:
    if isinstance(req.trigger, Mapping):
        return req.trigger.get("type") == ids.TOPOLOGY_PARAM
    # No trigger on a non-empty canvas: Dash removed the topology parameter controls.
    return req.trigger in SETTING_IDS or (req.trigger is None and bool(req.elements))


def _behind_load(req: Request) -> bool:
    """Whether the canvas still belongs to an earlier load than the latest one."""
    nonce = (req.kw.get("loaded") or {}).get("nonce")
    return nonce is not None and req.source.get("loaded") != nonce


def _settings_status(req: Request) -> dict[str, Any] | None:
    """Status outputs if the canvas is kept, ``None`` if it must be rebuilt."""
    current = network_signature(generator_scenario(req.kw))
    if req.source.get("edited"):
        applicable, structural = canvas_sync.pending_changes(current, req.source.get("signature"),
                                                             req.groups)
        return network_status(True, applicable, structural, bool(req.source.get("drawn")))
    if current == req.source.get("signature"):
        return network_status(False)
    return None


# --- Actions ---------------------------------------------------------------------------------

def _source(req: Request, signature: dict[str, Any], edited: bool, drawn: bool = False) -> dict[str, Any]:
    """Network source record; ``loaded`` names the load it belongs to (see ``mark_custom``).

    ``drawn``: the canvas is the network drawn for a guided example, not edited since.
    """
    return {"signature": signature, "edited": edited, "drawn": drawn,
            "loaded": (req.kw.get("loaded") or {}).get("nonce")}


def _drawn(loaded: Mapping[str, Any], scenario: Scenario, edited: bool) -> bool:
    """Whether a loaded canvas is the explicit network of a guided example."""
    return edited and scenario.is_explicit and loaded.get("preset") in PRESETS


def _loaded_network(req: Request, current: dict[str, Any]) -> tuple[Scenario, bool] | None:
    """The loaded scenario and its edited flag, if it holds a network the settings cannot rebuild.

    That is a hand-edited explicit network (an example or a file) whose ties are still described
    by the current structural settings (topology, its parameters, number of agents).
    """
    loaded = req.kw.get("loaded") or {}
    if not loaded.get("scenario"):
        return None
    scenario = Scenario.from_dict(loaded["scenario"])
    edited = scenario.is_explicit if loaded.get("edited") is None else bool(loaded["edited"])
    if not (scenario.is_explicit and edited):
        return None
    original = network_signature(scenario)
    if any(current[key] != original[key] for key in canvas_sync.STRUCTURAL):
        return None
    return scenario, edited


def _generate(req: Request) -> Edit:
    scenario = generator_scenario(req.kw)
    if req.trigger == ids.GENERATE:
        restored = _loaded_network(req, network_signature(scenario))
        if restored is not None:
            return _restore(req, *restored)
    return Edit(_elements_for(scenario, req.kw["layout_name"]), None, layout=_fit_layout(),
                source=_source(req, network_signature(scenario), False),
                status=network_status(False), **NEW_NETWORK)


def _load(req: Request) -> Edit:
    loaded = req.kw["loaded"]
    if req.trigger == ids.LOADED and not _behind_load(req):
        raise PreventUpdate  # a settings event of this load already put its network on the canvas
    scenario = Scenario.from_dict(loaded["scenario"])
    elements = _elements_for(scenario, TOPOLOGIES.get(scenario.topology).layout, loaded.get("positions"))
    # An explicit network counts as hand-edited unless the file says otherwise.
    edited = scenario.is_explicit if loaded.get("edited") is None else bool(loaded["edited"])
    drawn = _drawn(loaded, scenario, edited)
    return Edit(elements, None, layout=_fit_layout(),
                source=_source(req, network_signature(scenario), edited, drawn),
                status=network_status(edited, drawn=drawn), **NEW_NETWORK)


def _restore(req: Request, scenario: Scenario, edited: bool) -> Edit:
    """The loaded explicit network again, discarding later edits; changed settings stay pending."""
    loaded = req.kw["loaded"]
    elements = cyto.restrict_roles(
        _elements_for(scenario, TOPOLOGIES.get(scenario.topology).layout, loaded.get("positions")),
        req.allowed)
    signature = network_signature(scenario)
    applicable, _ = canvas_sync.pending_changes(network_signature(generator_scenario(req.kw)), signature,
                                                req.groups)
    drawn = _drawn(loaded, scenario, edited)
    return Edit(elements, None, layout=_fit_layout(), source=_source(req, signature, edited, drawn),
                status=network_status(edited, applicable, drawn=drawn), **NEW_NETWORK)


def _apply_settings(req: Request) -> Edit:
    scenario = generator_scenario(req.kw)
    current, canvas = network_signature(scenario), req.source.get("signature")
    applicable, structural = canvas_sync.pending_changes(current, canvas, req.groups)
    if not applicable:
        raise PreventUpdate
    return Edit(canvas_sync.apply_changes(req.elements, scenario, applicable), None,
                source=_source(req, canvas_sync.applied_signature(canvas, current, applicable), True),
                status=network_status(True, [], structural), refresh_inspector=True, hand_edit=False)


def _relayout(req: Request) -> Edit:
    network = cyto.from_elements(req.elements)[0]
    elements = cyto.with_positions(req.elements, cyto.compute_positions(network, req.kw["layout_name"]))
    return Edit(elements, req.kw["pending"], layout=_fit_layout(), hand_edit=False, rerun=False,
                clear_error=True)


def _change_mode(req: Request) -> Edit:
    return Edit(req.elements, None, clear_inspector_message=True)


def _change_model(req: Request) -> Edit:
    return Edit(cyto.restrict_roles(req.elements, req.allowed), None, refresh_inspector=True,
                hand_edit=False, rerun=True, clear_inspector_message=True)


def _add_node(req: Request) -> Edit:
    kw = req.kw
    role = kw["paint_role"] if kw["mode"] == "paint" and kw["paint_role"] in req.allowed else REGULAR
    self_weight = required_number(kw["self_weight"], SCENARIO_PARAMETERS["self_weight"])
    return Edit(cyto.add_node(req.elements, role, self_weight), kw["pending"])


def _tap(req: Request) -> Edit:
    """Click on the canvas in connect, paint or delete mode."""
    kw, elements, pending = req.kw, req.elements, req.kw["pending"]
    if f"{ids.GRAPH}.tapNode" not in req.triggered:
        if kw["mode"] != "delete":
            raise PreventUpdate
        return Edit(cyto.remove(elements, kw["tap_edge"]["data"]["id"]), pending)
    node_id = kw["tap_node"]["data"]["id"]
    if kw["mode"] == "connect":
        if pending == node_id:
            return Edit(elements, None)  # clicking the first agent again cancels the tie
        if cyto.has_element(elements, pending):
            return Edit(cyto.add_edge(elements, pending, node_id, mutual=kw["two_way"]), None)
        return Edit(elements, node_id)
    if kw["mode"] == "paint" and kw["paint_role"] in req.allowed:
        return Edit(cyto.update_data(elements, node_id, role=kw["paint_role"], **{cyto.HELD_ROLE: None}),
                    pending)
    if kw["mode"] == "delete":
        return Edit(cyto.remove(elements, node_id), pending)
    raise PreventUpdate


def _local_values(req: Request, element_id: str, role: str | None) -> dict[str, Any]:
    """Own values of the agent (of ``role``) or tie (``role`` None) after Apply."""
    kw, prefix = req.kw, "edge" if role is None else "node"
    context = model_context(kw["model"], kw.get("model_ids"), kw.get("model_values"))
    current = find_element(req.elements, element_id)["data"].get(cyto.LOCAL) or {}
    return read_local(MODELS.get(kw["model"]).local_parameters_for(role), kw.get(f"{prefix}_local_ids"),
                      kw.get(f"{prefix}_local_values"), context, current)


def _inspector_command(req: Request) -> Edit:
    """Apply, Delete or Reverse on the inspected agent or tie."""
    kw, selection, elements = req.kw, req.selection, req.elements
    if not selection:
        raise PreventUpdate
    if not cyto.has_element(elements, selection.get("id")):
        raise ValueError(STALE_SELECTION)
    kind, element_id = selection.get("kind"), selection["id"]
    edit = dict(pending=kw["pending"], clear_inspector_message=True)
    if req.trigger == ids.APPLY and kind == "node":
        role = kw["node_role"] if kw["node_role"] in req.allowed else REGULAR
        stubborn = kw.get("node_stubborn") or []
        elements = cyto.update_data(
            elements, element_id,
            role=role,
            self_weight=non_negative(kw["node_self"], "Self-confidence s"),
            initial=initial_opinion(kw["node_initial"]),
            **{cyto.HELD_ROLE: None, cyto.LOCAL: _local_values(req, element_id, role)},
            **{trait: trait in stubborn for trait in req.traits},
        )
        # refreshed: the normalised weights depend on the role and traits just applied
        return Edit(elements, refresh_inspector=True, **edit)
    if req.trigger == ids.APPLY and kind == "edge":
        weight = non_negative(kw["edge_weight"], "Trust weight")
        return Edit(cyto.update_data(elements, element_id, weight=weight,
                                     **{cyto.LOCAL: _local_values(req, element_id, None)}),
                    refresh_inspector=True, **edit)
    if req.trigger == ids.DELETE:
        return Edit(cyto.remove(elements, element_id), **edit)
    if req.trigger == ids.REVERSE and kind == "edge":
        return Edit(cyto.reverse_edge(elements, element_id), **edit)
    raise PreventUpdate


ACTIONS: dict[Any, Callable[[Request], Edit]] = {
    None: _generate,
    ids.GENERATE: _generate,
    ids.APPLY_SETTINGS: _apply_settings,
    ids.LOADED: _load,
    ids.RELAYOUT: _relayout,
    ids.MODE: _change_mode,
    ids.MODEL: _change_model,
    ids.ADD_NODE: _add_node,
    ids.GRAPH: _tap,
    **dict.fromkeys(INSPECTOR_COMMANDS, _inspector_command),
}


# --- Callback --------------------------------------------------------------------------------

def _request(kw: Mapping[str, Any]) -> Request:
    triggered = frozenset(t["prop_id"] for t in ctx.triggered)
    # Loading also changes the model in the same cycle: loading wins.
    trigger = ids.LOADED if f"{ids.LOADED}.data" in triggered else ctx.triggered_id
    spec = MODELS.get(kw["model"])
    return Request(trigger, triggered, kw, kw["elements"] or [], spec.roles, spec.traits(),
                   kw["selection"] or {}, kw["source"] or {})


def _first_edit_status(req: Request) -> dict[str, Any]:
    """Status after the first hand edit of an example's network: settings may already be pending."""
    try:
        current = network_signature(generator_scenario(req.kw))
    except (ValueError, TypeError):
        return network_status(True)
    return network_status(True, *canvas_sync.pending_changes(current, req.source.get("signature"),
                                                             req.groups))


def _error_output(req: Request, settings_change: bool) -> str:
    if settings_change or req.trigger in (None, ids.GENERATE, ids.APPLY_SETTINGS):
        return "network_message"
    return "inspector_message" if req.trigger in INSPECTOR_COMMANDS else "error"


def _outputs(edit: Edit, req: Request) -> dict[str, Any]:
    changed = edit.replaced or edit.elements != req.elements
    rerun = changed if edit.rerun is None else edit.rerun
    source, status = edit.source, {**dict.fromkeys(STATUS_OUTPUTS, no_update), **edit.status}
    if edit.hand_edit and changed and not edit.replaced and req.source:
        source = {**req.source, "edited": True, "drawn": False}
        if not req.source.get("edited"):
            status = network_status(True)  # nothing is pending before the first edit
        elif req.source.get("drawn"):
            status = _first_edit_status(req)
    inspector = (inspector_view(edit.elements, req.selection, req.kw.get("result"), req.kw["model"])
                 if edit.refresh_inspector
                 else dict.fromkeys(INSPECTOR_FIELDS, no_update))
    return dict(
        elements=edit.elements if changed else no_update,
        layout=edit.layout,
        pending=edit.pending,
        version=(req.kw["version"] or 0) + 1 if rerun else no_update,
        info=network_info(edit.elements, req.kw["model"]),
        error=None if rerun or edit.clear_error else no_update,
        inspector_message=None if edit.clear_inspector_message else no_update,
        source=source,
        **inspector,
        **status,
    )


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
        **{key: Output(component, prop, allow_duplicate=True)
           for key, (component, prop) in INSPECTOR_FIELDS.items()},
        source=Output(ids.NETWORK_SOURCE, "data"),
        apply_hidden=Output(ids.APPLY_WRAP, "hidden"),
        regenerate_hidden=Output(ids.GENERATE_WRAP, "hidden"),
    ),
    inputs=dict(
        generate=Input(ids.GENERATE, "n_clicks"),
        apply_settings=Input(ids.APPLY_SETTINGS, "n_clicks"),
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
        node_stubborn=State(ids.NODE_STUBBORN, "value"),
        result=State(ids.RESULT, "data"),
        node_self=State(ids.NODE_SELF, "value"),
        node_initial=State(ids.NODE_INITIAL, "value"),
        node_local_ids=State({"type": ids.NODE_LOCAL_PARAM, "key": ALL}, "id"),
        node_local_values=State({"type": ids.NODE_LOCAL_PARAM, "key": ALL}, "value"),
        edge_weight=State(ids.EDGE_WEIGHT, "value"),
        edge_local_ids=State({"type": ids.EDGE_LOCAL_PARAM, "key": ALL}, "id"),
        edge_local_values=State({"type": ids.EDGE_LOCAL_PARAM, "key": ALL}, "value"),
        model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
        model_values=State({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
        topology_ids=GENERATOR_STATE["topology_ids"],
        source=State(ids.NETWORK_SOURCE, "data"),
    ),
    prevent_initial_call="initial_duplicate",
)
def edit_network(**kw):
    """Apply one editor action to the canvas network."""
    req = _request(kw)
    settings_change = _is_settings_change(req)
    try:
        if settings_change and _behind_load(req):
            # Loading changes the settings too, and their event can arrive first: comparing them
            # with the previous canvas would rebuild or keep the wrong network.
            edit = _load(req)
        elif settings_change:
            status = _settings_status(req)
            if status is not None:
                return {**QUIET, **status}
            edit = _generate(req)
        else:
            action = None if isinstance(req.trigger, Mapping) else ACTIONS.get(req.trigger)
            if action is None:
                raise PreventUpdate
            edit = action(req)
    except ValueError as error:
        return {**QUIET, _error_output(req, settings_change): compact_alert(str(error))}
    return _outputs(edit, req)


@callback(
    Output(ids.MODE_HINT, "children"),
    Output(ids.PAINT_WRAP, "hidden"),
    Input(ids.MODE, "value"),
)
def describe_mode(mode):
    return MODES[mode][2], mode != "paint"
