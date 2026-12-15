"""Scenario panel: loading presets/files and rendering model and topology controls."""

from __future__ import annotations

import base64
import binascii
import json
import math
import uuid
from collections.abc import Callable, Mapping
from typing import Any

from dash import (
    ALL,
    Input,
    Output,
    State,
    callback,
    clientside_callback,
    ctx,
    html,
    no_update,
)
from dash.exceptions import PreventUpdate

from ....core.distributions import DistributionPlan
from ....core.models import MODELS, OpinionModel
from ....core.network import TOPOLOGIES
from ....core.parameters import CUSTOM, required_number, resolve
from ....core.population import role_counts, share_to_count
from ....core.presets import PRESETS
from ....core.roles import ASSIGNMENT_ORDER, GROUP_ORDER, REGULAR, ROLES
from ....core.scenario import SCENARIO_PARAMETERS, Scenario
from ....core.validation import validate_scenario
from ... import cyto
from ...components import distribution_editor as editor
from ...components.common import (
    information_badge,
    reference_markdown,
    role_options,
    role_swatch,
)
from ...components.controls import (
    collect,
    help_line,
    info_button,
    info_id,
    parameter_controls,
    parameter_panel,
    wrap_type,
)
from . import ids
from .texts import INITIAL_LABELS

DEFAULT_PRESET = "consensus"
# Anything a malformed file can make the decoder raise; turned into a message, never a 500.
UPLOAD_ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError)


# Accepted agent groups of the model's "distribution" parameters (one editor each).
MODEL_PLANS = editor.part_id(editor.PLAN, ids.MODEL_PARAM, ALL)
PLAN_STATE = dict(model_plan_ids=State(MODEL_PLANS, "id"), model_plans=State(MODEL_PLANS, "data"))


def generator_scenario(controls: dict[str, Any]) -> Scenario:
    """Scenario that generates its network from the current panel settings.

    Raises ``ValueError`` (with the control's name and range) when a numeric
    control is empty or invalid. ``steps`` is read only if ``controls`` has it.
    """
    steps = SCENARIO_PARAMETERS["steps"]
    model_params = {
        **collect(controls.get("model_ids", []), controls.get("model_values", [])),
        **collect(controls.get("model_plan_ids", []), controls.get("model_plans", [])),
    }
    return Scenario(
        model=controls["model"],
        model_params=model_params,
        topology=controls["topology"],
        topology_params=collect(controls["topology_ids"], controls["topology_values"]),
        n_agents=required_number(controls["n_agents"], SCENARIO_PARAMETERS["n_agents"]),
        weighting=controls["weighting"],
        self_weight=required_number(controls["self_weight"], SCENARIO_PARAMETERS["self_weight"]),
        composition=dict(zip(GROUP_ORDER, (float(v or 0) for v in controls["shares"]), strict=True)),
        placement=dict(zip(GROUP_ORDER, controls["places"], strict=True)),
        steps=required_number(controls["steps"], steps) if "steps" in controls else steps.default,
        seed=required_number(controls["seed"], SCENARIO_PARAMETERS["seed"]),
    )


def network_signature(scenario: Scenario) -> dict[str, Any]:
    """The settings that determine a generated network (and its roles), in canonical form.

    Two scenarios with equal signatures generate the same network, so the editor can tell
    whether the network on the canvas still matches the panel settings.
    """
    topology = TOPOLOGIES.get(scenario.topology)
    return {
        "topology": scenario.topology,
        "topology_params": resolve(topology.parameters, scenario.topology_params),
        "n_agents": int(scenario.network.n_agents if scenario.network else scenario.n_agents),
        "weighting": scenario.weighting,
        "self_weight": float(scenario.self_weight),
        "seed": int(scenario.seed),
        "composition": {r: float(scenario.composition.get(r) or 0.0) for r in GROUP_ORDER},
        "placement": {r: scenario.placement.get(r) or "random" for r in GROUP_ORDER},
    }


def explicit_scenario(controls: dict[str, Any], elements: cyto.Elements) -> tuple[Scenario, list[str]]:
    """Scenario that simulates exactly the network drawn in the editor, plus its node ids.

    ``n_agents`` is taken from the drawn network (the "Number of agents" control
    only matters for Generate), roles the model does not support become regular and
    traits it lacks are dropped. Only the local values the model uses for each agent's
    role are kept.
    """
    network, roles, initial, node_ids = cyto.from_elements(elements)
    spec = MODELS.get(controls["model"])
    roles = [r if r in spec.roles else REGULAR for r in roles]
    traits = cyto.trait_agents(elements, spec.traits())
    agent_local, tie_local = cyto.local_values(elements)
    placeholder = {**controls, "n_agents": SCENARIO_PARAMETERS["n_agents"].default}
    scenario = generator_scenario(placeholder)
    scenario = scenario.replace(
        n_agents=network.n_agents, network=network, roles=roles, traits=traits, initial_opinions=initial,
        model_params=plans_by_index(scenario.model, scenario.model_params, node_ids),
        agent_params=_used(agent_local, lambda i: roles[i], spec),
        tie_params=_used(tie_local, lambda _: None, spec),
    )
    return scenario, node_ids


def _used(values: dict, role_of: Callable[[Any], str | None], spec: type[OpinionModel]) -> dict:
    """Local values per agent or tie, reduced to those ``spec`` uses; empty entries dropped."""
    used = {key: spec.used_values(local, role_of(key)) for key, local in values.items()}
    return {key: local for key, local in used.items() if local}


def plans_by_index(model: str, params: dict[str, Any], node_ids: list[str]) -> dict[str, Any]:
    """Model parameters with the agent groups in use rewritten from node ids to agent indices.

    The editor lists agents by their id on the canvas, which skips the ids of deleted
    agents; the simulation numbers agents ``0..n-1`` in canvas order. Deleted agents are
    dropped from their group. Raises ``ValueError`` if a group in use is invalid.
    """
    index = {int(node): i for i, node in enumerate(node_ids) if str(node).isdigit()}
    params = dict(params)
    spec = MODELS.get(model).parameters
    for param in spec:
        if param.kind != "distribution" or params.get(param.owner) != CUSTOM or not params.get(param.key):
            continue
        try:
            plan = DistributionPlan.from_value(params[param.key], param, resolve(spec, params))
        except ValueError as error:
            raise ValueError(f"{param.label}: {error}") from None
        params[param.key] = plan.relabel(index).to_value()
    return params


GENERATOR_STATE = dict(
    topology=State(ids.TOPOLOGY, "value"),
    topology_ids=State({"type": ids.TOPOLOGY_PARAM, "key": ALL}, "id"),
    topology_values=State({"type": ids.TOPOLOGY_PARAM, "key": ALL}, "value"),
    n_agents=State(ids.N_AGENTS, "value"),
    weighting=State(ids.WEIGHTING, "value"),
    self_weight=State(ids.SELF_WEIGHT, "value"),
    seed=State(ids.SEED, "value"),
    shares=[State(ids.SHARE[r], "value") for r in GROUP_ORDER],
    places=[State(ids.PLACE[r], "value") for r in GROUP_ORDER],
)
# The same settings as inputs (the parameter ids are not values the user changes).
SETTING_INPUTS = {
    key: ([Input(s.component_id, s.component_property) for s in state] if isinstance(state, list)
          else Input(state.component_id, state.component_property))
    for key, state in GENERATOR_STATE.items() if key != "topology_ids"
}


def _payload(scenario: dict, positions: dict | None = None, lesson: tuple[str, str] | None = None,
             edited: bool | None = None, preset: str | None = ids.CUSTOM) -> dict:
    """What the editor loads.

    ``edited``: whether the network was edited by hand (None: unknown). ``preset``: value of
    the guided-example select, a preset key (the scenario is that example), ``None`` (the
    default scenario, no example chosen) or ``ids.CUSTOM``.
    """
    return {"scenario": scenario, "positions": positions, "lesson": lesson, "edited": edited,
            "preset": preset, "nonce": uuid.uuid4().hex}


def scenario_key(scenario: Scenario, edited: bool | None) -> dict[str, Any]:
    """Everything the user can change about a scenario, in canonical form.

    Two scenarios with equal keys look the same in the editor (node positions aside).
    Raises ``ValueError`` or ``TypeError`` if a parameter value is invalid.
    """
    return {
        "model": scenario.model,
        "model_params": resolve(MODELS.get(scenario.model).parameters, scenario.model_params),
        "network": network_signature(scenario),
        "steps": int(scenario.steps),
        "edited": edited is not False,  # unknown counts as edited
    }


def matches(scenario: Scenario, edited: bool | None, example: Scenario) -> bool:
    """Whether ``scenario`` (network ``edited`` by hand or not) is still ``example``.

    An example with an explicit network loads as hand-edited, like a scenario file.
    """
    try:
        return scenario_key(scenario, edited) == scenario_key(example, example.is_explicit)
    except (ValueError, TypeError):
        return False  # an invalid value is a change too


def _example(key: str | None) -> Scenario:
    """Scenario of the guided example ``key``; the default scenario when ``key`` is None."""
    return PRESETS.get(key or DEFAULT_PRESET).scenario


def _lesson(key: str | None) -> tuple[str, str] | None:
    """Title and text shown for the select value ``key`` (none without an example)."""
    if key in (None, ids.CUSTOM):
        return None
    chosen = PRESETS.get(key)
    return chosen.title, chosen.lesson


def _preset_payload(key: str | None) -> dict:
    return _payload(_example(key).to_dict(), lesson=_lesson(key), preset=key)


def _session_payload(session: dict) -> dict:
    """The last scenario of this session, labelled with its example only if it still matches it."""
    edited, key = session.get("network_edited"), session.get("preset")
    if (key is not None and key not in PRESETS) or not matches(
            Scenario.from_dict(session["scenario"]), edited, _example(key)):
        key = ids.CUSTOM
    return _payload(session["scenario"], session.get("positions"), lesson=_lesson(key),
                    edited=edited, preset=key)


def parse_positions(positions: Any, n_agents: int) -> dict[str, list[float]] | None:
    """Saved agent positions ``{"0": [x, y], ...}`` for every agent, or None if unusable."""
    if not isinstance(positions, Mapping) or len(positions) != n_agents:
        return None
    parsed = {}
    for key, value in positions.items():
        if (not str(key).isdigit() or int(key) >= n_agents or not isinstance(value, (list, tuple))
                or len(value) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                              and math.isfinite(v) for v in value)):
            return None
        parsed[str(int(key))] = [float(value[0]), float(value[1])]
    return parsed if len(parsed) == n_agents else None


def decode_upload(contents: str, filename: str | None = None) -> dict:
    """Payload for the editor from an uploaded scenario file; ``ValueError`` if it is not usable."""
    try:
        data = json.loads(base64.b64decode(contents.split(",", 1)[1]))
    except (IndexError, ValueError, binascii.Error):
        raise ValueError("The file is not valid JSON.") from None
    body = data.get("scenario", data) if isinstance(data, dict) else None
    if not isinstance(body, dict):
        raise ValueError("The file does not contain a scenario (a JSON object with at least a \"model\").")
    if "model" not in body:
        raise ValueError("The scenario has no \"model\" field.")
    try:
        scenario = validate_scenario(Scenario.from_dict(body))
    except UPLOAD_ERRORS as error:
        reason = error.args[0] if isinstance(error, KeyError) and error.args else error
        raise ValueError(str(reason)) from None
    saved = data.get("positions")
    positions = parse_positions(saved, scenario.n_agents) if scenario.is_explicit else None
    note = ("The saved agent positions could not be used and were recomputed."
            if scenario.is_explicit and saved is not None and positions is None else "")
    title = f"Loaded {filename}" if filename else "Loaded scenario file"
    edited = data.get("network_edited")
    return _payload(scenario.to_dict(), positions, lesson=(title, note),
                    edited=edited if isinstance(edited, bool) else None)


SCENARIO_OUTPUTS = ("loaded", "model", "topology", "n_agents", "weighting", "self_weight", "seed", "steps")


@callback(
    output=dict(
        loaded=Output(ids.LOADED, "data"),
        model=Output(ids.MODEL, "value"),
        topology=Output(ids.TOPOLOGY, "value"),
        n_agents=Output(ids.N_AGENTS, "value"),
        weighting=Output(ids.WEIGHTING, "value"),
        self_weight=Output(ids.SELF_WEIGHT, "value"),
        seed=Output(ids.SEED, "value"),
        steps=Output(ids.STEPS, "value"),
        shares=[Output(ids.SHARE[r], "value") for r in GROUP_ORDER],
        places=[Output(ids.PLACE[r], "value") for r in GROUP_ORDER],
        lesson=Output(ids.LESSON, "children"),
        lesson_open=Output(ids.LESSON, "is_open"),
        lesson_color=Output(ids.LESSON, "color"),
        preset_value=Output(ids.PRESET, "value"),
        upload_contents=Output(ids.UPLOAD, "contents"),
    ),
    inputs=dict(
        preset=Input(ids.PRESET, "value"),
        upload=Input(ids.UPLOAD, "contents"),
        query=Input(ids.QUERY, "data"),
    ),
    state=dict(session=State(ids.SESSION, "data"), filename=State(ids.UPLOAD, "filename")),
)
def load_scenario(preset, upload, query, session, filename):
    """Fill every scenario control from a preset, an uploaded file or the last session.

    The select keeps showing the loaded example until ``mark_custom`` switches it to
    Custom; picking the example again from there starts over. Without an example (the
    default scenario on a first visit) no lesson is shown. The upload box is reset after
    each load so the same file can be dropped again.
    """
    trigger = ctx.triggered_id
    if (trigger == ids.UPLOAD and not upload) or (trigger == ids.PRESET and preset in (None, ids.CUSTOM)):
        raise PreventUpdate  # our own reset of the upload box, or the switch to Custom
    try:
        if trigger == ids.UPLOAD:
            payload = decode_upload(upload, filename)
        else:
            key = preset if trigger == ids.PRESET else (query or {}).get("preset")
            if key is None and (query or {}).get("model"):
                raise PreventUpdate
            if key is None and session and trigger is None:
                payload = _session_payload(session)
            else:
                payload = _preset_payload(key)
        scenario = Scenario.from_dict(payload["scenario"])
    except UPLOAD_ERRORS as error:
        return {**{k: no_update for k in SCENARIO_OUTPUTS},
                "shares": [no_update] * len(GROUP_ORDER), "places": [no_update] * len(GROUP_ORDER),
                "lesson": [html.Strong("Could not load this file. "), str(error)],
                "lesson_open": True, "lesson_color": "danger", "preset_value": no_update,
                "upload_contents": None}

    lesson = payload["lesson"]
    return dict(
        loaded=payload,
        model=scenario.model,
        topology=scenario.topology,
        n_agents=scenario.network.n_agents if scenario.network else scenario.n_agents,
        weighting=scenario.weighting,
        self_weight=scenario.self_weight,
        seed=scenario.seed,
        steps=scenario.steps,
        shares=[scenario.composition.get(r, 0.0) for r in GROUP_ORDER],
        places=[scenario.placement.get(r, "random") for r in GROUP_ORDER],
        lesson=[html.Strong(lesson[0]), html.Div(lesson[1]) if lesson[1] else None] if lesson else None,
        lesson_open=bool(lesson),
        lesson_color="info",
        preset_value=payload["preset"],
        upload_contents=None,
    )


@callback(
    output=dict(preset=Output(ids.PRESET, "value", allow_duplicate=True),
                lesson_open=Output(ids.LESSON, "is_open", allow_duplicate=True)),
    inputs=dict(
        model_panel=Input(ids.MODEL_PANEL_FOR, "data"),
        topology_panel=Input(ids.TOPOLOGY_PANEL_FOR, "data"),
        source=Input(ids.NETWORK_SOURCE, "data"),
        model=Input(ids.MODEL, "value"),
        model_values=Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
        model_plans=Input(MODEL_PLANS, "data"),
        steps=Input(ids.STEPS, "value"),
        **SETTING_INPUTS,
    ),
    state=dict(
        model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
        model_plan_ids=PLAN_STATE["model_plan_ids"],
        topology_ids=GENERATOR_STATE["topology_ids"],
        loaded=State(ids.LOADED, "data"),
        shown=State(ids.PRESET, "value"),
    ),
    prevent_initial_call=True,
)
def mark_custom(model_panel, topology_panel, source, loaded, shown, **controls):
    """Switch the guided-example select to Custom (and hide the lesson) once the user changes
    any setting or edits the network. It stays Custom until an example is picked again."""
    loaded, source = loaded or {}, source or {}
    nonce = loaded.get("nonce")
    if nonce is None or shown == ids.CUSTOM or loaded.get("preset") == ids.CUSTOM:
        raise PreventUpdate
    # Right after a load, controls change before the parameter panels and the canvas follow;
    # wait until all of them belong to this load, or the transition would count as a change.
    if not model_panel == topology_panel == source.get("loaded") == nonce:
        raise PreventUpdate
    try:
        current = generator_scenario(controls)
    except (ValueError, TypeError):
        current = None  # an invalid value is a change too
    if current is not None and matches(current, source.get("edited"),
                                       Scenario.from_dict(loaded["scenario"])):
        raise PreventUpdate
    return dict(preset=ids.CUSTOM, lesson_open=False)


def _loaded_values(loaded: dict | None, field: str, match_field: str, match_value: str) -> dict:
    """Values stored in the loaded scenario, if it targets the selected model/topology."""
    scenario = (loaded or {}).get("scenario") or {}
    return scenario.get(field, {}) if scenario.get(match_field) == match_value else {}


@callback(
    output=dict(
        params=Output(ids.MODEL_PARAMS, "children"),
        summary=Output(ids.MODEL_SUMMARY, "children"),
        hidden=[Output(ids.ROLE_ROW[r], "hidden") for r in GROUP_ORDER],
        role_labels=[Output(ids.ROLE_LABEL[r], "children") for r in GROUP_ORDER],
        network_params=Output(ids.NETWORK_MODEL_PARAMS, "children"),
        agent_params=Output(ids.AGENT_MODEL_PARAMS, "children"),
        role_params=[Output(ids.ROLE_PARAMS[r], "children") for r in GROUP_ORDER],
        stubborn_options=Output(ids.NODE_STUBBORN, "options"),
        stubborn_hidden=Output(ids.NODE_STUBBORN_WRAP, "hidden"),
        channel_options=Output(ids.CHANNEL, "options"),
        channel_value=Output(ids.CHANNEL, "value"),
        channel_hidden=Output(ids.CHANNEL_WRAP, "hidden"),
        paint_options=Output(ids.PAINT_ROLE, "options"),
        paint_value=Output(ids.PAINT_ROLE, "value"),
        node_roles=Output(ids.NODE_ROLE, "options"),
        initial_label=Output(ids.NODE_INITIAL_LABEL, "children"),
        panel_for=Output(ids.MODEL_PANEL_FOR, "data"),
    ),
    inputs=dict(model=Input(ids.MODEL, "value"), loaded=Input(ids.LOADED, "data")),
    state=dict(paint_role=State(ids.PAINT_ROLE, "value"), channel=State(ids.CHANNEL, "value")),
)
def render_model_panel(model, loaded, paint_role, channel=None):
    spec = MODELS.get(model)
    values = _loaded_values(loaded, "model_params", "model", model)
    options = role_options(spec.roles, spec.group_label)
    groups = (*spec.roles, *spec.traits())
    channels = [{"label": c.network, "value": c.key} for c in spec.channels]
    single = len(spec.channels) < 2

    def controls(section, role=None):
        chosen = [p for p in spec.parameters if p.section == section and p.role == role]
        return parameter_controls(chosen, values, ids.MODEL_PARAM)

    return dict(
        params=parameter_panel([p for p in spec.parameters if p.section == "model"], values,
                               ids.MODEL_PARAM),
        network_params=controls("network"),
        agent_params=controls("agents"),
        summary=[html.Div(information_badge(spec.family), className="mb-1"),
                 spec.summary, " ", html.A("How does it work?", href=f"/learn/{model}")],
        hidden=[r not in groups for r in GROUP_ORDER],
        role_labels=[role_swatch(r, spec.group_label(r)) if r in groups else no_update for r in GROUP_ORDER],
        role_params=[controls("agents", r) for r in GROUP_ORDER],
        # values: the stubborn role or trait of each channel, as the inspector reads them
        stubborn_options=[{"label": c.label.lower(), "value": c.stubborn} for c in spec.channels],
        stubborn_hidden=single,
        channel_options=channels,
        channel_value=channel if channel in {c.key for c in spec.channels} else spec.channels[0].key,
        channel_hidden=single,
        paint_options=options,
        # keep the select's value among its options, or Paint would silently ignore every click
        paint_value=paint_role if paint_role in spec.roles else REGULAR,
        node_roles=options,
        initial_label=INITIAL_LABELS[spec.observable_kind],
        panel_for=(loaded or {}).get("nonce"),
    )


@callback(
    Output(editor.part_id(editor.CONTEXT, ids.MODEL_PARAM, ALL), "data"),
    Input(ids.GRAPH, "elements"),
    Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    State(editor.part_id(editor.CONTEXT, ids.MODEL_PARAM, ALL), "id"),
)
def share_context(elements, model_values, model_ids, editors):
    """Tell every distribution editor of the model panel which agents the network has and the
    other model parameters (what a row defines may depend on them, e.g. the number of states).

    Also runs when an editor appears (its store is an output), so it never starts empty.
    """
    agents = [int(n["data"]["id"]) for n in cyto.nodes(elements or []) if str(n["data"]["id"]).isdigit()]
    return [editor.context_data(agents, collect(model_ids, model_values))] * len(editors)


@callback(
    Output({"type": wrap_type(ids.MODEL_PARAM), "key": ALL}, "hidden"),
    Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    State({"type": wrap_type(ids.MODEL_PARAM), "key": ALL}, "id"),
    State(ids.MODEL, "value"),
)
def show_used_parameters(model_values, model_ids, wraps, model):
    """Hide the model parameters that the current choices leave unused (``shown_when``)."""
    values = {**{p.key: p.default for p in MODELS.get(model).parameters}, **collect(model_ids, model_values)}
    specs = {p.key: p for p in MODELS.get(model).parameters}
    return [w["key"] in specs and not specs[w["key"]].shown(values) for w in wraps]


@callback(
    Output({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    Input(editor.part_id(editor.ACCEPTED, ids.MODEL_PARAM, ALL), "data"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    State(ids.MODEL, "value"),
    prevent_initial_call=True,
)
def select_custom(accepted, control_ids, model):
    """After Accept in a distribution editor, set its owner choice to Custom."""
    trigger = ctx.triggered_id
    if not isinstance(trigger, Mapping) or not ctx.triggered[0]["value"]:
        raise PreventUpdate  # an editor (re)created by the model panel, not an Accept
    owner = next((p.owner for p in MODELS.get(model).parameters
                  if p.kind == "distribution" and p.key == trigger["key"]), None)
    if owner is None:
        raise PreventUpdate
    return [CUSTOM if c["key"] == owner else no_update for c in control_ids]


@callback(
    Output(ids.TOPOLOGY_PARAMS, "children"),
    Output(ids.TOPOLOGY_INFO, "children"),
    Output(ids.LAYOUT, "value"),
    Output(ids.TOPOLOGY_PANEL_FOR, "data"),
    Input(ids.TOPOLOGY, "value"),
    Input(ids.LOADED, "data"),
)
def render_topology_panel(topology, loaded):
    spec = TOPOLOGIES.get(topology)
    values = _loaded_values(loaded, "topology_params", "topology", topology)
    if spec.hint:  # long description: one line here, the rest and the source in the popover
        full = [html.P(spec.description), reference_markdown(spec.reference)]
        info = help_line(spec.hint, info_button(info_id(ids.TOPOLOGY), spec.label, full))
    else:
        info = [html.Div(spec.description), reference_markdown(spec.reference)]
    return (parameter_panel(spec.parameters, values, ids.TOPOLOGY_PARAM), info, spec.layout,
            (loaded or {}).get("nonce"))


@callback(
    Output(ids.COMPOSITION_WARNING, "children"),
    Output(ids.COMPOSITION_WARNING, "is_open"),
    [Input(ids.SHARE[r], "value") for r in GROUP_ORDER],
    Input(ids.MODEL, "value"),
    Input(ids.N_AGENTS, "value"),
)
def check_composition(*args):
    """Warn when the role shares, rounded per role as Generate rounds them, exceed the population.

    Traits go on top of roles, so their shares are not added.
    """
    *shares, model, n_agents = args
    if n_agents is None:
        return None, False  # Generate reports the invalid number of agents
    allowed = MODELS.get(model).roles
    composition = {r: float(s or 0) for r, s in zip(GROUP_ORDER, shares, strict=True)}
    try:
        role_counts(int(n_agents), composition, allowed)
    except ValueError as error:
        counts = [f"{share_to_count(int(n_agents), composition[r])} {ROLES[r].label.lower()}"
                  for r in ASSIGNMENT_ORDER if r in allowed and composition[r] > 0]
        return (f"{error} Each share is rounded to whole agents: with {int(n_agents)} agents "
                f"this gives {', '.join(counts)}."), True
    return None, False


# A browser file input only fires when a *different* file is chosen, so reopening the same file
# (e.g. to discard changes) would do nothing. Clear the input after every upload.
clientside_callback(
    """function (contents) {
        const input = document.querySelector('#%s input[type=file]');
        if (input) { input.value = ''; }
        return window.dash_clientside.no_update;
    }""" % ids.UPLOAD,
    Output(ids.UPLOAD_RESET, "data"),
    Input(ids.UPLOAD, "contents"),
    prevent_initial_call=True,
)
