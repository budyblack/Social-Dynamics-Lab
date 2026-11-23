"""Scenario panel: loading presets/files and rendering model and topology controls."""

from __future__ import annotations

import base64
import binascii
import json
import math
import uuid
from collections.abc import Iterable, Mapping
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

from ....core.models import MODELS
from ....core.network import TOPOLOGIES, WEIGHTINGS
from ....core.parameters import Parameter, resolve
from ....core.population import PLACEMENTS, role_counts, share_to_count
from ....core.presets import PRESETS
from ....core.roles import ASSIGNMENT_ORDER, REGULAR, ROLES
from ....core.scenario import (
    SCENARIO_PARAMETERS,
    Scenario,
    build_population,
    composition_parameter,
)
from ... import cyto
from ...components.common import information_badge, reference_markdown, role_options
from ...components.controls import collect, parameter_controls, parameter_panel
from . import ids
from .layout import INITIAL_LABELS, SEED

DEFAULT_PRESET = "consensus"
# Anything a malformed file can make the decoder raise; turned into a message, never a 500.
UPLOAD_ERRORS = (ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError)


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


def generator_scenario(controls: dict[str, Any]) -> Scenario:
    """Scenario that generates its network from the current panel settings.

    Raises ``ValueError`` (with the control's name and range) when a numeric
    control is empty or invalid. ``steps`` is read only if ``controls`` has it.
    """
    steps = SCENARIO_PARAMETERS["steps"]
    return Scenario(
        model=controls["model"],
        model_params=collect(controls.get("model_ids", []), controls.get("model_values", [])),
        topology=controls["topology"],
        topology_params=collect(controls["topology_ids"], controls["topology_values"]),
        n_agents=required_number(controls["n_agents"], SCENARIO_PARAMETERS["n_agents"]),
        weighting=controls["weighting"],
        self_weight=required_number(controls["self_weight"], SCENARIO_PARAMETERS["self_weight"]),
        composition=dict(zip(ASSIGNMENT_ORDER, (float(v or 0) for v in controls["shares"]), strict=True)),
        placement=dict(zip(ASSIGNMENT_ORDER, controls["places"], strict=True)),
        steps=required_number(controls["steps"], steps) if "steps" in controls else steps.default,
        seed=required_number(controls["seed"], SEED),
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
        "composition": {r: float(scenario.composition.get(r) or 0.0) for r in ASSIGNMENT_ORDER},
        "placement": {r: scenario.placement.get(r) or "random" for r in ASSIGNMENT_ORDER},
    }


def explicit_scenario(controls: dict[str, Any], elements: cyto.Elements) -> tuple[Scenario, list[str]]:
    """Scenario that simulates exactly the network drawn in the editor, plus its node ids.

    ``n_agents`` is taken from the drawn network (the "Number of agents" control
    only matters for Generate), and roles the model does not support become regular.
    """
    network, roles, initial, node_ids = cyto.from_elements(elements)
    allowed = MODELS.get(controls["model"]).roles
    placeholder = {**controls, "n_agents": SCENARIO_PARAMETERS["n_agents"].default}
    scenario = generator_scenario(placeholder).replace(
        n_agents=network.n_agents, network=network,
        roles=[r if r in allowed else REGULAR for r in roles], initial_opinions=initial,
    )
    return scenario, node_ids


GENERATOR_STATE = dict(
    topology=State(ids.TOPOLOGY, "value"),
    topology_ids=State({"type": ids.TOPOLOGY_PARAM, "key": ALL}, "id"),
    topology_values=State({"type": ids.TOPOLOGY_PARAM, "key": ALL}, "value"),
    n_agents=State(ids.N_AGENTS, "value"),
    weighting=State(ids.WEIGHTING, "value"),
    self_weight=State(ids.SELF_WEIGHT, "value"),
    seed=State(ids.SEED, "value"),
    shares=[State(ids.SHARE[r], "value") for r in ASSIGNMENT_ORDER],
    places=[State(ids.PLACE[r], "value") for r in ASSIGNMENT_ORDER],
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
    """Whether ``scenario`` (network ``edited`` by hand or not) is still the generated ``example``."""
    try:
        return scenario_key(scenario, edited) == scenario_key(example, False)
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


def _known(registry, key: Any, what: str):
    if not isinstance(key, str) or key not in registry:
        available = ", ".join(registry.keys())
        raise ValueError(f"Unknown {what} '{key}'. Available: {available}.")
    return registry.get(key)


def _check_values(parameters: Iterable[Parameter], values: Any, what: str) -> None:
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


def validate_scenario(scenario: Scenario) -> Scenario:
    """Check a scenario read from a file field by field; raise ``ValueError`` with a readable reason."""
    model = _known(MODELS, scenario.model, "model")
    topology = _known(TOPOLOGIES, scenario.topology, "topology")
    if scenario.weighting not in WEIGHTINGS:
        raise ValueError(f"Unknown trust weighting '{scenario.weighting}'. Available: {', '.join(WEIGHTINGS)}.")
    _check_values(model.parameters, scenario.model_params, "model")
    _check_values(topology.parameters, scenario.topology_params, "topology")
    if not isinstance(scenario.composition, Mapping) or not isinstance(scenario.placement, Mapping):
        raise ValueError("composition and placement must be JSON objects.")
    composition = {}
    for role, share in scenario.composition.items():
        if role not in ASSIGNMENT_ORDER:
            raise ValueError(f"Unknown role '{role}' in the composition.")
        composition[role] = required_number(share, composition_parameter(role))
    for role, place in scenario.placement.items():
        if role not in ASSIGNMENT_ORDER or place not in PLACEMENTS:
            raise ValueError(f"Unknown placement '{place}' for role '{role}'.")
    scenario = scenario.replace(
        composition=composition,
        self_weight=float(required_number(scenario.self_weight, SCENARIO_PARAMETERS["self_weight"])),
        steps=required_number(scenario.steps, SCENARIO_PARAMETERS["steps"]),
        seed=required_number(scenario.seed, SEED),
    )
    if scenario.network is not None:
        network = scenario.network
        weights = [w for _, _, w in network.edges] + list(network.self_weights)
        if not all(math.isfinite(w) and w >= 0 for w in weights):
            raise ValueError("Trust weights and self-confidences must be finite numbers ≥ 0.")
        scenario = scenario.replace(n_agents=network.n_agents)
    else:
        scenario = scenario.replace(n_agents=required_number(scenario.n_agents, SCENARIO_PARAMETERS["n_agents"]))
    for agent, value in scenario.initial_opinions.items():
        if not 0 <= agent < scenario.n_agents:
            raise ValueError(f"An initial opinion is given for agent {agent}, but the network has "
                             f"{scenario.n_agents} agents.")
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"The initial opinion of agent {agent} is {value:g}; it must lie in [0, 1].")
        if model.observable_kind == "belief" and value in (0.0, 1.0):
            raise ValueError(f"The initial belief in θ* of agent {agent} is {value:g}; in learning "
                             "models it must lie strictly between 0 and 1.")
    build_population(scenario, model.roles)  # roles, composition and topology parameters
    return scenario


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
        shares=[Output(ids.SHARE[r], "value") for r in ASSIGNMENT_ORDER],
        places=[Output(ids.PLACE[r], "value") for r in ASSIGNMENT_ORDER],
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
                "shares": [no_update] * len(ASSIGNMENT_ORDER), "places": [no_update] * len(ASSIGNMENT_ORDER),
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
        shares=[scenario.composition.get(r, 0.0) for r in ASSIGNMENT_ORDER],
        places=[scenario.placement.get(r, "random") for r in ASSIGNMENT_ORDER],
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
        steps=Input(ids.STEPS, "value"),
        **SETTING_INPUTS,
    ),
    state=dict(
        model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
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
        hidden=[Output(ids.ROLE_ROW[r], "hidden") for r in ASSIGNMENT_ORDER],
        network_params=Output(ids.NETWORK_MODEL_PARAMS, "children"),
        agent_params=Output(ids.AGENT_MODEL_PARAMS, "children"),
        role_params=[Output(ids.ROLE_PARAMS[r], "children") for r in ASSIGNMENT_ORDER],
        paint_options=Output(ids.PAINT_ROLE, "options"),
        paint_value=Output(ids.PAINT_ROLE, "value"),
        node_roles=Output(ids.NODE_ROLE, "options"),
        initial_label=Output(ids.NODE_INITIAL_LABEL, "children"),
        panel_for=Output(ids.MODEL_PANEL_FOR, "data"),
    ),
    inputs=dict(model=Input(ids.MODEL, "value"), loaded=Input(ids.LOADED, "data")),
    state=dict(paint_role=State(ids.PAINT_ROLE, "value")),
)
def render_model_panel(model, loaded, paint_role):
    spec = MODELS.get(model)
    values = _loaded_values(loaded, "model_params", "model", model)
    options = role_options(spec.roles)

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
        hidden=[r not in spec.roles for r in ASSIGNMENT_ORDER],
        role_params=[controls("agents", r) for r in ASSIGNMENT_ORDER],
        paint_options=options,
        # keep the select's value among its options, or Paint would silently ignore every click
        paint_value=paint_role if paint_role in spec.roles else REGULAR,
        node_roles=options,
        initial_label=INITIAL_LABELS[spec.observable_kind],
        panel_for=(loaded or {}).get("nonce"),
    )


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
    info = [html.Div(spec.description), reference_markdown(spec.reference)]
    return (parameter_panel(spec.parameters, values, ids.TOPOLOGY_PARAM), info, spec.layout,
            (loaded or {}).get("nonce"))


@callback(
    Output(ids.COMPOSITION_WARNING, "children"),
    Output(ids.COMPOSITION_WARNING, "is_open"),
    [Input(ids.SHARE[r], "value") for r in ASSIGNMENT_ORDER],
    Input(ids.MODEL, "value"),
    Input(ids.N_AGENTS, "value"),
)
def check_composition(*args):
    """Warn when the shares, rounded per role as Generate rounds them, exceed the population."""
    *shares, model, n_agents = args
    if n_agents is None:
        return None, False  # Generate reports the invalid number of agents
    allowed = MODELS.get(model).roles
    composition = {r: float(s or 0) for r, s in zip(ASSIGNMENT_ORDER, shares, strict=True)}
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
