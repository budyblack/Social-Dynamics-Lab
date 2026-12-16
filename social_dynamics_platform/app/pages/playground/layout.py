"""Static structure of the playground: scenario panel, network editor, results.

The explanatory text shown here is in ``texts.py``; parameter explanations are the
``help`` of each ``Parameter`` in ``core/``.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
import dash_cytoscape as cyto
from dash import dcc, html

from ....core.ensemble import BANDS, DEFAULT_BAND
from ....core.models import MODELS
from ....core.network import TOPOLOGIES, WEIGHTING_HINT, WEIGHTING_NOTE, WEIGHTINGS
from ....core.population import PLACEMENT_HELP, PLACEMENTS
from ....core.presets import PRESETS
from ....core.roles import REGULAR, ROLES, TRAITS
from ....core.scenario import SCENARIO_PARAMETERS, Scenario, composition_parameter
from ...components.common import icon, panel, role_options, role_swatch
from ...components.controls import help_line, info_button, info_id, label_row, parameter_control, symbol
from ...cyto import LAYOUTS
from ...figures import empty_figure
from . import ids
from .texts import (
    ADD_AGENT_HELP,
    AGENT_HELP,
    ALL_AGENTS_LABEL,
    APPLY_SETTINGS_HELP,
    DISTRIBUTION_NOTE,
    EDGE_WEIGHT_HELP,
    EXPORT_NOTE,
    FILE_NOTE,
    GENERATE_HINT,
    GENERATE_NOTE,
    INITIAL_LABELS,
    INSPECTOR_EMPTY,
    INTERPRETATION_NOTE,
    LAYOUT_HELP,
    MODES,
    REASSIGN_HINT,
    REASSIGN_NOTE,
    REGENERATE_HELP,
    REGULAR_NOTE,
    RELAYOUT_HELP,
    REVERSE_HELP,
    SEED_MODES,
    SEEDS_HINT,
    SEEDS_NOTE,
    STATE_HELP,
    SELF_WEIGHT_HELP,
    STUBBORN_IN_HELP,
    WEIGHT_EDIT_HINT,
)


def _select(component_id: str, options: dict[str, str], value: str) -> dbc.Select:
    return dbc.Select(id=component_id, value=value, size="sm",
                      options=[{"label": label, "value": key} for key, label in options.items()])


def _section(title: str, children: list, item_id: str) -> dbc.AccordionItem:
    return dbc.AccordionItem(children, title=title, item_id=item_id)


def _role_row(role: str) -> html.Div:
    """Share and placement of a role or trait; its label is set per model."""
    return html.Div(
        [
            html.Div([role_swatch(role)], id=ids.ROLE_LABEL[role], className="mb-1"),
            dbc.Row([
                dbc.Col(parameter_control(composition_parameter(role), 0.0, ids.SHARE[role]), xs=7),
                dbc.Col([label_row("Placed on", info_button(info_id(ids.PLACE[role]), "placement",
                                                            PLACEMENT_HELP)),
                         _select(ids.PLACE[role], PLACEMENTS, "random")], xs=5),
            ], className="g-2"),
            html.Div(id=ids.ROLE_PARAMS[role]),
        ],
        id=ids.ROLE_ROW[role],
        className="role-row",
    )


def scenario_panel(defaults: Scenario) -> dbc.Card:
    presets = {p.key: p.title for p in PRESETS}
    body = [
        html.Div([
            dcc.Upload(dbc.Button([icon("folder2-open", "me-1"), "Open file"], size="sm",
                                  color="secondary", outline=True, className="w-100"),
                       id=ids.UPLOAD, accept=".json", style={"width": "100%"},
                       style_active={"opacity": 0.6}),
            dbc.Button([icon("save", "me-1"), "Save file"], id=ids.DOWNLOAD_SCENARIO, size="sm",
                       color="secondary", outline=True, className="w-100"),
        ], style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "0.5rem"},
            title=FILE_NOTE),
        dcc.Download(id=ids.SCENARIO_FILE),
        dbc.FormText(FILE_NOTE, className="param-help d-block mt-1 mb-3"),
        dbc.Label("Guided example", className="param-label"),
        dbc.Select(id=ids.PRESET, size="sm", placeholder="Start from a guided example…",
                   options=[*({"label": t, "value": k} for k, t in presets.items()),
                            {"label": "Custom (changed from the example)", "value": ids.CUSTOM,
                             "disabled": True}]),
        dbc.Alert(id=ids.LESSON, color="info", is_open=False, className="lesson mt-2 mb-0"),
        dbc.Accordion(
            [
                _section("1 · Model", [
                    _select(ids.MODEL, {m.key: m.name for m in MODELS}, defaults.model),
                    html.Div(id=ids.MODEL_SUMMARY, className="model-summary"),
                    html.Div(id=ids.MODEL_PARAMS),
                ], "model"),
                _section("2 · Network", [
                    help_line(GENERATE_HINT, info_button(ids.GENERATE_INFO, "the generated network",
                                                         GENERATE_NOTE), className="mb-2"),
                    parameter_control(SCENARIO_PARAMETERS["n_agents"], defaults.n_agents, ids.N_AGENTS),
                    dbc.Label("Topology", className="param-label"),
                    _select(ids.TOPOLOGY, {t.key: t.label for t in TOPOLOGIES}, defaults.topology),
                    html.Div(id=ids.TOPOLOGY_INFO, className="param-help mt-1 mb-2"),
                    html.Div(id=ids.TOPOLOGY_PARAMS),
                    html.Div([
                        label_row("Trust between agents",
                                  info_button(info_id(ids.WEIGHTING), "trust between agents",
                                              " ".join([*WEIGHTINGS.values(), WEIGHTING_NOTE]))),
                        dbc.RadioItems(id=ids.WEIGHTING, value=defaults.weighting,
                                       options=[{"label": text.split(":")[0], "value": key}
                                                for key, text in WEIGHTINGS.items()]),
                        help_line(WEIGHTING_HINT),
                    ], className="param-control"),
                    parameter_control(SCENARIO_PARAMETERS["self_weight"], defaults.self_weight,
                                      ids.SELF_WEIGHT),
                    html.Div(id=ids.NETWORK_MODEL_PARAMS, className="mt-3"),
                ], "network"),
                _section("3 · Agents", [
                    html.P(REGULAR_NOTE, className="param-help"),
                    *[_role_row(group) for group in (*ROLES, *TRAITS) if group != REGULAR],
                    dbc.Alert(id=ids.COMPOSITION_WARNING, color="warning", is_open=False,
                              className="small py-2"),
                    help_line(REASSIGN_HINT, info_button(ids.REASSIGN_INFO, "role assignment",
                                                         REASSIGN_NOTE)),
                    html.Div(id=ids.AGENT_MODEL_PARAMS, className="mt-3"),
                ], "agents"),
                _section("4 · Simulation", [
                    parameter_control(SCENARIO_PARAMETERS["steps"], defaults.steps, ids.STEPS),
                    parameter_control(SCENARIO_PARAMETERS["seed"], defaults.seed, ids.SEED),
                    dbc.Switch(id=ids.AUTO_RUN, value=True, label="Re-run automatically after every change"),
                    dbc.Button([icon("play-fill", "me-1"), "Run simulation"], id=ids.RUN,
                               color="primary", className="w-100 mt-2"),
                ], "simulation"),
            ],
            always_open=True,
            active_item=["model", "network", "agents", "simulation"],
            className="mt-3 scenario-accordion",
        ),
    ]
    return panel("Scenario", body, "sliders", className="scenario-panel")


def _inspector() -> html.Div:
    # step="any": with a fixed step the browser rejects e.g. 0.25 and Dash receives None.
    self_param = SCENARIO_PARAMETERS["self_weight"]
    node_panel = html.Div([
        html.Div(id=ids.NODE_TITLE, className="fw-semibold mb-2"),
        dbc.Label("Role", className="param-label"),
        dbc.Select(id=ids.NODE_ROLE, options=role_options(ROLES), size="sm"),
        html.Div([
            label_row("Stubborn in", info_button(info_id(ids.NODE_STUBBORN), "stubbornness",
                                                 STUBBORN_IN_HELP)),
            dbc.Checklist(id=ids.NODE_STUBBORN, value=[], inline=True, options=[], className="small"),
        ], id=ids.NODE_STUBBORN_WRAP, hidden=True, className="mt-2"),
        html.Div(id=ids.NODE_BELIEF_TITLE, className="local-title belief-title"),
        dbc.Row([
            dbc.Col([dbc.Label([self_param.label, " ", symbol(self_param.symbol), " (≥ 0)"],
                               className="param-label mt-2"),
                     dbc.Input(id=ids.NODE_SELF, type="number", min=0, step="any", size="sm")], xs=6),
            dbc.Col([dbc.Label("Normalised, 0 to 1", className="param-label mt-2"),
                     # no min/max: an out-of-range value must reach the server and be reported
                     dbc.Input(id=ids.NODE_SELF_SHARE, type="number", step="any", size="sm")], xs=6),
        ], className="g-2"),
        help_line(WEIGHT_EDIT_HINT, info_button(info_id(ids.NODE_SELF), "self-confidence",
                                                [html.P(self_param.help), html.P(SELF_WEIGHT_HELP)])),
        html.Div([
            dbc.Label(INITIAL_LABELS["opinion"], id=ids.NODE_INITIAL_LABEL, className="param-label mt-2"),
            # no min/max: an out-of-range value must reach the server and be reported, not become "empty"
            dbc.Input(id=ids.NODE_INITIAL, type="number", step="any", size="sm"),
        ], id=ids.NODE_INITIAL_WRAP),
        html.Div(id=ids.NODE_LOCAL),
        html.Div(id=ids.NODE_INFO, className="param-help mt-2"),
    ], id=ids.NODE_PANEL, hidden=True)
    edge_panel = html.Div([
        html.Div(id=ids.EDGE_TITLE, className="fw-semibold mb-2"),
        html.Div(id=ids.EDGE_NOTE, className="param-help"),
        html.Div(id=ids.EDGE_BELIEF_TITLE, className="local-title belief-title network-title"),
        dbc.Row([
            dbc.Col([dbc.Label("Trust weight (≥ 0)", className="param-label"),
                     dbc.Input(id=ids.EDGE_WEIGHT, type="number", min=0, step="any", size="sm")], xs=6),
            dbc.Col([dbc.Label("Normalised, 0 to 1", className="param-label"),
                     # no min/max: an out-of-range value must reach the server and be reported
                     dbc.Input(id=ids.EDGE_SHARE, type="number", step="any", size="sm")], xs=6),
        ], className="g-2"),
        help_line(WEIGHT_EDIT_HINT, info_button(info_id(ids.EDGE_WEIGHT), "trust weights",
                                                EDGE_WEIGHT_HELP)),
        html.Div(id=ids.EDGE_LOCAL),
        dbc.Button([icon("arrow-left-right", "me-1"), "Reverse direction"], id=ids.REVERSE,
                   size="sm", color="secondary", outline=True, className="mt-2", title=REVERSE_HELP),
    ], id=ids.EDGE_PANEL, hidden=True)
    actions = html.Div([
        dbc.Button("Apply", id=ids.APPLY, size="sm", color="primary", className="me-2"),
        dbc.Button("Delete", id=ids.DELETE, size="sm", color="danger", outline=True),
        html.Div(id=ids.INSPECTOR_MESSAGE, className="mt-2"),
    ], className="mt-2")
    return html.Div([
        html.Div(INSPECTOR_EMPTY, id=ids.INSPECTOR_EMPTY,
                 className="param-help"),
        node_panel, edge_panel,
        html.Div(actions, id=ids.ACTIONS, hidden=True),
    ], className="inspector")


def _group(label: str, children: list) -> html.Section:
    """Labelled block of the Network panel."""
    return html.Section([html.Div(label, className="net-group-label"), *children], className="net-group")


def _network_status() -> html.Div:
    """Status bar above the canvas: message, Apply changes and Regenerate (filled by the editor)."""
    return html.Div([
        html.Div(id=ids.NETWORK_MESSAGE, className="network-status-text"),
        html.Div([
            html.Span(dbc.Button(
                [icon("check2", "me-1"), "Apply changes"], id=ids.APPLY_SETTINGS, color="primary",
                size="sm", title=APPLY_SETTINGS_HELP),
                id=ids.APPLY_WRAP, hidden=True),
            html.Span(dbc.Button(
                [icon("shuffle", "me-1"), "Regenerate (discard edits)"], id=ids.GENERATE,
                color="secondary", outline=True, size="sm",
                title=REGENERATE_HELP),
                id=ids.GENERATE_WRAP, hidden=True),
        ], className="network-status-actions"),
    ], id=ids.NETWORK_STATUS, className="network-status")


def network_panel() -> dbc.Card:
    modes = dbc.RadioItems(
        id=ids.MODE, value="select", className="btn-group btn-group-sm",
        inputClassName="btn-check", labelClassName="btn btn-outline-primary",
        labelCheckedClassName="active",
        options=[{"label": [icon(i, "me-1"), label], "value": key} for key, (i, label, _) in MODES.items()],
    )
    toolbar = html.Div([
        modes,
        dbc.Button([icon("plus-circle", "me-1"), "Add agent"], id=ids.ADD_NODE, size="sm",
                   color="primary", outline=True, title=ADD_AGENT_HELP),
        html.Div(dbc.Select(id=ids.PAINT_ROLE, value=REGULAR, size="sm", options=role_options(ROLES)),
                 id=ids.PAINT_WRAP, hidden=True, className="paint-select"),
        dbc.Switch(id=ids.TWO_WAY, value=True, label="Two-way ties", className="mb-0"),
    ], className="toolbar")
    channel = html.Div([
        html.Span("Network shown: ", className="param-label me-2"),
        dbc.RadioItems(id=ids.CHANNEL, value=None, inline=True, options=[], className="small d-inline-block"),
    ], id=ids.CHANNEL_WRAP, hidden=True)
    view = html.Div([
        dbc.RadioItems(id=ids.COLOR_BY, value="role", inline=True,
                       options=[{"label": "Colour by role", "value": "role"},
                                {"label": "Colour by opinion", "value": "opinion"}]),
        html.Div([
            html.Span(dbc.Select(id=ids.LAYOUT, value="spring", size="sm",
                                 options=[{"label": v, "value": k} for k, v in LAYOUTS.items()]),
                      title=LAYOUT_HELP),
            dbc.Button(icon("arrow-repeat"), id=ids.RELAYOUT, size="sm", color="secondary",
                       outline=True, title=RELAYOUT_HELP),
        ], className="layout-picker"),
    ], className="view-row")
    playback = html.Div([
        dbc.Button(icon("play-fill"), id=ids.PLAY, size="sm", color="primary", title="Play / pause"),
        html.Div(dcc.Slider(id=ids.FRAME, min=0, max=0, step=1, value=0, marks=None,
                            updatemode="drag", allow_direct_input=False), className="flex-grow-1"),
        html.Div(id=ids.TIME_LABEL, className="time-label"),
        dcc.Interval(id=ids.TICK, interval=120, disabled=True),
    ], className="playback")
    body = [
        _group("Status", [_network_status()]),
        _group("Edit and view", [
            toolbar,
            html.Div(MODES["select"][2], id=ids.MODE_HINT, className="mode-hint"),
            cyto.Cytoscape(
                id=ids.GRAPH, elements=[], layout={"name": "preset", "fit": True, "padding": 20},
                style={"width": "100%", "height": "440px"}, minZoom=0.2, maxZoom=4,
                boxSelectionEnabled=False, autoRefreshLayout=False, className="graph-canvas",
            autounselectify=True,  # the stylesheet marks the inspected element
            ),
            channel,
            view,
            html.Div(id=ids.LEGEND, className="legend-row"),
            html.Div(id=ids.NETWORK_INFO, className="param-help"),
        ]),
        _group("Simulation playback", [playback]),
        _group("Inspector", [_inspector()]),
    ]
    return panel("Network", body, "bezier2")


def _seed_input(component_id: str, label: str, value: int) -> dbc.Col:
    seed = SCENARIO_PARAMETERS["seed"]
    return dbc.Col([
        dbc.Label(label, className="param-label"),
        dbc.Input(id=component_id, type="number", value=value, min=seed.minimum, max=seed.maximum,
                  step=1, size="sm", debounce=True, persistence=True, persistence_type="session"),
    ], xs=3)


def _seed_controls() -> html.Div:
    """Seeds of the run and the quantile band drawn across them (every result tab uses them)."""
    return html.Div([
        label_row("Seeds", info_button(ids.SEEDS_INFO, "repeating over seeds",
                                       [html.P(p) for p in SEEDS_NOTE])),
        dbc.RadioItems(id=ids.SEED_MODE, value="single", inline=True, persistence=True,
                       persistence_type="session",
                       options=[{"label": v, "value": k} for k, v in SEED_MODES.items()]),
        # Range settings, shown only for "Range of seeds" (see results_callbacks.show_seed_range)
        html.Div([
            dbc.Row([
                _seed_input(ids.SEED_FIRST, "First seed", 0),
                _seed_input(ids.SEED_LAST, "Last seed", 9),
                dbc.Col([
                    dbc.Label("Band across seeds", className="param-label"),
                    dbc.Select(id=ids.BAND, value=DEFAULT_BAND, size="sm", persistence=True,
                               persistence_type="session",
                               options=[{"label": label, "value": key}
                                        for key, (label, _, _) in BANDS.items()]),
                ], xs=6),
            ], className="g-2 mt-1"),
            help_line(SEEDS_HINT),
        ], id=ids.SEED_RANGE, hidden=True),
    ], className="seed-controls")


def _state_picker() -> html.Div:
    """State under analysis in learning models (filled and shown by results_callbacks.list_states)."""
    return html.Div([
        label_row("State under analysis"),
        dbc.RadioItems(id=ids.STATE, value=0, inline=True, options=[], className="small"),
        help_line(STATE_HELP),
    ], id=ids.STATE_WRAP, hidden=True, className="state-picker")


def results_panel() -> dbc.Card:
    tabs = dbc.Tabs([
        dbc.Tab([
            html.Div([
                label_row("Agent"),
                dcc.Dropdown(id=ids.AGENT, value=ids.ALL_AGENTS, clearable=False, searchable=True,
                             options=[{"label": ALL_AGENTS_LABEL, "value": ids.ALL_AGENTS}]),
                help_line(AGENT_HELP),
            ], className="mt-2 agent-picker"),
            dbc.Switch(id=ids.SHOW_AGENTS, value=True, label="Show individual agents (up to 150)", className="mt-2"),
            dcc.Graph(id=ids.TRAJECTORIES, figure=empty_figure("Running…"), config={"displaylogo": False},
                      className="result-graph"),
        ], label="Opinions over time", tab_id="trajectories"),
        dbc.Tab([
            html.P(INTERPRETATION_NOTE, className="param-help mt-2"),
            dbc.Row([
                dbc.Col([dbc.Label("Hypothesis θ", className="param-label"),
                         dbc.Select(id=ids.INTERPRETATION_STATE, value=0, options=[], size="sm")], xs=6),
                dbc.Col([dbc.Label("Signal ω", className="param-label"),
                         dbc.Select(id=ids.INTERPRETATION_SIGNAL, value=0, options=[], size="sm")], xs=6),
            ], className="g-2"),
            dcc.Graph(id=ids.INTERPRETATIONS, figure=empty_figure("Running…"), config={"displaylogo": False},
                      className="result-graph"),
        ], label="Interpretations over time", tab_id="interpretations", id=ids.INTERPRETATION_TAB,
            tab_style={"display": "none"}),
        dbc.Tab([
            html.P(DISTRIBUTION_NOTE, className="param-help mt-2"),
            dcc.Graph(id=ids.DISTRIBUTION, config={"displaylogo": False}, className="result-graph"),
        ], label="Distribution", tab_id="distribution"),
        dbc.Tab(html.Div(id=ids.METRICS, className="mt-2"), label="Metrics", tab_id="metrics"),
        dbc.Tab(html.Div(id=ids.THEORY, className="mt-2"), label="Theory", tab_id="theory"),
        dbc.Tab(html.Div([
            html.P(EXPORT_NOTE, className="param-help"),
            dbc.Button([icon("table", "me-1"), "Trajectories (CSV)"], id=ids.DOWNLOAD_HISTORY,
                       size="sm", color="primary", outline=True),
            dcc.Download(id=ids.HISTORY_FILE),
        ], className="mt-3"), label="Export", tab_id="export"),
    ], id=ids.RESULT_TABS, active_tab="trajectories")
    body = [
        _seed_controls(),
        _state_picker(),
        html.Div(id=ids.RESULT_HEADER, className="result-header"),
        html.Div(id=ids.STATUS),
        dcc.Loading(tabs, type="dot", delay_show=300),
    ]
    return panel("Results", body, "graph-up")


def layout(preset: str | None = None, model: str | None = None) -> html.Div:
    defaults = Scenario(model if model in MODELS else "degroot")
    return html.Div([
        dcc.Store(id=ids.LOADED),
        dcc.Store(id=ids.MODEL_PANEL_FOR),
        dcc.Store(id=ids.TOPOLOGY_PANEL_FOR),
        dcc.Store(id=ids.NETWORK_SOURCE),
        dcc.Store(id=ids.UPLOAD_RESET),
        dcc.Store(id=ids.PENDING),
        dcc.Store(id=ids.VERSION, data=0),
        dcc.Store(id=ids.SELECTION),
        dcc.Store(id=ids.RESULT),
        dcc.Store(id=ids.QUERY, data={"preset": preset if preset in PRESETS else None,
                                       "model": model if model in MODELS else None}),
        dbc.Row([
            dbc.Col(scenario_panel(defaults), xl=3, lg=4),
            dbc.Col(network_panel(), xl=4, lg=8),
            dbc.Col(results_panel(), xl=5, lg=12),
        ], className="g-3"),
    ], className="playground")
