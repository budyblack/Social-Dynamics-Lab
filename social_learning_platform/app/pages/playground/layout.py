"""Static structure of the playground: scenario panel, network editor, results."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import dash_cytoscape as cyto
from dash import dcc, html

from ....core.models import MODELS
from ....core.network import TOPOLOGIES, WEIGHTING_NOTE, WEIGHTINGS
from ....core.parameters import Parameter
from ....core.population import PLACEMENT_HELP, PLACEMENTS
from ....core.presets import PRESETS
from ....core.roles import REGULAR, ROLES
from ....core.scenario import SCENARIO_PARAMETERS, Scenario, composition_parameter
from ...components.common import icon, panel, role_options, role_swatch
from ...components.controls import parameter_control, symbol
from ...cyto import LAYOUTS
from ...figures import empty_figure
from . import ids

MODES = {
    "select": ("cursor", "Inspect",
               "Click an agent or a tie to see and edit it. Drag agents to rearrange the picture."),
    "connect": ("arrow-right", "Connect",
                ("Click the agent who speaks, then the agent who listens (click the first agent "
                 "again to cancel). The arrow shows the direction of influence. New ties get trust "
                 "weight 1; change it in Inspect mode.")),
    "paint": ("brush", "Paint role", "Click agents to give them the selected role."),
    "delete": ("eraser", "Delete", "Click an agent or a tie to remove it."),
}
SEED = Parameter("seed", "Random seed", "int", 0, minimum=0, maximum=10**6, step=1,
                 help="Same seed, same run: results are reproducible. Each source of randomness "
                      "(ties, trust weights, role placement, initial opinions, events during the "
                      "run) has its own draws from the seed, so changing one setting redraws only "
                      "what it controls. For example, switching to heterogeneous trust keeps the "
                      "ties, the roles and the initial opinions. A new topology or number of agents "
                      "gives new ties.")
# Inspector label of the per-agent initial value, by the model's observable kind.
INITIAL_LABELS = {
    "opinion": "Initial opinion, 0 to 1 (empty = drawn by the model)",
    "belief": ("Initial belief in θ*, strictly between 0 and 1, the rest split equally over the "
               "wrong states (empty = drawn by the model)"),
}
GENERATE_NOTE = ("The network on the canvas is built from these settings and the seed "
                 "(Simulation). Once you edit it by hand, the bar above the network shows which "
                 "changes are not applied yet.")
FILE_NOTE = ("A scenario file (.json) stores the whole configuration: model and parameters, the "
             "network on the canvas (with your edits), agent roles and simulation settings.")
EDGE_WEIGHT_HELP = (f"The trust weight is unnormalised. {WEIGHTING_NOTE} The normalised weight is "
                    "the share of the listener's attention this tie gets. Editing one updates the "
                    "other, keeping the listener's self-confidence and other trust weights fixed "
                    "(so their normalised weights change too). Click Apply to save.")
SELF_WEIGHT_HELP = (f"The self-confidence s is unnormalised. {WEIGHTING_NOTE} The normalised "
                    "self-confidence is the share of the agent's attention kept for its own opinion. "
                    "Editing one updates the other, keeping the agent's trust weights fixed (so their "
                    "normalised weights change too). An agent that gives no positive trust weight to "
                    "anyone keeps its own opinion: its normalised self-confidence is 1 whatever s. "
                    "Click Apply to save.")
REVERSE_HELP = ("Make the tie run the other way, keeping its trust weight. On a two-way tie the two "
                "directions swap their trust weights.")


def _select(component_id: str, options: dict[str, str], value: str) -> dbc.Select:
    return dbc.Select(id=component_id, value=value, size="sm",
                      options=[{"label": label, "value": key} for key, label in options.items()])


def _section(title: str, children: list, item_id: str) -> dbc.AccordionItem:
    return dbc.AccordionItem(children, title=title, item_id=item_id)


def _role_row(role: str) -> html.Div:
    return html.Div(
        [
            html.Div([role_swatch(role)], className="mb-1"),
            dbc.Row([
                dbc.Col(parameter_control(composition_parameter(role), 0.0, ids.SHARE[role]), xs=7),
                dbc.Col([dbc.Label(html.Span("Placed on", title=PLACEMENT_HELP), className="param-label"),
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
                    dbc.FormText(GENERATE_NOTE, className="param-help mb-2"),
                    parameter_control(SCENARIO_PARAMETERS["n_agents"], defaults.n_agents, ids.N_AGENTS),
                    dbc.Label("Topology", className="param-label"),
                    _select(ids.TOPOLOGY, {t.key: t.label for t in TOPOLOGIES}, defaults.topology),
                    html.Div(id=ids.TOPOLOGY_INFO, className="param-help mt-1 mb-2"),
                    html.Div(id=ids.TOPOLOGY_PARAMS),
                    html.Div([
                        dbc.Label("Trust between agents", className="param-label"),
                        dbc.RadioItems(id=ids.WEIGHTING, value=defaults.weighting,
                                       options=[{"label": text.split(":")[0], "value": key}
                                                for key, text in WEIGHTINGS.items()]),
                        dbc.FormText(" ".join([*WEIGHTINGS.values(), WEIGHTING_NOTE]), className="param-help"),
                    ], className="param-control"),
                    parameter_control(SCENARIO_PARAMETERS["self_weight"], defaults.self_weight,
                                      ids.SELF_WEIGHT),
                    html.Div(id=ids.NETWORK_MODEL_PARAMS, className="mt-3"),
                ], "network"),
                _section("3 · Agents", [
                    html.P("Every agent not assigned below is a regular agent.", className="param-help"),
                    html.P(["Placed on: ", PLACEMENT_HELP], className="param-help"),
                    *[_role_row(role) for role in ROLES if role != REGULAR],
                    dbc.Alert(id=ids.COMPOSITION_WARNING, color="warning", is_open=False,
                              className="small py-2"),
                    dbc.FormText("Changing shares or placements reassigns the roles. On a "
                                 "hand-edited network, use Apply changes above the network: only "
                                 "the roles you changed are placed again, on the network as drawn.",
                                 className="param-help"),
                    html.Div(id=ids.AGENT_MODEL_PARAMS, className="mt-3"),
                ], "agents"),
                _section("4 · Simulation", [
                    parameter_control(SCENARIO_PARAMETERS["steps"], defaults.steps, ids.STEPS),
                    parameter_control(SEED, defaults.seed, ids.SEED),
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
        dbc.Row([
            dbc.Col([dbc.Label(html.Span([self_param.label, " ", symbol(self_param.symbol), " (≥ 0)"],
                                         title=self_param.help), className="param-label mt-2"),
                     dbc.Input(id=ids.NODE_SELF, type="number", min=0, step="any", size="sm")], xs=6),
            dbc.Col([dbc.Label("Normalised, 0 to 1", className="param-label mt-2"),
                     # no min/max: an out-of-range value must reach the server and be reported
                     dbc.Input(id=ids.NODE_SELF_SHARE, type="number", step="any", size="sm")], xs=6),
        ], className="g-2"),
        dbc.FormText(SELF_WEIGHT_HELP, className="param-help"),
        html.Div([
            dbc.Label(INITIAL_LABELS["opinion"], id=ids.NODE_INITIAL_LABEL, className="param-label mt-2"),
            # no min/max: an out-of-range value must reach the server and be reported, not become "empty"
            dbc.Input(id=ids.NODE_INITIAL, type="number", step="any", size="sm"),
        ], id=ids.NODE_INITIAL_WRAP),
        html.Div(id=ids.NODE_INFO, className="param-help mt-2"),
    ], id=ids.NODE_PANEL, hidden=True)
    edge_panel = html.Div([
        html.Div(id=ids.EDGE_TITLE, className="fw-semibold mb-2"),
        dbc.Row([
            dbc.Col([dbc.Label("Trust weight (≥ 0)", className="param-label"),
                     dbc.Input(id=ids.EDGE_WEIGHT, type="number", min=0, step="any", size="sm")], xs=6),
            dbc.Col([dbc.Label("Normalised, 0 to 1", className="param-label"),
                     # no min/max: an out-of-range value must reach the server and be reported
                     dbc.Input(id=ids.EDGE_SHARE, type="number", step="any", size="sm")], xs=6),
        ], className="g-2"),
        dbc.FormText(EDGE_WEIGHT_HELP, className="param-help"),
        dbc.Button([icon("arrow-left-right", "me-1"), "Reverse direction"], id=ids.REVERSE,
                   size="sm", color="secondary", outline=True, className="mt-2", title=REVERSE_HELP),
    ], id=ids.EDGE_PANEL, hidden=True)
    actions = html.Div([
        dbc.Button("Apply", id=ids.APPLY, size="sm", color="primary", className="me-2"),
        dbc.Button("Delete", id=ids.DELETE, size="sm", color="danger", outline=True),
        html.Div(id=ids.INSPECTOR_MESSAGE, className="mt-2"),
    ], className="mt-2")
    return html.Div([
        html.Div("Select an agent or a tie in Inspect mode.", id=ids.INSPECTOR_EMPTY,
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
                size="sm", title="Apply the changed trust, self-confidence and role settings to the "
                                 "network as drawn, keeping your other edits."),
                id=ids.APPLY_WRAP, hidden=True),
            html.Span(dbc.Button(
                [icon("shuffle", "me-1"), "Regenerate (discard edits)"], id=ids.GENERATE,
                color="secondary", outline=True, size="sm",
                title="Build a new network from the Scenario settings, discarding the hand edits."),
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
                   color="primary", outline=True,
                   title="Add an unconnected agent with the self-confidence set in the Network section "
                         "(in Paint mode, with the selected role)."),
        html.Div(dbc.Select(id=ids.PAINT_ROLE, value=REGULAR, size="sm", options=role_options(ROLES)),
                 id=ids.PAINT_WRAP, hidden=True, className="paint-select"),
        dbc.Switch(id=ids.TWO_WAY, value=True, label="Two-way ties", className="mb-0"),
    ], className="toolbar")
    view = html.Div([
        dbc.RadioItems(id=ids.COLOR_BY, value="role", inline=True,
                       options=[{"label": "Colour by role", "value": "role"},
                                {"label": "Colour by opinion", "value": "opinion"}]),
        html.Div([
            html.Span(dbc.Select(id=ids.LAYOUT, value="spring", size="sm",
                                 options=[{"label": v, "value": k} for k, v in LAYOUTS.items()]),
                      title="Choose a layout, then click ↻ to rearrange the picture"),
            dbc.Button(icon("arrow-repeat"), id=ids.RELAYOUT, size="sm", color="secondary",
                       outline=True, title="Rearrange the picture with the chosen layout"),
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
            view,
            html.Div(id=ids.LEGEND, className="legend-row"),
            html.Div(id=ids.NETWORK_INFO, className="param-help"),
        ]),
        _group("Simulation playback", [playback]),
        _group("Inspector", [_inspector()]),
    ]
    return panel("Network", body, "bezier2")


def results_panel() -> dbc.Card:
    tabs = dbc.Tabs([
        dbc.Tab([
            dbc.Switch(id=ids.SHOW_AGENTS, value=True, label="Show individual agents (up to 150)", className="mt-2"),
            dcc.Graph(id=ids.TRAJECTORIES, figure=empty_figure("Running…"), config={"displaylogo": False},
                      className="result-graph"),
        ], label="Opinions over time", tab_id="trajectories"),
        dbc.Tab([
            html.P("Where the opinions of non-stubborn agents concentrate over time (darker = more "
                   "agents). Splitting bands reveal polarisation (two groups) or fragmentation "
                   "(several).", className="param-help mt-2"),
            dcc.Graph(id=ids.DISTRIBUTION, config={"displaylogo": False}, className="result-graph"),
        ], label="Distribution", tab_id="distribution"),
        dbc.Tab(html.Div(id=ids.METRICS, className="mt-2"), label="Metrics", tab_id="metrics"),
        dbc.Tab(html.Div(id=ids.THEORY, className="mt-2"), label="Theory", tab_id="theory"),
        dbc.Tab(html.Div([
            html.P("Download the simulated trajectories of the last run as a CSV table. To save "
                   "the configuration itself, use Save file at the top of the Scenario panel.",
                   className="param-help"),
            dbc.Button([icon("table", "me-1"), "Trajectories (CSV)"], id=ids.DOWNLOAD_HISTORY,
                       size="sm", color="primary", outline=True),
            dcc.Download(id=ids.HISTORY_FILE),
        ], className="mt-3"), label="Export", tab_id="export"),
    ], id=ids.RESULT_TABS, active_tab="trajectories")
    body = [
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
