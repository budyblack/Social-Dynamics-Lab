"""Sweep: how a summary metric responds to one or two parameters, across seeds."""

from __future__ import annotations

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import Input, Output, State, callback, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ...core.metrics import ALL_UPDATING, METRICS, metrics_for
from ...core.models import MODELS
from ...core.network import TOPOLOGIES
from ...core.parameters import Parameter, resolve
from ...core.population import role_counts
from ...core.presets import PRESETS
from ...core.roles import INFORMED, MISINFORMED, REGULAR, STUBBORN
from ...core.scenario import Scenario
from ...core.sweep import MAX_RUNS, SweepAxis, run_sweep, snap, sweepable_parameters
from .. import figures
from ..components.common import icon, panel
from ..state import SESSION_STORE

PRACTICAL_RANGES = {"scenario.n_agents": (10, 100), "scenario.steps": (50, 1000),
                    "scenario.self_weight": (0.0, 3.0)}
AXES = (1, 2)
# Model parameters that only act on agents of one role (flat if the role is absent).
ROLE_PARAMETERS = {"stubborn_opinion": STUBBORN, "conviction": STUBBORN,
                   "p_informed": INFORMED, "p_misinformed": MISINFORMED}
SECONDARY_MODEL_PARAMETERS = ("n_states", "n_signals")

CAPTION = (
    "Each point is the mean over the runs at that setting; in line charts the shaded band is "
    "±1 standard deviation. Every point uses the seeds 0 … S−1 (S = seeds per point; the base "
    "scenario's own seed is not used), so points differ only in the swept parameters. "
    "Time to consensus and time to learn are averaged over the runs that reached the threshold only: "
    "the hover says in how many runs that happened, and hollow line markers (white dots in "
    "heatmaps) flag points where not every run did. The CSV has one row per run and group, with "
    "the number of valid runs at its point (runs_valid) and, for time metrics, how many of them "
    "reached the threshold (<metric>_runs_reached)."
)


def _axis_controls(axis: int) -> html.Div:
    def number(name: str, label: str, **kwargs) -> dbc.Col:
        return dbc.Col([dbc.Label(label, className="param-label"),
                        dbc.Input(id=f"sw-{name}-{axis}", type="number", size="sm", **kwargs)], xs=4)
    return html.Div([
        dbc.Label(f"Parameter {axis}", className="param-label"),
        dbc.Select(id=f"sw-param-{axis}", size="sm"),
        dbc.Row([number("lo", "From"), number("hi", "To"),
                 number("pts", "Points", min=2, max=50, step=1, value=8)], className="g-2 mt-1"),
    ], className="param-control")


def layout() -> html.Div:
    setup = [
        dbc.Label("Base scenario", className="param-label"),
        dbc.RadioItems(id="sw-source", value="playground", options=[
            {"label": "My last playground run", "value": "playground"},
            {"label": "A guided example", "value": "preset"},
        ]),
        html.Div(dbc.Select(id="sw-preset", size="sm", value=PRESETS.keys()[0],
                            options=[{"label": p.title, "value": p.key} for p in PRESETS]),
                 id="sw-preset-wrap", className="mt-2"),
        html.Div(dbc.Switch(id="sw-fixed", value=False,
                            label="Keep my edited network fixed (only model settings and the number "
                                  "of steps can vary)"),
                 id="sw-fixed-wrap", className="mt-2"),
        html.Div(id="sw-base-summary", className="param-help mb-3"),
        _axis_controls(1),
        dbc.Switch(id="sw-two", value=False, label="Vary a second parameter (heatmap)"),
        html.Div(_axis_controls(2), id="sw-axis-2-wrap", hidden=True),
        dbc.Row([
            dbc.Col([dbc.Label("Seeds per point", className="param-label"),
                     dbc.Input(id="sw-seeds", type="number", min=1, max=50, step=1, value=5, size="sm")]),
            dbc.Col([dbc.Label("Metric", className="param-label"), dbc.Select(id="sw-metric", size="sm")]),
        ], className="g-2 mt-2"),
        dbc.Label("Agent groups", className="param-label mt-2"),
        dbc.Checklist(id="sw-groups", inline=True),
        html.Div(id="sw-estimate", className="param-help mt-2"),
        dbc.Button([icon("play-fill", "me-1"), "Run sweep"], id="sw-run", color="primary",
                   className="w-100 mt-2"),
    ]
    results = [
        html.Div(id="sw-status"),
        dcc.Loading(dcc.Graph(id="sw-figure", figure=figures.empty_figure("Configure and run a sweep."),
                              config={"displaylogo": False}, className="result-graph"), type="dot"),
        html.P(CAPTION, className="param-help"),
        dbc.Button([icon("download", "me-1"), "Download results (CSV)"], id="sw-download-btn",
                   size="sm", color="primary", outline=True),
        dcc.Download(id="sw-download"),
    ]
    return html.Div([
        dcc.Store(id="sw-base"), dcc.Store(id="sw-data"),
        html.H1("Parameter sweep", className="page-title"),
        html.P("Re-run a scenario many times while changing one or two parameters, to see how "
               "outcomes depend on them rather than on one lucky run.", className="lead"),
        dbc.Row([
            dbc.Col(panel("Set-up", setup, "sliders"), lg=4),
            dbc.Col(panel("Results", results, "graph-up"), lg=8),
        ], className="g-3"),
    ])


# --------------------------------------------------------------------------- helpers


def encode_table(table: pd.DataFrame) -> dict:
    """Lossless JSON-safe form of a sweep table (no float rounding, no date guessing)."""
    clean = table.astype(object).where(table.notna(), None)
    return {"columns": list(table.columns), "dtypes": {c: str(t) for c, t in table.dtypes.items()},
            "data": clean.to_numpy().tolist()}


def decode_table(data: dict) -> pd.DataFrame:
    table = pd.DataFrame(data["data"], columns=data["columns"])
    for column, dtype in data["dtypes"].items():
        table[column] = table[column].astype(float) if dtype.startswith("float") else table[column].astype(dtype)
    return table


def present_roles(scenario: Scenario) -> set[str]:
    """Roles with at least one agent in the base scenario."""
    model = MODELS.get(scenario.model)
    if scenario.is_explicit:
        return set(scenario.roles or [REGULAR] * scenario.network.n_agents)
    try:
        counts = role_counts(scenario.n_agents, scenario.composition, model.roles)
    except ValueError:
        return {REGULAR}
    roles = {r for r, c in counts.items() if c > 0}
    return roles | ({REGULAR} if sum(counts.values()) < scenario.n_agents else set())


def possible_roles(scenario: Scenario, paths: list[str]) -> list[str]:
    """Roles that can have agents somewhere in the sweep, in the model's order."""
    model = MODELS.get(scenario.model)
    possible = present_roles(scenario)
    swept = {p.partition(".")[2] for p in paths if p.startswith("composition.")}
    possible |= swept
    if swept or "scenario.n_agents" in paths:
        possible.add(REGULAR)
    return [r for r in model.roles if r in possible]


def default_axes(scenario: Scenario, options: dict[str, Parameter]) -> list[str]:
    """Sweepable paths ordered by how likely they are to change the outcome of this base.

    Model parameters acting on everybody first, then parameters of roles that are present,
    then role shares, self-confidence, topology settings, population size and run length.
    Parameters of absent roles (flat lines) come last.
    """
    present = present_roles(scenario)

    def rank(path: str) -> int:
        section, _, key = path.partition(".")
        if section == "model_params":
            role = ROLE_PARAMETERS.get(key)
            if role is None:
                return 1 if key in SECONDARY_MODEL_PARAMETERS else 0
            return 2 if role in present else 9
        if section == "composition":
            return 3 if key in present else 4
        return {"scenario.self_weight": 5, "scenario.n_agents": 7, "scenario.steps": 8}.get(
            path, 6 if section == "topology_params" else 8)

    return sorted(options, key=rank)


def practical_range(path: str, parameter: Parameter, scenario: Scenario) -> tuple[float, float]:
    """Default From/To: the parameter range, narrowed where most of it is invalid or uninformative."""
    if path in PRACTICAL_RANGES:
        return PRACTICAL_RANGES[path]
    if path.startswith("composition."):  # beyond one half the role dominates (and at 1 nobody else is left)
        return 0.0, 0.5
    if path == "model_params.conviction":
        model = MODELS.get(scenario.model)
        d = resolve(model.parameters, scenario.model_params)["n_states"]
        low = snap(1 / d, parameter)
        if low * d <= 1 + 1e-9:  # conviction must exceed 1/d
            low = snap(low + parameter.step, parameter)
        return low, parameter.maximum
    return parameter.minimum, parameter.maximum


def _ordered_groups(groups: list[str] | None, scenario_model: str) -> list[str]:
    order = [ALL_UPDATING, *MODELS.get(scenario_model).roles]
    chosen = set(groups or [ALL_UPDATING])
    return [g for g in order if g in chosen]


# --------------------------------------------------------------------------- callbacks


def _base_scenario(source: str, preset: str, fixed: bool, session: dict | None) -> tuple[Scenario, str]:
    if source == "playground" and session:
        scenario = Scenario.from_dict(session["scenario"])
        if fixed:
            return scenario, "Your last playground run, with its edited network kept fixed."
        return (scenario.replace(network=None, roles=None, initial_opinions={}, agent_params={},
                                 tie_params={}),
                "Your last playground run. Networks are re-generated from its topology for every run.")
    note = "" if source == "preset" else "No playground run yet; using a guided example. "
    chosen = PRESETS.get(preset)
    return chosen.scenario, f"{note}{chosen.title}."


@callback(
    Output("sw-base", "data"),
    Output("sw-base-summary", "children"),
    Output("sw-preset-wrap", "hidden"),
    Output("sw-fixed-wrap", "hidden"),
    [Output(f"sw-param-{a}", "options") for a in AXES],
    [Output(f"sw-param-{a}", "value") for a in AXES],
    Output("sw-metric", "options"),
    Output("sw-metric", "value"),
    Input("sw-source", "value"),
    Input("sw-preset", "value"),
    Input("sw-fixed", "value"),
    State(SESSION_STORE, "data"),
)
def choose_base(source, preset, fixed, session):
    scenario, note = _base_scenario(source, preset, fixed, session)
    model = MODELS.get(scenario.model)
    network = ("your edited network" if scenario.is_explicit
               else f"a {TOPOLOGIES.get(scenario.topology).label} network")
    summary = [html.Strong(model.name), f" on {network}. {note}"]
    parameters = sweepable_parameters(scenario)
    options = [{"label": p.label, "value": path} for path, p in parameters.items()]
    ranked = default_axes(scenario, parameters)
    metrics = [{"label": m.label, "value": m.key} for m in metrics_for(model.observable_kind)]
    return (scenario.to_dict(), summary, source != "preset", source != "playground" or not session,
            options, options, ranked[0], ranked[min(1, len(ranked) - 1)],
            metrics, metrics[0]["value"])


@callback(
    Output("sw-groups", "options"),
    Output("sw-groups", "value"),
    Input("sw-base", "data"),
    Input("sw-param-1", "value"),
    Input("sw-param-2", "value"),
    Input("sw-two", "value"),
    State("sw-groups", "value"),
)
def choose_groups(base, path_1, path_2, two, selected):
    """Offer only the groups that can have agents in this sweep."""
    if not base:
        raise PreventUpdate
    scenario = Scenario.from_dict(base)
    roles = [r for r in possible_roles(scenario, [path_1] + ([path_2] if two else [])) if r != STUBBORN]
    options = [{"label": "All non-stubborn", "value": ALL_UPDATING}] + [
        {"label": figures.group_label(r), "value": r} for r in roles]
    available = {o["value"] for o in options}
    value = [g for g in (selected or []) if g in available] or [ALL_UPDATING]
    return options, value


for _axis in AXES:
    @callback(
        Output(f"sw-lo-{_axis}", "value"),
        Output(f"sw-hi-{_axis}", "value"),
        Output(f"sw-lo-{_axis}", "step"),
        Output(f"sw-hi-{_axis}", "step"),
        Input(f"sw-param-{_axis}", "value"),
        State("sw-base", "data"),
    )
    def default_range(path, base):
        if not path or not base:
            raise PreventUpdate
        scenario = Scenario.from_dict(base)
        param = sweepable_parameters(scenario)[path]
        low, high = practical_range(path, param, scenario)
        return low, high, param.step, param.step


@callback(Output("sw-axis-2-wrap", "hidden"), Input("sw-two", "value"))
def toggle_second_axis(two):
    return not two


def _axes(scenario: Scenario, two: bool, paths, bounds) -> list[SweepAxis]:
    options = sweepable_parameters(scenario)
    used = AXES if two else AXES[:1]
    axes = []
    for a in used:
        low, high, points = bounds[3 * (a - 1): 3 * a]
        if paths[a - 1] not in options or None in (low, high, points):
            raise ValueError(f"Parameter {a}: choose a parameter and enter a valid range "
                             "(from, to, and a number of points within the allowed limits).")
        axes.append(SweepAxis.linspace(paths[a - 1], options[paths[a - 1]], low, high, int(points)))
    return axes


@callback(
    Output("sw-estimate", "children"),
    Input("sw-two", "value"), Input("sw-seeds", "value"),
    [Input(f"sw-param-{a}", "value") for a in AXES],
    [Input(f"sw-{field}-{a}", "value") for a in AXES for field in ("lo", "hi", "pts")],
    State("sw-base", "data"),
)
def estimate(two, seeds, *args):
    """Number of simulations, from the axis values that will actually be simulated."""
    *axis_values, base = args
    paths, bounds = axis_values[: len(AXES)], axis_values[len(AXES):]
    if not base:
        raise PreventUpdate
    try:
        axes = _axes(Scenario.from_dict(base), two, paths, bounds)
    except (ValueError, TypeError) as error:
        return str(error)
    sizes = [len(a.values) for a in axes]
    seeds = max(1, int(seeds or 1))
    total = int(np.prod(sizes)) * seeds
    parts = [f"{n} values of {a.parameter.label.lower()}" for n, a in zip(sizes, axes)]
    requested = [int(bounds[3 * i + 2] or 0) for i in range(len(axes))]
    snapped = any(n < r for n, r in zip(sizes, requested))
    text = f"This sweep runs {' × '.join(parts)} × {seeds} seeds = {total} simulations"
    text += " (fewer points than requested: values are snapped to the parameter's step)." if snapped else "."
    if total > MAX_RUNS:
        text += f" This is above the limit of {MAX_RUNS}."
    return text


def _failure_message(table: pd.DataFrame, paths: list[str]) -> dbc.Alert | None:
    """Count invalid simulations once per run (not once per agent group) and show their errors."""
    if "error" not in table:
        return None
    failed = table[table["error"].fillna("") != ""].drop_duplicates(subset=[*paths, "seed"])
    if failed.empty:
        return None
    runs = len(table.drop_duplicates(subset=[*paths, "seed"]))
    reasons = failed["error"].value_counts()
    items = [html.Li(f"{reason} ({count} run{'s' if count > 1 else ''})") for reason, count in reasons.items()]
    return dbc.Alert([f"{len(failed)} of {runs} simulations were invalid and are left out:",
                      html.Ul(items, className="mb-0")], color="warning", className="small")


@callback(
    Output("sw-data", "data"),
    Output("sw-status", "children"),
    Input("sw-run", "n_clicks"),
    State("sw-base", "data"),
    State("sw-two", "value"),
    State("sw-seeds", "value"),
    [State(f"sw-param-{a}", "value") for a in AXES],
    [State(f"sw-{field}-{a}", "value") for a in AXES for field in ("lo", "hi", "pts")],
    prevent_initial_call=True,
)
def execute(_, base, two, seeds, *axis_values):
    paths, bounds = axis_values[: len(AXES)], axis_values[len(AXES):]
    scenario = Scenario.from_dict(base)
    if two and paths[0] == paths[1]:
        return no_update, dbc.Alert("Choose two different parameters.", color="warning", className="small")
    try:
        axes = _axes(scenario, two, paths, bounds)
        groups = [ALL_UPDATING] + [r for r in MODELS.get(scenario.model).roles if r != STUBBORN]
        table = run_sweep(scenario, axes, range(int(seeds or 1)), groups)
    except (ValueError, TypeError) as error:
        return no_update, dbc.Alert(str(error), color="danger", className="small")
    meta = {"paths": [a.path for a in axes], "labels": [a.parameter.label for a in axes]}
    return {"table": encode_table(table), **meta}, _failure_message(table, meta["paths"])


@callback(
    Output("sw-figure", "figure"),
    Input("sw-data", "data"),
    Input("sw-metric", "value"),
    Input("sw-groups", "value"),
    State("sw-base", "data"),
)
def plot(data, metric, groups, base):
    if not data or not metric:
        return figures.empty_figure("Configure and run a sweep.")
    table = decode_table(data["table"])
    label = METRICS.get(metric).label
    if metric not in table:
        return figures.empty_figure(f"{label} is not available for this sweep.")
    groups = _ordered_groups(groups, Scenario.from_dict(base).model if base else "degroot")
    shown = figures.valid_runs(table)
    shown = shown[shown["group"].isin(groups)]
    if shown.empty:
        return figures.empty_figure("No valid run has agents in the selected groups.")
    if shown[metric].notna().sum() == 0:
        what = "was never reached" if metric in figures.TIME_METRICS else "has no value"
        return figures.empty_figure(f"{label} {what} in any run of this sweep.")
    if len(data["paths"]) == 1:
        return figures.sweep_line(table, data["paths"][0], data["labels"][0], metric, groups)
    return figures.sweep_heatmap(table, data["paths"], data["labels"], metric, groups)


def table_for_download(table: pd.DataFrame, paths: list[str]) -> pd.DataFrame:
    """Per-run table plus the counts behind every average shown in the charts."""
    table = table.copy()
    key = [table[c] for c in [*paths, "group"]]
    valid = table["error"].fillna("") == "" if "error" in table else pd.Series(True, index=table.index)
    table["runs_valid"] = valid.groupby(key).transform("sum").astype(int)
    for metric in sorted(figures.TIME_METRICS & set(table.columns)):
        table[f"{metric}_runs_reached"] = table[metric].notna().groupby(key).transform("sum").astype(int)
    return table


@callback(
    Output("sw-download", "data"),
    Input("sw-download-btn", "n_clicks"),
    State("sw-data", "data"),
    prevent_initial_call=True,
)
def download(_, data):
    if not data:
        raise PreventUpdate
    table = table_for_download(decode_table(data["table"]), data["paths"])
    return dcc.send_data_frame(table.to_csv, "sweep.csv", index=False)
