"""Running simulations and rendering their results."""

from __future__ import annotations

import json
import time
from typing import Any

import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
from dash import ALL, Input, Output, Patch, State, callback, ctx, dcc, html, no_update
from dash.exceptions import PreventUpdate

from ....core.metrics import ALL_UPDATING, METRICS, summarize
from ....core.models import MODELS
from ....core.roles import ROLES, STUBBORN
from ....core.scenario import Scenario
from ....core.simulation import simulate
from ....core.theory import TheoryReport, analyze
from ... import cyto, figures
from ...components.common import format_number, stat_tile
from ...state import RESULTS, CachedRun
from . import ids
from .scenario_callbacks import GENERATOR_STATE, explicit_scenario

INTEGER_METRICS = {"consensus_time", "learning_time", "clusters"}
EMPTY_MESSAGE = "Run a simulation to see results."
# Components created inside the Theory tab by ``show_theory`` (not part of the static layout).
THEORY_VIEW = ids.THEORY_VIEW
THEORY_GRAPH = ids.THEORY_GRAPH

# Everything that defines the scenario on screen: model controls, generator controls, canvas.
SCENARIO_STATE = dict(
    model=State(ids.MODEL, "value"),
    model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    model_values=State({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    steps=State(ids.STEPS, "value"),
    elements=State(ids.GRAPH, "elements"),
    source=State(ids.NETWORK_SOURCE, "data"),
    **GENERATOR_STATE,
)


def _alert(text: Any, color: str = "danger") -> dbc.Alert:
    return dbc.Alert(text, color=color, className="small")


def scenario_on_screen(controls: dict[str, Any]) -> tuple[Scenario, list[str], dict[str, list[float]]]:
    """The scenario shown in the editor: the panel settings plus the network on the canvas.

    Returns the scenario, the node ids in agent order and the node positions (keyed by
    agent index as a string, the format of a saved scenario file). Raises ``ValueError``
    if the canvas is empty.
    """
    elements = controls.get("elements") or []
    scenario, node_ids = explicit_scenario(controls, elements)
    positions = {str(i): list(p) for i, p in cyto.positions_of(elements).items()}
    return scenario, node_ids, positions


@callback(
    output=dict(
        result=Output(ids.RESULT, "data"),
        status=Output(ids.STATUS, "children", allow_duplicate=True),
        session=Output(ids.SESSION, "data"),
    ),
    inputs=dict(
        run=Input(ids.RUN, "n_clicks"),
        version=Input(ids.VERSION, "data"),
        model_values=Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
        steps=Input(ids.STEPS, "value"),
    ),
    state=dict(
        auto=State(ids.AUTO_RUN, "value"),
        current=State(ids.RESULT, "data"),
        model=State(ids.MODEL, "value"),
        model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
        elements=State(ids.GRAPH, "elements"),
        source=State(ids.NETWORK_SOURCE, "data"),
        preset=State(ids.PRESET, "value"),
        **GENERATOR_STATE,
    ),
    prevent_initial_call=True,
)
def run_simulation(**kw):
    """Simulate exactly the network shown in the editor.

    Results never silently outlive the scenario they belong to: a failed run or an empty
    network clears them, and with automatic re-runs off an edit marks them as out of date.
    """
    triggered = {t["prop_id"] for t in ctx.triggered}
    explicit = f"{ids.RUN}.n_clicks" in triggered
    network_changed = explicit or f"{ids.VERSION}.data" in triggered
    if not kw["elements"]:
        if not network_changed:  # the canvas has not been drawn yet
            raise PreventUpdate
        return dict(result=None, session=no_update, status=_alert(
            "The network is empty: add at least one agent. The previous results were cleared."))
    if not explicit and not kw["auto"]:
        if RESULTS.get(kw["current"]) is None:
            raise PreventUpdate
        return dict(result=no_update, session=no_update, status=_alert(
            "The scenario has changed since these results were computed: press Run simulation "
            "to update them.", "warning"))
    try:
        scenario, node_ids, positions = scenario_on_screen(kw)
        started = time.perf_counter()
        result = simulate(scenario)
        elapsed = time.perf_counter() - started
    except ValueError as error:
        return dict(result=None, session=no_update, status=_alert(
            [html.Strong("This run failed: "), str(error), " The previous results were cleared."]))
    key = RESULTS.put(CachedRun(result, node_ids))
    session = {"scenario": scenario.to_dict(), "positions": positions, "elapsed": elapsed,
               "network_edited": bool((kw.get("source") or {}).get("edited", True)),
               # checked against the scenario again on restore (see _session_payload)
               "preset": kw.get("preset")}
    return dict(result=key, status=None, session=session)


def _missing() -> html.Div:
    return html.Div(EMPTY_MESSAGE, className="text-muted small p-3")


@callback(Output(ids.RESULT_HEADER, "children"), Input(ids.RESULT, "data"), State(ids.SESSION, "data"))
def describe_result(result, session):
    run = RESULTS.get(result)
    if run is None:
        if RESULTS.expired(result):
            return html.Div("This result is no longer in memory (only the most recent runs are "
                            "kept). Press Run to compute it again.", className="text-muted small p-3")
        return _missing()
    r = run.result
    chips = [MODELS.get(r.scenario.model).name, f"{r.population.n_agents} agents",
             f"{len(r.population.network.edges)} ties", f"{r.scenario.steps} steps",
             f"seed {r.scenario.seed}"]
    if session and "elapsed" in session:
        chips.append(f"computed in {session['elapsed']:.2f}s")
    return [dbc.Badge(c, color="light", text_color="dark", className="me-1") for c in chips]


def _frame_time(run: CachedRun, frame) -> float:
    times = run.result.times
    return float(times[min(int(frame or 0), len(times) - 1)])


@callback(
    Output(ids.TRAJECTORIES, "figure"),
    Input(ids.RESULT, "data"),
    Input(ids.SHOW_AGENTS, "value"),
    State(ids.FRAME, "value"),
)
def plot_trajectories(result, show_agents, frame):
    run = RESULTS.get(result)
    if run is None:
        return figures.empty_figure(EMPTY_MESSAGE)
    return figures.trajectories(run.result, show_agents, _frame_time(run, frame), run.node_ids)


@callback(Output(ids.SHOW_AGENTS, "label"), Input(ids.RESULT, "data"))
def label_agent_switch(result):
    """State the cap on individual lines in the switch label itself."""
    run = RESULTS.get(result)
    n = run.result.population.n_agents if run else 0
    if n > figures.MAX_AGENT_LINES:
        return f"Show individual agents (random sample of {figures.MAX_AGENT_LINES} of {n})"
    return f"Show individual agents (up to {figures.MAX_AGENT_LINES})"


@callback(
    Output(ids.TRAJECTORIES, "figure", allow_duplicate=True),
    Input(ids.FRAME, "value"),
    State(ids.RESULT, "data"),
    prevent_initial_call=True,
)
def move_time_marker(frame, result):
    """Move the vertical time marker without redrawing the trajectories."""
    run = RESULTS.get(result)
    if run is None:
        raise PreventUpdate
    t = _frame_time(run, frame)
    patch = Patch()
    patch["layout"]["shapes"][0]["x0"] = t
    patch["layout"]["shapes"][0]["x1"] = t
    return patch


@callback(Output(ids.DISTRIBUTION, "figure"), Input(ids.RESULT, "data"))
def plot_distribution(result):
    run = RESULTS.get(result)
    return figures.distribution(run.result) if run else figures.empty_figure(EMPTY_MESSAGE)


@callback(Output(ids.METRICS, "children"), Input(ids.RESULT, "data"))
def show_metrics(result):
    run = RESULTS.get(result)
    if run is None:
        return _missing()
    r = run.result
    overall = summarize(r, ALL_UPDATING)
    metrics = [METRICS.get(k) for k in overall]
    tiles = [stat_tile(m.label, format_number(overall[m.key], m.key in INTEGER_METRICS), m.description)
             for m in metrics]
    groups = [g for g in r.population.groups() if g != STUBBORN]
    per_group = {g: summarize(r, g) for g in groups}
    header = html.Thead(html.Tr([html.Th("Metric")] + [html.Th(ROLES[g].label) for g in groups]))
    rows = html.Tbody([
        html.Tr([html.Td(m.label)] + [
            html.Td(format_number(per_group[g][m.key], m.key in INTEGER_METRICS)) for g in groups
        ]) for m in metrics
    ])
    return [
        html.P("Computed over all non-stubborn agents. “—” means the condition never held "
               "until the end of the run.", className="param-help"),
        html.Div(tiles, className="stat-grid"),
        html.H3("By role", className="section-title small-title"),
        dbc.Table([header, rows], size="sm", hover=True, className="metrics-table"),
    ]


REGIMES = {
    "steady_state": ("Bounded beliefs", "secondary"),
    "learning": ("Everyone learns the truth", "success"),
    "mislearning": ("Society learns a wrong state", "danger"),
    "boundary": ("Boundary case: no clear prediction", "warning"),
}


def theory_tiles(report: TheoryReport) -> list[html.Div]:
    """Summary tiles of a TheoryReport; which ones depend on the regime."""
    tiles = []
    if report.regime == "steady_state":
        error = np.abs(report.predicted_belief - report.empirical_belief)
        tiles.append(stat_tile(
            "Mean |predicted − simulated| μ(θ*) (from average log-ratios)",
            format_number(float(np.mean(error))),
            "Average gap over the non-stubborn agents between the predicted belief and the belief "
            "computed from the time-averaged simulated log-ratios."))
        tiles.append(stat_tile(
            "Belief fluctuation", format_number(float(np.max(report.belief_std))),
            "Largest standard deviation of an agent's μ(θ*) over the averaging window (mean "
            f"{float(np.mean(report.belief_std)):.3f}): beliefs keep moving around the prediction."))
    if report.spectral_radius is not None:
        tiles.append(stat_tile(
            "Spectral radius ρ(A_UU)", format_number(report.spectral_radius),
            "Below 1: every agent hears a stubborn agent, directly or indirectly; beliefs "
            "fluctuate around a steady state."))
    for k, d in report.drift.items():
        decides = k == report.worst_state
        tiles.append(stat_tile(
            f"Learning rate {figures.rate_name(k)} against {figures.state_name(k)}"
            + (" (decides the outcome)" if decides else ""),
            f"{d:+.4f}",
            "Positive: the truth wins against this state. Negative: it loses."
            + (" The smallest rate decides the regime." if decides else "")))
    k = report.worst_state
    if report.regime in ("learning", "mislearning") and k is not None:
        rates, drift = report.empirical_phi[k], report.drift[k]
        agree = int(np.sum(np.sign(rates) == np.sign(drift)))
        tiles.append(stat_tile(
            f"Agents whose simulated rate has the sign of {figures.rate_name(k)}",
            f"{agree} / {rates.size}",
            "Sign of φᵢ,T / T at the final step compared with the predicted rate."))
    return tiles


@callback(Output(ids.THEORY, "children"), Input(ids.RESULT, "data"))
def show_theory(result):
    run = RESULTS.get(result)
    if run is None:
        return _missing()
    report = analyze(run.result)
    if not report.applicable:
        return dbc.Alert([html.Strong("No prediction for this run. "), report.message],
                         color="light", className="small")
    title, color = REGIMES[report.regime]
    if report.regime == "mislearning" and report.worst_state is not None:
        title += f" ({figures.state_name(report.worst_state)})"
    views = figures.theory_views(report)
    selector = (html.Div([
        html.Span("Plot: ", className="param-label me-2"),
        dbc.RadioItems(id=THEORY_VIEW, options=views, value=views[0]["value"], inline=True,
                       className="small d-inline-block"),
    ], className="mt-2") if len(views) > 1 else None)
    return [
        dbc.Badge(title, color=color, className="mb-2 regime-badge"),
        html.P(report.message, className="param-help"),
        html.Div(theory_tiles(report), className="stat-grid"),
        selector,
        dcc.Graph(id=THEORY_GRAPH,
                  figure=figures.theory_comparison(report, run.result.roles, run.node_ids, views[0]["value"]),
                  config={"displaylogo": False}, className="result-graph"),
    ]


@callback(
    Output(THEORY_GRAPH, "figure"),
    Input(THEORY_VIEW, "value"),
    State(ids.RESULT, "data"),
    prevent_initial_call=True,
)
def switch_theory_view(view, result):
    run = RESULTS.get(result)
    if run is None:
        raise PreventUpdate
    report = analyze(run.result)
    if not report.applicable:
        raise PreventUpdate
    return figures.theory_comparison(report, run.result.roles, run.node_ids, view)


@callback(
    output=dict(file=Output(ids.SCENARIO_FILE, "data"),
                status=Output(ids.STATUS, "children", allow_duplicate=True)),
    inputs=dict(clicks=Input(ids.DOWNLOAD_SCENARIO, "n_clicks")),
    state=SCENARIO_STATE,
    prevent_initial_call=True,
)
def download_scenario(clicks, **kw):
    """Save the scenario on screen (controls and canvas), whether or not it has been run."""
    try:
        scenario, _, positions = scenario_on_screen(kw)
    except ValueError as error:
        return dict(file=no_update, status=_alert(f"Nothing to save: {error}"))
    # network_edited lets a reopened file keep hand edits when settings change (see edit_network).
    payload = {"scenario": scenario.to_dict(), "positions": positions,
               "network_edited": bool((kw.get("source") or {}).get("edited", True))}
    return dict(file=dict(content=json.dumps(payload, indent=2), filename="scenario.json"),
                status=no_update)


@callback(
    Output(ids.HISTORY_FILE, "data"),
    Input(ids.DOWNLOAD_HISTORY, "n_clicks"),
    State(ids.RESULT, "data"),
    prevent_initial_call=True,
)
def download_history(_, result):
    run = RESULTS.get(result)
    if run is None:
        raise PreventUpdate
    r = run.result
    frames, n = r.observable.shape
    table = pd.DataFrame({
        "time": np.repeat(r.times, n),
        "agent": np.tile(run.node_ids, frames),
        "role": np.tile(r.roles, frames),
        "value": r.observable.ravel(),
    })
    if r.model.observable_kind == "belief":
        beliefs = np.exp(r.states).reshape(frames * n, -1)
        for k in range(beliefs.shape[1]):
            table[f"belief_state_{k}"] = beliefs[:, k]
    return dcc.send_data_frame(table.to_csv, "trajectories.csv", index=False)
