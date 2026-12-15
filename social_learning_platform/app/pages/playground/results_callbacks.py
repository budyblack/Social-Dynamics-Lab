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

from ....core.ensemble import BANDS, DEFAULT_BAND, Ensemble, run_ensemble, seed_range, spread
from ....core.metrics import ALL_UPDATING, Metric, metrics_of, summarize
from ....core.models import MODELS
from ....core.models.shared_interpretations import SharedInterpretationLearning
from ....core.models.social_learning import state_label
from ....core.roles import ROLES, STUBBORN
from ....core.scenario import Scenario
from ....core.simulation import SimulationResult, effective_networks, without_unused_ties
from ....core.theory import TheoryReport, analyze
from ... import cyto, figures
from ...components.common import format_number, stat_tile
from ...state import RESULTS, CachedRun
from . import ids
from .scenario_callbacks import GENERATOR_STATE, MODEL_PLANS, PLAN_STATE, explicit_scenario
from .texts import ALL_AGENTS_LABEL

INTEGER_METRICS = {"consensus_time", "learning_time", "clusters"}
EMPTY_MESSAGE = "Run a simulation to see results."
SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
# Components created inside the Theory tab by ``show_theory`` (not part of the static layout).
THEORY_VIEW = ids.THEORY_VIEW
THEORY_GRAPH = ids.THEORY_GRAPH

# Everything that defines the scenario on screen: model controls, generator controls, canvas.
SCENARIO_STATE = dict(
    model=State(ids.MODEL, "value"),
    model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    model_values=State({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    **PLAN_STATE,
    steps=State(ids.STEPS, "value"),
    elements=State(ids.GRAPH, "elements"),
    source=State(ids.NETWORK_SOURCE, "data"),
    **GENERATOR_STATE,
)


# Seeds of the run (Results panel); changing them re-runs like any scenario change.
SEED_INPUTS = dict(
    seed_mode=Input(ids.SEED_MODE, "value"),
    seed_first=Input(ids.SEED_FIRST, "value"),
    seed_last=Input(ids.SEED_LAST, "value"),
)


def _alert(text: Any, color: str = "danger") -> dbc.Alert:
    return dbc.Alert(text, color=color, className="small")


def chosen_seeds(scenario: Scenario, mode: str | None, first: Any, last: Any) -> list[int]:
    """The Simulation seed alone, or the range ``first..last`` (``ValueError`` if invalid)."""
    return seed_range(first, last) if mode == "range" else [int(scenario.seed)]


def state_index(run: CachedRun, state: Any) -> int:
    """Observable index chosen in the state picker; 0 (the default one) if it is not valid."""
    count = len(run.result.model.observable_names())
    return state if isinstance(state, int) and 0 <= state < count else 0


def agent_index(run: CachedRun, agent: str | None) -> int | None:
    """Agent index of the editor node id ``agent``; None for the role averages or an unknown id."""
    if agent in (None, ids.ALL_AGENTS) or agent not in run.node_ids:
        return None
    return run.node_ids.index(agent)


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
        model_plans=Input(MODEL_PLANS, "data"),
        steps=Input(ids.STEPS, "value"),
        **SEED_INPUTS,
    ),
    state=dict(
        auto=State(ids.AUTO_RUN, "value"),
        current=State(ids.RESULT, "data"),
        model=State(ids.MODEL, "value"),
        model_ids=State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
        model_plan_ids=PLAN_STATE["model_plan_ids"],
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
        seeds = chosen_seeds(scenario, kw.get("seed_mode"), kw.get("seed_first"), kw.get("seed_last"))
        started = time.perf_counter()
        ensemble = run_ensemble(scenario, seeds)
        elapsed = time.perf_counter() - started
    except ValueError as error:
        return dict(result=None, session=no_update, status=_alert(
            [html.Strong("This run failed: "), str(error), " The previous results were cleared."]))
    key = RESULTS.put(CachedRun(ensemble, node_ids))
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
             figures.seed_text(run.ensemble.seeds)]
    if session and "elapsed" in session:
        chips.append(f"computed in {session['elapsed']:.2f}s")
    return [dbc.Badge(c, color="light", text_color="dark", className="me-1") for c in chips]


@callback(Output(ids.SEED_RANGE, "hidden"), Input(ids.SEED_MODE, "value"))
def show_seed_range(mode):
    """First/last seed, band and their help line appear only for a range of seeds."""
    return mode != "range"


def _frame_time(run: CachedRun, frame) -> float:
    times = run.result.times
    return float(times[min(int(frame or 0), len(times) - 1)])


@callback(
    Output(ids.TRAJECTORIES, "figure"),
    Input(ids.RESULT, "data"),
    Input(ids.SHOW_AGENTS, "value"),
    Input(ids.AGENT, "value"),
    Input(ids.BAND, "value"),
    Input(ids.STATE, "value"),
    State(ids.FRAME, "value"),
)
def plot_trajectories(result, show_lines, agent, band, state, frame):
    run = RESULTS.get(result)
    if run is None:
        return figures.empty_figure(EMPTY_MESSAGE)
    return figures.ensemble_trajectories(run.ensemble, show_lines, _frame_time(run, frame), run.node_ids,
                                         agent_index(run, agent), band if band in BANDS else DEFAULT_BAND,
                                         state_index(run, state))


@callback(
    Output(ids.STATE, "options"),
    Output(ids.STATE, "value"),
    Output(ids.STATE_WRAP, "hidden"),
    Input(ids.RESULT, "data"),
    State(ids.STATE, "value"),
)
def list_states(result, state):
    """One option per observable of the run's model; shown only when there are several."""
    run = RESULTS.get(result)
    if run is None:
        return [], 0, True
    names = run.result.model.observable_names()
    options = [{"label": f"{name} (true)" if k == 0 else name, "value": k} for k, name in enumerate(names)]
    return options, state_index(run, state), len(names) < 2


def _choice(value: Any, count: int) -> int:
    """Option index from a select value (a string); 0 if it is not valid."""
    try:
        index = int(value)
    except (TypeError, ValueError):
        return 0
    return index if 0 <= index < count else 0


@callback(
    Output(ids.INTERPRETATION_TAB, "tab_style"),
    Output(ids.INTERPRETATION_STATE, "options"),
    Output(ids.INTERPRETATION_STATE, "value"),
    Output(ids.INTERPRETATION_SIGNAL, "options"),
    Output(ids.INTERPRETATION_SIGNAL, "value"),
    Output(ids.RESULT_TABS, "active_tab"),
    Input(ids.RESULT, "data"),
    State(ids.INTERPRETATION_STATE, "value"),
    State(ids.INTERPRETATION_SIGNAL, "value"),
    State(ids.RESULT_TABS, "active_tab"),
)
def list_interpretations(result, state, signal, tab):
    """Show the interpretations tab, with one option per state and signal, for models that have
    interpretations."""
    run = RESULTS.get(result)
    model = run.result.model if run else None
    if not isinstance(model, SharedInterpretationLearning):
        return ({"display": "none"}, [], 0, [], 0,
                "trajectories" if tab == "interpretations" else no_update)
    d, m = model.params["n_states"], model.params["n_signals"]
    states = [{"label": state_label(k), "value": k} for k in range(d)]
    signals = [{"label": f"ω{j + 1} (points at {state_label(j) if j < d else 'no state'})", "value": j}
               for j in range(m)]
    return None, states, _choice(state, d), signals, _choice(signal, m), no_update


@callback(
    Output(ids.INTERPRETATIONS, "figure"),
    Input(ids.RESULT, "data"),
    Input(ids.INTERPRETATION_STATE, "value"),
    Input(ids.INTERPRETATION_SIGNAL, "value"),
    Input(ids.SHOW_AGENTS, "value"),
    Input(ids.AGENT, "value"),
    Input(ids.BAND, "value"),
    State(ids.FRAME, "value"),
)
def plot_interpretations(result, state, signal, show_lines, agent, band, frame):
    run = RESULTS.get(result)
    model = run.result.model if run else None
    if not isinstance(model, SharedInterpretationLearning):
        return figures.empty_figure(EMPTY_MESSAGE)
    return figures.interpretations(
        run.ensemble, show_lines, _frame_time(run, frame), run.node_ids, agent_index(run, agent),
        band if band in BANDS else DEFAULT_BAND, _choice(state, model.params["n_states"]),
        _choice(signal, model.params["n_signals"]))


@callback(
    Output(ids.SHOW_AGENTS, "label"),
    Output(ids.SHOW_AGENTS, "disabled"),
    Input(ids.RESULT, "data"),
    Input(ids.AGENT, "value"),
)
def label_line_switch(result, agent):
    """What the thin lines are: agents (one seed) or seeds (several); nothing for one agent, one seed."""
    run = RESULTS.get(result)
    if run is None:
        return f"Show individual agents (up to {figures.MAX_AGENT_LINES})", False
    if not run.ensemble.is_single:
        return "Show each seed as a thin line", False
    if agent_index(run, agent) is not None:
        return "Show individual agents (one agent selected)", True
    n = run.result.population.n_agents
    if n > figures.MAX_AGENT_LINES:
        return f"Show individual agents (random sample of {figures.MAX_AGENT_LINES} of {n})", False
    return f"Show individual agents (up to {figures.MAX_AGENT_LINES})", False


@callback(
    Output(ids.AGENT, "options"),
    Output(ids.AGENT, "value"),
    Input(ids.RESULT, "data"),
    State(ids.AGENT, "value"),
)
def list_agents(result, agent):
    """One option per agent of the run, labelled with its editor id; keep the choice if it still exists."""
    options = [{"label": ALL_AGENTS_LABEL, "value": ids.ALL_AGENTS}]
    run = RESULTS.get(result)
    if run is None:
        return options, ids.ALL_AGENTS
    roles = run.result.roles
    options += [{"label": f"Agent {node} ({ROLES[roles[i]].label})", "value": node}
                for i, node in enumerate(run.node_ids)]
    return options, agent if agent in run.node_ids else ids.ALL_AGENTS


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
    return _time_marker(_frame_time(run, frame))


@callback(
    Output(ids.INTERPRETATIONS, "figure", allow_duplicate=True),
    Input(ids.FRAME, "value"),
    State(ids.RESULT, "data"),
    prevent_initial_call=True,
)
def move_interpretation_marker(frame, result):
    """The same time marker on the interpretations plot, when it is drawn."""
    run = RESULTS.get(result)
    if run is None or not isinstance(run.result.model, SharedInterpretationLearning):
        raise PreventUpdate
    return _time_marker(_frame_time(run, frame))


def _time_marker(t: float) -> Patch:
    """Patch moving the time marker (``shapes[0]`` of a trajectory figure) to ``t``."""
    patch = Patch()
    patch["layout"]["shapes"][0]["x0"] = t
    patch["layout"]["shapes"][0]["x1"] = t
    return patch


@callback(Output(ids.DISTRIBUTION, "figure"), Input(ids.RESULT, "data"), Input(ids.STATE, "value"))
def plot_distribution(result, state):
    run = RESULTS.get(result)
    if run is None:
        return figures.empty_figure(EMPTY_MESSAGE)
    return figures.distribution(run.ensemble, index=state_index(run, state))


def _format_mean(value: float, integer: bool) -> str:
    """A mean over seeds: one decimal for count and time metrics, three otherwise."""
    if value != value:  # NaN
        return "—"
    return f"{value:,.1f}" if integer else f"{value:.3f}"


def _seed_summary(values: np.ndarray, metric: Metric, band: str) -> tuple[str, str]:
    """Mean of a metric over seeds, and its band, median and number of runs with a value."""
    if not values.size:  # the group is empty in this network
        return "—", "no agents in this group"
    s = spread(values, band)
    integer = metric.key in INTEGER_METRICS
    count = figures.reached_text(metric.key, int(s.defined), s.runs)
    if not s.defined:
        return "—", count
    detail = (f"{_format_mean(float(s.low), integer)} to {_format_mean(float(s.high), integer)}; median "
              f"{_format_mean(float(s.median), integer)}; {count}")
    return _format_mean(float(s.mean), integer), detail


def _state_note(result: SimulationResult, index: int) -> html.P | None:
    """Which belief the metrics use, when the model has several (learning models)."""
    if len(result.model.observable_names()) < 2:
        return None
    label = result.model.observable_label_of(index)
    return html.P(f"Metrics of the {label[0].lower()}{label[1:]}.", className="param-help fw-semibold")


def ensemble_metrics(ensemble: Ensemble, band: str, index: int = 0) -> list:
    """Metrics of every run on observable ``index``, summarised across seeds."""
    reference = ensemble.reference
    groups = [g for g in reference.population.groups() if g != STUBBORN]
    table = ensemble.metric_table([ALL_UPDATING, *groups], index)
    metrics = metrics_of(reference, index)
    band_label = BANDS[band][0]

    def summary(group: str, metric: Metric) -> tuple[str, str]:
        rows = table.loc[table["group"] == group] if not table.empty else table
        values = rows[metric.key].to_numpy(float) if metric.key in rows else np.array([])
        return _seed_summary(values, metric, band)

    tiles = []
    for m in metrics:
        mean, detail = summary(ALL_UPDATING, m)
        tiles.append(stat_tile(f"{m.label} (mean)", mean, f"{band_label}: {detail}. {m.description}"))
    header = html.Thead(html.Tr([html.Th("Metric")] + [html.Th(ROLES[g].label) for g in groups]))
    rows = []
    for m in metrics:
        cells = []
        for g in groups:
            mean, detail = summary(g, m)
            cells.append(html.Td(mean, title=f"{band_label}: {detail}"))
        rows.append(html.Tr([html.Td(m.label)] + cells))
    return [
        _state_note(reference, index),
        html.P(f"Each metric is computed over all non-stubborn agents in every run, then summarised "
               f"over {figures.seed_text(ensemble.seeds)}: the tile shows the mean over the runs "
               f"where it has a value, and its help the band ({band_label.lower()}) and the median. "
               "“—” means no run has a value.", className="param-help"),
        html.Div(tiles, className="stat-grid"),
        html.H3("By role (mean over seeds; hover for the band)", className="section-title small-title"),
        dbc.Table([header, html.Tbody(rows)], size="sm", hover=True, className="metrics-table"),
    ]


@callback(Output(ids.METRICS, "children"), Input(ids.RESULT, "data"), Input(ids.BAND, "value"),
          Input(ids.STATE, "value"))
def show_metrics(result, band, state):
    run = RESULTS.get(result)
    if run is None:
        return _missing()
    index = state_index(run, state)
    if not run.ensemble.is_single:
        return ensemble_metrics(run.ensemble, band if band in BANDS else DEFAULT_BAND, index)
    r = run.result
    overall = summarize(r, ALL_UPDATING, index)
    metrics = metrics_of(r, index)
    tiles = [stat_tile(m.label, format_number(overall[m.key], m.key in INTEGER_METRICS), m.description)
             for m in metrics]
    groups = [g for g in r.population.groups() if g != STUBBORN]
    per_group = {g: summarize(r, g, index) for g in groups}
    header = html.Thead(html.Tr([html.Th("Metric")] + [html.Th(ROLES[g].label) for g in groups]))
    rows = html.Tbody([
        html.Tr([html.Td(m.label)] + [
            html.Td(format_number(per_group[g][m.key], m.key in INTEGER_METRICS)) for g in groups
        ]) for m in metrics
    ])
    return [
        _state_note(r, index),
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
    for k, d in report.benchmark_drift.items():
        tiles.append(stat_tile(
            f"Rate against {figures.state_name(k)} without sharing interpretations", f"{d:+.4f}",
            "The same rate if every agent kept its initial interpretation (A' = I). A sign "
            "different from the rate with sharing means that sharing changes what is learned."))
    k = report.worst_state
    if report.regime in ("learning", "mislearning") and k is not None:
        rates, drift = report.empirical_phi[k], report.drift[k]
        agree = int(np.sum(np.sign(rates) == np.sign(drift)))
        tiles.append(stat_tile(
            f"Agents whose simulated rate has the sign of {figures.rate_name(k)}",
            f"{agree} / {rates.size}",
            "Sign of φᵢ,T / T at the final step compared with the predicted rate."))
    return tiles


def consensus_table(consensus: np.ndarray) -> list:
    """Consensus interpretation ℓ*(ω|θ): one row per state, one column per signal."""
    states, signals = consensus.shape
    header = html.Thead(html.Tr([html.Th("ℓ*(ω | θ)")]
                                + [html.Th(f"ω{str(j + 1).translate(SUBSCRIPTS)}") for j in range(signals)]))
    rows = html.Tbody([
        html.Tr([html.Td(state_label(k))] + [html.Td(f"{consensus[k, j]:.3f}") for j in range(signals)])
        for k in range(states)
    ])
    return [
        html.H3("Consensus interpretation", className="section-title small-title"),
        html.P("What every agent ends up expecting under each state: the probability of each "
               "signal. Signal ω₁ points at θ*, ω₂ at θ¹, and so on. Signals beyond the d-th point "
               "at no state.", className="param-help"),
        dbc.Table([header, rows], size="sm", hover=True, className="metrics-table"),
    ]


@callback(Output(ids.THEORY, "children"), Input(ids.RESULT, "data"))
def show_theory(result):
    run = RESULTS.get(result)
    if run is None:
        return _missing()
    report = analyze(run.result)
    # Theory compares the prediction with one run; with several seeds, say which one.
    which = (None if run.ensemble.is_single else html.P(
        f"Simulated values below are from one run: seed {run.ensemble.seeds[0]}, the first of the "
        "range.", className="param-help fst-italic"))
    if not report.applicable:
        return [which, dbc.Alert([html.Strong("No prediction for this run. "), report.message],
                                 color="light", className="small")]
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
        which,
        dbc.Badge(title, color=color, className="mb-2 regime-badge"),
        html.P(report.message, className="param-help"),
        html.Div(theory_tiles(report), className="stat-grid"),
        *(consensus_table(report.consensus) if report.consensus is not None else []),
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
    """Save the scenario on screen (controls and canvas), whether or not it has been run.

    Ties no channel uses are left out; ``effective_networks`` lists each channel's network
    (informative, not read back).
    """
    try:
        scenario, _, positions = scenario_on_screen(kw)
        scenario = without_unused_ties(scenario)
        networks = {key: network.to_dict() for key, network in effective_networks(scenario).items()}
    except ValueError as error:
        return dict(file=no_update, status=_alert(f"Nothing to save: {error}"))
    # network_edited lets a reopened file keep hand edits when settings change (see edit_network).
    payload = {"scenario": scenario.to_dict(), "positions": positions,
               "network_edited": bool((kw.get("source") or {}).get("edited", True)),
               "effective_networks": networks}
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
    table = pd.concat([trajectory_table(r, run.node_ids) for r in run.ensemble.runs], ignore_index=True)
    return dcc.send_data_frame(table.to_csv, "trajectories.csv", index=False)


def trajectory_table(r: SimulationResult, node_ids: list[str]) -> pd.DataFrame:
    """One row per stored frame and agent of run ``r``, labelled with its seed."""
    frames, n = r.observable.shape
    table = pd.DataFrame({
        "seed": int(r.scenario.seed),
        "time": np.repeat(r.times, n),
        "agent": np.tile(node_ids, frames),
        "role": np.tile(r.roles, frames),
        "value": r.observable.ravel(),
    })
    for name, series in r.model.export_series(r.states).items():
        table[name] = series.ravel()
    return table
