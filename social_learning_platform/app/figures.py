"""Plotly figure builders. Pure functions: data in, figure out."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots

from ..core.ensemble import BANDS, DEFAULT_BAND, Ensemble, spread
from ..core.metrics import ALL_UPDATING, METRICS
from ..core.roles import ROLES
from ..core.simulation import SimulationResult
from ..core.theory import TheoryReport
from .theme import (
    ACCENT,
    ALL_COLOR,
    BELIEF_SCALE,
    DENSITY_SCALE,
    GRID,
    ROLE_COLORS,
    SURFACE,
    TEXT_MUTED,
    TEXT_PRIMARY,
    color_scale,
)

MAX_AGENT_LINES = 150
# Metrics that are empty (NaN) for a run in which the condition is never reached.
TIME_METRICS = frozenset({"consensus_time", "learning_time"})
ALL_LABEL = "All non-stubborn agents"
_SUPERSCRIPTS = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
_SUBSCRIPTS = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def state_name(k: int) -> str:
    """θᵏ with a superscript index, matching the notation of the Learn pages."""
    return "θ" + str(k).translate(_SUPERSCRIPTS)


def rate_name(k: int) -> str:
    """D_k with a subscript index, as in the Theory messages."""
    return "D" + str(k).translate(_SUBSCRIPTS)


def group_label(group: str) -> str:
    return ALL_LABEL if group == ALL_UPDATING else ROLES[group].label


def group_color(group: str) -> str:
    return ROLE_COLORS.get(group, ALL_COLOR)


def node_colors(values: np.ndarray, kind: str) -> list[str]:
    """Map values in [0, 1] to the model's colour scale."""
    return sample_colorscale(color_scale(kind), np.clip(values, 0, 1).tolist())


def empty_figure(message: str) -> go.Figure:
    """Placeholder with a hidden time marker, so time-marker patches always have a target."""
    fig = go.Figure()
    fig.add_vline(x=0, visible=False)
    fig.add_annotation(text=message, showarrow=False, font=dict(color=TEXT_MUTED, size=13),
                       xref="paper", yref="paper", x=0.5, y=0.5)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig


def _note(fig: go.Figure, text: str) -> None:
    """Small explanatory line at the top of a figure, above the legend."""
    fig.update_layout(title=dict(text=text, font=dict(size=12, color=TEXT_MUTED), yref="container",
                                 y=0.985, yanchor="top"), margin=dict(t=76))


def _rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _ids(node_ids: Sequence[str] | None, n: int) -> list[str]:
    """Editor node ids (what the network canvas, inspector and CSV show), by agent index."""
    return [str(i) for i in range(n)] if node_ids is None else [str(i) for i in node_ids]


def sampled_agents(n_agents: int) -> np.ndarray:
    """Agents drawn as individual lines: all of them, or a fixed random sample of MAX_AGENT_LINES."""
    shown = np.arange(n_agents)
    if shown.size > MAX_AGENT_LINES:
        shown = np.sort(np.random.default_rng(0).choice(shown, MAX_AGENT_LINES, replace=False))
    return shown


def seed_text(seeds: Sequence[int]) -> str:
    """"seed 3" or "seeds 0–9 (10 runs)"."""
    if len(seeds) == 1:
        return f"seed {seeds[0]}"
    return f"seeds {seeds[0]}–{seeds[-1]} ({len(seeds)} runs)"


def _finish_trajectories(fig: go.Figure, current_time: float | None, label: str) -> go.Figure:
    """Time marker (always ``shapes[0]``, moved by patches), axes and hover mode."""
    if current_time is not None:
        fig.add_vline(x=current_time, line=dict(color=TEXT_MUTED, width=1))
    fig.update_layout(hovermode="closest", xaxis_title="Time step", yaxis_title=label)
    fig.update_yaxes(range=[-0.02, 1.02])
    return fig


def trajectories(
    result: SimulationResult,
    show_agents: bool,
    current_time: float | None,
    node_ids: Sequence[str] | None = None,
    index: int = 0,
) -> go.Figure:
    """Each agent's observable ``index`` over time (thin) and the mean of every role (bold)."""
    fig = go.Figure()
    values, times, roles = result.observable_of(index), result.times, result.roles
    names = _ids(node_ids, len(roles))
    groups = result.population.groups()
    if show_agents:
        shown = sampled_agents(len(roles))
        for agent in shown:
            fig.add_trace(go.Scatter(
                x=times, y=values[:, agent], mode="lines", legendgroup=roles[agent], showlegend=False,
                line=dict(width=1, color=_rgba(ROLE_COLORS[roles[agent]], 0.35)),
                hovertemplate=(f"Agent {names[agent]} ({ROLES[roles[agent]].label})"
                               "<br>t=%{x}<br>%{y:.3f}<extra></extra>"),
            ))
        if shown.size < len(roles):
            _note(fig, f"Thin lines: a random sample of {shown.size} of {len(roles)} agents. "
                       "Role means use every agent.")
    for role, members in groups.items():
        fig.add_trace(go.Scatter(
            x=times, y=values[:, members].mean(axis=1), mode="lines", legendgroup=role,
            name=f"{ROLES[role].label} (mean of {members.size})",
            line=dict(width=2.5 if show_agents else 2, color=ROLE_COLORS[role]),
            hovertemplate=f"{ROLES[role].label} mean<br>t=%{{x}}<br>%{{y:.3f}}<extra></extra>",
        ))
    return _finish_trajectories(fig, current_time, result.model.observable_label_of(index))


def interpretations(
    ensemble: Ensemble,
    show_lines: bool,
    current_time: float | None,
    node_ids: Sequence[str] | None,
    agent: int | None,
    band: str,
    state: int,
    signal: int,
) -> go.Figure:
    """ℓ_i,t(ω|θ) over time, drawn as ``ensemble_trajectories``, with the data fᵢ(ω) dashed.

    The data line of a role is the mean of fᵢ(ω) over its agents that receive signals (and
    over seeds); with ``agent`` it is that agent's own.
    """
    model = ensemble.reference.model
    fig = ensemble_trajectories(ensemble, show_lines, current_time, node_ids, agent, band,
                                model.interpretation_index(state, signal))
    data = np.mean([run.model.data_probability(signal) for run in ensemble.runs], axis=0)
    roles = ensemble.roles
    groups = ({roles[agent]: np.array([agent])} if agent is not None
              else ensemble.reference.population.groups())
    for role, members in groups.items():
        values = data[members]
        if np.isfinite(values).any():
            fig.add_hline(y=float(np.nanmean(values)), line=dict(color=ROLE_COLORS[role], dash="dash", width=1.5),
                          annotation_text=f"f(ω{signal + 1}), {ROLES[role].label.lower()}",
                          annotation_position="top left", annotation_font_size=10)
    return fig


def _spread_traces(
    fig: go.Figure,
    times: np.ndarray,
    series: np.ndarray,
    seeds: Sequence[int],
    name: str,
    color: str,
    band: str,
    show_runs: bool,
) -> None:
    """Mean over seeds (bold), quantile band (shaded) and, optionally, each seed (thin).

    ``series`` has shape ``(seeds, frames)``; with one seed only its line is drawn.
    """
    if series.shape[0] == 1:
        fig.add_trace(go.Scatter(
            x=times, y=series[0], mode="lines", name=name, legendgroup=name,
            line=dict(width=2, color=color),
            hovertemplate=f"{name}<br>t=%{{x}}<br>%{{y:.3f}}<extra></extra>"))
        return
    summary = spread(series, band)
    if show_runs:
        for seed, values in zip(seeds, series):
            fig.add_trace(go.Scatter(
                x=times, y=values, mode="lines", legendgroup=name, showlegend=False,
                line=dict(width=1, color=_rgba(color, 0.3)),
                hovertemplate=f"{name}, seed {seed}<br>t=%{{x}}<br>%{{y:.3f}}<extra></extra>"))
    fig.add_trace(go.Scatter(
        x=np.concatenate([times, times[::-1]]), y=np.concatenate([summary.high, summary.low[::-1]]),
        mode="lines", fill="toself", fillcolor=_rgba(color, 0.18), line=dict(width=0),
        hoverinfo="skip", showlegend=False, legendgroup=name))
    fig.add_trace(go.Scatter(
        x=times, y=summary.mean, mode="lines", name=name, legendgroup=name,
        line=dict(width=2.5, color=color),
        customdata=np.column_stack([summary.median, summary.low, summary.high]),
        hovertemplate=(f"{name}<br>t=%{{x}}<br>mean %{{y:.3f}} · median %{{customdata[0]:.3f}}"
                       "<br>band %{customdata[1]:.3f} to %{customdata[2]:.3f}<extra></extra>")))


def ensemble_trajectories(
    ensemble: Ensemble,
    show_lines: bool,
    current_time: float | None,
    node_ids: Sequence[str] | None = None,
    agent: int | None = None,
    band: str = DEFAULT_BAND,
    index: int = 0,
) -> go.Figure:
    """Opinions over time for one or several seeds, for every role or for one agent.

    One seed and no agent: the single-run plot (``trajectories``). Several seeds: each line
    is the mean over seeds, with a shaded quantile band; ``show_lines`` adds one thin line
    per seed. ``agent`` (an agent index) restricts the plot to that agent. ``index`` is the
    observable plotted (learning models: the state whose belief is shown).
    """
    result, seeds = ensemble.reference, ensemble.seeds
    if agent is None and ensemble.is_single:
        return trajectories(result, show_lines, current_time, node_ids, index)
    fig = go.Figure()
    times, roles = ensemble.times, ensemble.roles
    band_label = BANDS[band][0].lower()
    if agent is not None:
        name = f"Agent {_ids(node_ids, len(roles))[agent]} ({ROLES[roles[agent]].label})"
        _spread_traces(fig, times, ensemble.agent_series(agent, index), seeds, name,
                       ROLE_COLORS[roles[agent]], band, show_lines)
        if not ensemble.is_single:
            _note(fig, f"{name}, {seed_text(seeds)}: line = mean, band = {band_label}"
                  + (", thin lines = each seed" if show_lines else ""))
        fig.update_layout(showlegend=True)
    else:
        for role, members in result.population.groups().items():
            _spread_traces(fig, times, ensemble.group_series(members, index), seeds,
                           f"{ROLES[role].label} (mean of {members.size})", ROLE_COLORS[role], band,
                           show_lines)
        _note(fig, f"Role averages, {seed_text(seeds)}: line = mean over seeds, band = {band_label}"
              + (", thin lines = each seed" if show_lines else ""))
    return _finish_trajectories(fig, current_time, result.model.observable_label_of(index))


def distribution(source: SimulationResult | Ensemble, bins: int = 40, index: int = 0) -> go.Figure:
    """Share of non-stubborn agents at each level of observable ``index`` over time.

    For several seeds the agents of every run are pooled: each cell is the share of
    (agent, seed) pairs at that level.
    """
    ensemble = source if isinstance(source, Ensemble) else Ensemble((source,))
    result = ensemble.reference
    agents = result.updating_agents
    edges = np.linspace(0, 1, bins + 1)
    pooled = ensemble.observables_of(index)[:, :, agents].transpose(1, 0, 2).reshape(len(ensemble.times), -1)
    counts = np.stack([np.histogram(frame, bins=edges)[0] for frame in pooled])
    share = counts.T / max(1, pooled.shape[1])
    centres = (edges[:-1] + edges[1:]) / 2
    # t = 0 is often a single spike (identical priors); cap the scale so later frames stay visible.
    zmax = max(0.05, float(np.quantile(share[:, 1:] if share.shape[1] > 1 else share, 0.995)))
    peak = float(share.max()) if share.size else 0.0
    title = f"Share of the {agents.size} non-stubborn agents"
    if not ensemble.is_single:
        title += f"<br>pooled over {len(ensemble.runs)} seeds"
    if peak > zmax:
        at = result.times[int(np.unravel_index(np.argmax(share), share.shape)[1])]
        title += f"<br>(colour saturates at {zmax:.0%};<br>highest share {peak:.0%}, at t = {at})"
    fig = go.Figure(go.Heatmap(
        x=result.times, y=centres, z=share, colorscale=DENSITY_SCALE, zmin=0, zmax=zmax,
        colorbar=dict(title=dict(text=title, font=dict(size=11)), thickness=10, outlinewidth=0,
                      tickformat=".0%"),
        hovertemplate=("t=%{x}<br>value≈%{y:.3f}<br>%{z:.1%} of non-stubborn agents"
                       + ("" if ensemble.is_single else " (all seeds)") + "<extra></extra>"),
    ))
    fig.update_layout(xaxis_title="Time step", yaxis_title=result.model.observable_label_of(index))
    return fig


# --------------------------------------------------------------------------- theory

BELIEF_VIEW = "belief"


def theory_views(report: TheoryReport) -> list[dict]:
    """Choices for the Theory plot; the first one is the default."""
    if report.regime == "steady_state":
        return [{"label": "Belief in the true state μ(θ*)", "value": BELIEF_VIEW}] + [
            {"label": f"Log-ratio against {state_name(k)}"
                      + (" (lowest predicted)" if k == report.worst_state and len(report.wrong_states) > 1
                         else ""), "value": str(k)}
            for k in report.wrong_states
        ]
    ordered = [report.worst_state] + [k for k in report.wrong_states if k != report.worst_state]
    return [{"label": f"Rate against {state_name(k)}"
                      + (" (decides the outcome)" if k == report.worst_state and len(report.wrong_states) > 1
                         else ""), "value": str(k)}
            for k in ordered]


def _diagonal(fig: go.Figure, low: float = 0.0, high: float = 1.0) -> None:
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], mode="lines", name="Perfect agreement",
                             line=dict(color=GRID, width=2), hoverinfo="skip"))


def theory_comparison(
    report: TheoryReport,
    roles: np.ndarray,
    node_ids: Sequence[str] | None = None,
    view: str | None = None,
) -> go.Figure:
    """Predicted vs simulated outcome per (non-stubborn) agent.

    ``view`` is ``"belief"`` or a wrong state ``"k"`` (see ``theory_views``); by default the
    belief view in steady state, and the state that decides the outcome otherwise.
    """
    fig = go.Figure()
    names = np.array(_ids(node_ids, len(roles)), dtype=object)[report.agents]
    agent_roles = roles[report.agents]
    valid = {v["value"] for v in theory_views(report)}
    view = view if view in valid else theory_views(report)[0]["value"]
    error = None
    if report.regime == "steady_state" and view == BELIEF_VIEW:
        _diagonal(fig)
        x_label = "Predicted μᵢ(θ*)"
        y_label = "Simulated μᵢ(θ*) from the time-averaged log-ratio"
        xs, ys, error = report.predicted_belief, report.empirical_belief, report.belief_std
        hover = ("Agent %{customdata[0]}<br>predicted %{x:.3f}<br>simulated %{y:.3f}"
                 "<br>fluctuation (sd over the tail) %{customdata[1]:.3f}<extra></extra>")
        custom = np.column_stack([names, error])
    elif report.regime == "steady_state":
        k = int(view)
        xs, ys = report.predicted_phi[k], report.empirical_phi[k]
        both = np.concatenate([xs, ys])
        _diagonal(fig, float(both.min()), float(both.max()))
        x_label = f"Predicted average log-ratio φᵢ* against {state_name(k)}"
        y_label = f"Simulated average log-ratio φᵢ against {state_name(k)}"
        hover = "Agent %{customdata[0]}<br>predicted %{x:.3f}<br>simulated %{y:.3f}<extra></extra>"
        custom = np.column_stack([names])
    else:
        k = int(view)
        order = np.argsort(report.agents)
        xs, ys = names[order], report.empirical_phi[k][order]
        agent_roles, names = agent_roles[order], names[order]
        predicted = float(report.predicted_phi[k][0])
        x_label, y_label = "Agent", f"Simulated rate φᵢ,T / T against {state_name(k)}"
        fig.add_hline(y=predicted, line=dict(color=TEXT_MUTED, width=2, dash="solid"),
                      annotation_text=f"Predicted rate {rate_name(k)} = {predicted:+.4f}",
                      annotation_position="top left")
        fig.add_hline(y=0, line=dict(color=GRID, width=1))
        hover = "Agent %{x}<br>rate %{y:.4f}<extra></extra>"
        custom = None
    for role in dict.fromkeys(agent_roles):
        mask = agent_roles == role
        fig.add_trace(go.Scatter(
            x=np.asarray(xs)[mask], y=np.asarray(ys)[mask], mode="markers", name=ROLES[role].label,
            marker=dict(size=9, color=ROLE_COLORS[role], line=dict(color="white", width=2)),
            error_y=(dict(type="data", array=np.asarray(error)[mask], thickness=1, width=0,
                          color=_rgba(ROLE_COLORS[role], 0.45)) if error is not None else None),
            customdata=custom[mask] if custom is not None else None,
            hovertemplate=hover,
        ))
    fig.update_layout(xaxis_title=x_label, yaxis_title=y_label, hovermode="closest")
    if error is not None:
        _note(fig, "Bars: ±1 sd of each agent's belief over the averaging window (beliefs keep fluctuating)")
        fig.update_xaxes(range=[-0.02, 1.02])
        fig.update_yaxes(range=[-0.02, 1.02], scaleanchor="x")
    if report.regime != "steady_state":
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=list(names),
                         showticklabels=len(names) <= 40)
    return fig


# --------------------------------------------------------------------------- sweeps


def valid_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Rows of runs that simulated (invalid parameter combinations removed)."""
    if "error" not in df:
        return df
    return df[df["error"].fillna("") == ""]


def sweep_summary(df: pd.DataFrame, paths: Sequence[str], metric: str, group: str) -> pd.DataFrame:
    """Per grid point: mean and sd over the runs where the metric is defined, and the counts.

    ``reached`` = runs with a value (for time metrics: runs that reached the threshold),
    ``runs`` = valid runs at that point. Never report ``mean``/``std`` without them.
    """
    data = valid_runs(df)
    data = data[data["group"] == group]
    summary = data.groupby(list(paths))[metric].agg(["mean", "std", "count", "size"]).reset_index()
    return summary.rename(columns={"count": "reached", "size": "runs"})


def reached_text(metric: str, reached: int, runs: int) -> str:
    if metric in TIME_METRICS:
        return f"reached in {reached}/{runs} runs"
    return f"{reached} runs" if reached == runs else f"defined in {reached}/{runs} runs"


def _partial_note(metric: str) -> str:
    return "never reached" if metric in TIME_METRICS else "undefined"


Categories = Sequence[Sequence[Any]] | None  # (value, label) of each option of an axis, in order


def _labelled(summary: pd.DataFrame, path: str, categories: Categories) -> pd.DataFrame:
    """``summary`` with the options of ``path`` replaced by their labels, in the axis order."""
    if not categories:
        return summary
    order = {value: i for i, (value, _) in enumerate(categories)}
    names = {value: name for value, name in categories}
    summary = summary.sort_values(path, key=lambda column: column.map(order), kind="stable")
    return summary.assign(**{path: summary[path].map(names)})


def sweep_line(df: pd.DataFrame, path: str, label: str, metric: str, groups: Sequence[str],
               categories: Categories = None) -> go.Figure:
    """Metric vs one swept parameter: mean ± 1 sd over the runs with a value, one series per group.

    A numeric parameter gives a line with a ±1 sd band. A parameter with named options
    (``categories``) gives one point per option and group, with a ±1 sd error bar, since a
    line between options would suggest values in between. Hollow markers flag points where
    not every run has a value (time metrics: not every run reached the threshold); the hover
    gives the count at every point.
    """
    fig = go.Figure()
    any_partial, never = False, []
    for group in groups:
        data = _labelled(sweep_summary(df, [path], metric, group), path, categories)
        if data.empty:
            continue
        color, name = group_color(group), group_label(group)
        std = data["std"].fillna(0)
        partial = (data["reached"] < data["runs"]).to_numpy()
        any_partial |= bool((partial & (data["reached"] > 0)).any())
        prefix = f"{name}: " if len(groups) > 1 else ""
        never += [f"{prefix}{label} = {x}" for x in data.loc[data["reached"] == 0, path]]
        if not categories:
            fig.add_trace(go.Scatter(
                x=np.concatenate([data[path], data[path][::-1]]),
                y=np.concatenate([data["mean"] + std, (data["mean"] - std)[::-1]]),
                mode="lines", fill="toself", fillcolor=_rgba(color, 0.1), line=dict(width=0),
                hoverinfo="skip", showlegend=False, legendgroup=group,
            ))
            fig.add_trace(go.Scatter(x=data[path], y=data["mean"], mode="lines", name=name,
                                     legendgroup=group, line=dict(width=2, color=color), hoverinfo="skip"))
        counts = [reached_text(metric, int(r), int(n)) for r, n in zip(data["reached"], data["runs"])]
        fig.add_trace(go.Scatter(
            x=data[path], y=data["mean"], mode="markers", name=name, legendgroup=group,
            showlegend=bool(categories), offsetgroup=group if categories else None,
            error_y=dict(type="data", array=std, color=color, thickness=1.5, width=4) if categories else None,
            marker=dict(size=9, color=[SURFACE if p else color for p in partial],
                        symbol="circle",
                        line=dict(color=[color if p else "white" for p in partial], width=2)),
            customdata=np.array(list(zip(std.astype(float), counts)), dtype=object),
            hovertemplate=(f"{name}<br>{label} = %{{x}}<br>%{{y:.4g}} ± %{{customdata[0]:.3g}} (mean ± sd)"
                           "<br>%{customdata[1]}<extra></extra>"),
        ))
    if any_partial:
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name="Hollow: not every run "
            + ("reached it" if metric in TIME_METRICS else "has a value"),
            marker=dict(size=9, color=SURFACE, line=dict(color=TEXT_MUTED, width=2)), hoverinfo="skip",
        ))
    if never:
        _note(fig, f"{_partial_note(metric).capitalize()} in any run (no point drawn): "
              + "; ".join(never[:6]) + (" …" if len(never) > 6 else ""))
    fig.update_layout(xaxis_title=label, yaxis_title=METRICS.get(metric).label, hovermode="closest")
    if categories:
        fig.update_layout(scattermode="group")
        fig.update_xaxes(type="category", categoryorder="array", categoryarray=[n for _, n in categories])
    return fig


def sweep_heatmap(
    df: pd.DataFrame, paths: Sequence[str], labels: Sequence[str], metric: str, groups: Sequence[str],
    categories: Sequence[Categories] = (None, None),
) -> go.Figure:
    """Metric (mean over the runs with a value) over a grid of two parameters, one panel per group.

    All panels share one colour scale. A white dot marks cells where not every run has a
    value (time metrics: not every run reached the threshold), a grey cross cells where none has.
    An axis with named options (``categories``) lists them by label, in the axis order.
    """
    def summary(group: str) -> pd.DataFrame:
        s = sweep_summary(df, paths, metric, group)
        for path, options in zip(paths, categories):
            s = _labelled(s, path, options)
        return s

    # option labels in axis order (None: numeric axis, sorted by value)
    orders = [[n for _, n in options] if options else None for options in categories]
    summaries = [(g, summary(g)) for g in groups]
    summaries = [(g, s) for g, s in summaries if not s.empty]
    fig = make_subplots(rows=1, cols=max(1, len(summaries)), shared_yaxes=True,
                        subplot_titles=[group_label(g) for g, _ in summaries], horizontal_spacing=0.05)
    means = np.concatenate([s["mean"].to_numpy(dtype=float) for _, s in summaries]) if summaries else []
    low, high = (np.nanmin(means), np.nanmax(means)) if np.isfinite(means).any() else (0.0, 1.0)
    if high - low < 1e-6:  # constant metric: avoid amplifying rounding noise
        low, high = low - 0.5, high + 0.5
    flagged = {"partial": False, "never": False}
    for col, (group, s) in enumerate(summaries, start=1):
        def grid(column: str, s: pd.DataFrame = s) -> pd.DataFrame:
            table = s.pivot(index=paths[1], columns=paths[0], values=column)
            return table.reindex(index=orders[1] or table.index, columns=orders[0] or table.columns)
        mean, std, reached, runs = (grid(c) for c in ("mean", "std", "reached", "runs"))
        text = np.vectorize(lambda r, n: "" if np.isnan(n) else reached_text(metric, int(r), int(n)),
                            otypes=[object])(reached.to_numpy(float), runs.to_numpy(float))
        fig.add_trace(go.Heatmap(
            x=mean.columns, y=mean.index, z=mean.to_numpy(float), coloraxis="coloraxis",
            customdata=np.dstack([std.fillna(0).to_numpy(float), text]),
            hovertemplate=(f"{group_label(group)}<br>{labels[0]} = %{{x}}<br>{labels[1]} = %{{y}}"
                           "<br>%{z:.4g} ± %{customdata[0]:.3g} (mean ± sd)<br>%{customdata[1]}"
                           "<extra></extra>"),
        ), row=1, col=col)
        for kind, rows in (("partial", s[(s["reached"] > 0) & (s["reached"] < s["runs"])]),
                           ("never", s[s["reached"] == 0])):
            if rows.empty:
                continue
            first = not flagged[kind]
            flagged[kind] = True
            fig.add_trace(go.Scatter(
                x=rows[paths[0]], y=rows[paths[1]], mode="markers", legendgroup=kind, showlegend=first,
                name=(f"Not every run {'reached it' if metric in TIME_METRICS else 'has a value'}"
                      if kind == "partial" else f"{_partial_note(metric).capitalize()} in any run"),
                marker=(dict(size=8, color="white", line=dict(color=TEXT_PRIMARY, width=1.5))
                        if kind == "partial" else dict(size=9, symbol="x-thin", line=dict(color=TEXT_MUTED,
                                                                                         width=2))),
                customdata=[reached_text(metric, int(r), int(n)) for r, n in zip(rows["reached"], rows["runs"])],
                hovertemplate=(f"{group_label(group)}<br>{labels[0]} = %{{x}}<br>{labels[1]} = %{{y}}"
                               "<br>%{customdata}<extra></extra>"),
            ), row=1, col=col)
        fig.update_xaxes(title_text=labels[0], row=1, col=col)
        if orders[0]:
            fig.update_xaxes(type="category", categoryorder="array", categoryarray=orders[0], row=1, col=col)
    fig.update_yaxes(title_text=labels[1], row=1, col=1)
    if orders[1]:
        fig.update_yaxes(type="category", categoryorder="array", categoryarray=orders[1])
    fig.update_layout(coloraxis=dict(
        colorscale=BELIEF_SCALE, cmin=low, cmax=high,
        colorbar=dict(title=METRICS.get(metric).label, thickness=10, outlinewidth=0, tickformat=".3~g")))
    fig.update_layout(margin=dict(t=70))
    return fig


def density_figure(x: np.ndarray, y: np.ndarray, low: float, high: float, title: str,
                   axis_label: str, note: str = "", point: bool = False) -> go.Figure:
    """Density of one distribution on ``[low, high]``.

    With ``point``, ``x`` holds the single value of a point mass, drawn as a spike (it has
    no density). NaN values of ``y`` (infinite densities at a bound) leave a gap.
    """
    fig = go.Figure()
    if point:
        value = float(x[0])
        fig.add_trace(go.Scatter(x=[value, value], y=[0, 1], mode="lines", hoverinfo="skip",
                                 line=dict(color=ACCENT, width=3)))
        fig.add_trace(go.Scatter(x=[value], y=[1], mode="markers", marker=dict(color=ACCENT, size=9),
                                 hovertemplate="Every agent of the group at %{x:.3g}<extra></extra>"))
        fig.update_yaxes(visible=False, range=[0, 1.15])
    else:
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", fill="tozeroy", line=dict(color=ACCENT, width=2),
            fillcolor=_rgba(ACCENT, 0.15), connectgaps=False,
            hovertemplate="%{x:.3f}<br>density %{y:.3f}<extra></extra>",
        ))
        fig.update_yaxes(title_text="Density", rangemode="tozero")
    span = high - low
    fig.update_xaxes(title_text=axis_label, range=[low - 0.02 * span, high + 0.02 * span])
    fig.update_layout(showlegend=False, height=280, hovermode="closest")
    _note(fig, title)
    if note:  # second line, just above the plotting area
        fig.add_annotation(text=note, xref="paper", yref="paper", x=0, y=1.02, xanchor="left",
                           yanchor="bottom", showarrow=False, font=dict(size=11, color=TEXT_MUTED))
    return fig
