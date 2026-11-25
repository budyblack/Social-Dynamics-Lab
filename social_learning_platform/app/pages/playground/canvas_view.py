"""Canvas view: colouring, legend, inspected-element mark and playback."""

from __future__ import annotations

import math

from dash import Input, Output, Patch, State, callback, ctx, html, no_update
from dash.exceptions import PreventUpdate

from ....core.models import MODELS
from ... import cyto
from ...components.common import icon, role_legend
from ...figures import node_colors
from ...state import RESULTS
from ...theme import color_scale
from . import ids
from .results_callbacks import state_index

PLAYBACK_FRAMES = 150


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
    Input(ids.SELECTION, "data"),
    Input(ids.STATE, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.MODEL, "value"),
    prevent_initial_call=True,
)
def colour_network(frame, color_by, result, _, pending, selection, state, elements, model):
    """Colour agents by role or by opinion at the selected frame, and mark the inspected element.

    In learning models the opinion is the belief in the state chosen in the Results panel.
    """
    elements = elements or []
    run = RESULTS.get(result)
    mode = color_by if run else "role"
    style = cyto.stylesheet(mode, len(cyto.nodes(elements)), len(cyto.edges(elements)), pending,
                            (selection or {}).get("id"))
    time_label = None
    if run:
        frame = min(int(frame or 0), len(run.result.times) - 1)
        time_label = f"t = {run.result.times[frame]} / {run.result.times[-1]}"
        if not run.ensemble.is_single:  # playback shows one run: say which
            time_label += f" · seed {run.ensemble.seeds[0]}"
    if mode == "role":
        roles = [r for r in MODELS.get(model).roles
                 if any(n["data"].get("role") == r for n in cyto.nodes(elements))]
        legend = role_legend(roles)
        if color_by == "opinion":
            note = ("This run is no longer in memory: click Run simulation to colour by opinion."
                    if RESULTS.expired(result) else "Run a simulation to colour by opinion.")
            legend = html.Div([legend, html.Div(note, className="param-help")])
        return style, no_update, legend, time_label
    run_model = run.result.model
    index = state_index(run, state)
    values = run_model.observable(run.result.states[frame], index)
    colors = dict(zip(run.node_ids, node_colors(values, run_model.observable_kind), strict=True))
    legend = _gradient_legend(run_model.observable_kind, run_model.observable_label_of(index))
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
