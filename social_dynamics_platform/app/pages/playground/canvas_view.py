"""Canvas view: colouring, legend, inspected-element mark and playback."""

from __future__ import annotations

import math

from dash import ALL, Input, Output, Patch, State, callback, ctx, html, no_update
from dash.exceptions import PreventUpdate

from ....core.channels import Channel
from ....core.models import MODELS
from ....core.roles import REGULAR, STUBBORN
from ... import cyto
from ...components.common import icon, role_legend
from ...figures import node_colors
from ...state import RESULTS
from ...theme import color_scale
from . import ids
from .inspector import model_context
from .results_callbacks import state_index
from .texts import CHANNEL_NOTES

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
    Input(ids.CHANNEL, "value"),
    Input({"type": ids.MODEL_PARAM, "key": ALL}, "value"),
    State({"type": ids.MODEL_PARAM, "key": ALL}, "id"),
    prevent_initial_call=True,
)
def colour_network(frame, color_by, result, _, pending, selection, state, elements, model, channel=None,
                   model_values=None, model_ids=None):
    """Colour agents by role or by opinion at the selected frame, mark the inspected element and
    show the network of the chosen channel.

    In learning models the opinion is the belief in the state chosen in the Results panel.
    """
    elements = elements or []
    run = RESULTS.get(result)
    mode = color_by if run else "role"
    spec = MODELS.get(model)
    shown, hidden, notes = channel_view(elements, model, channel, model_context(model, model_ids, model_values))
    style = cyto.stylesheet(mode, len(cyto.nodes(elements)), len(cyto.edges(elements)), pending,
                            (selection or {}).get("id"), hidden, shown.stubborn,
                            weighted="unweighted" not in notes)
    notes = [html.Div(CHANNEL_NOTES[key], className="param-help") for key in notes]
    time_label = None
    if run:
        frame = min(int(frame or 0), len(run.result.times) - 1)
        time_label = f"t = {run.result.times[frame]} / {run.result.times[-1]}"
        if not run.ensemble.is_single:  # playback shows one run: say which
            time_label += f" · seed {run.ensemble.seeds[0]}"
    if mode == "role":
        legend = html.Div([role_legend(_legend_groups(elements, spec, shown), spec.group_label), *notes])
        if color_by == "opinion":
            note = ("This run is no longer in memory: click Run simulation to colour by opinion."
                    if RESULTS.expired(result) else "Run a simulation to colour by opinion.")
            legend = html.Div([legend, html.Div(note, className="param-help")])
        return style, no_update, legend, time_label
    run_model = run.result.model
    index = state_index(run, state)
    values = run_model.observable(run.result.states[frame], index)
    colors = dict(zip(run.node_ids, node_colors(values, run_model.observable_kind), strict=True))
    legend = html.Div([_gradient_legend(run_model.observable_kind, run_model.observable_label_of(index)),
                       *notes])
    patch = Patch()  # send only node colours, not the whole graph
    for index, element in enumerate(elements):
        if cyto.is_node(element):
            patch[index]["data"]["color"] = colors.get(element["data"]["id"], "#dddddd")
    return style, patch, legend, time_label


def channel_view(elements: cyto.Elements, model: str, channel: str | None,
                 params: dict) -> tuple[Channel, list[str], list[str]]:
    """The shown channel, the ids of the ties it does not use and the keys of the notes to show.

    The first channel is shown with its trust weights; another one with the drawn ties only.
    """
    spec = MODELS.get(model)
    shown = next((c for c in spec.channels if c.key == channel), spec.channels[0])
    notes = []
    if shown != spec.channels[0]:
        notes.append("unweighted")
        if any(cyto.holds(n["data"], STUBBORN) for n in cyto.nodes(elements)):
            notes.append("recoloured")
    if not spec.uses_ties(shown, params):
        return shown, [e["data"]["id"] for e in cyto.edges(elements)], ["none", *notes[1:]]
    hidden = cyto.ignored_edges(elements, shown.stubborn)
    return shown, hidden, (["hidden"] if hidden else []) + notes


def _legend_groups(elements: cyto.Elements, spec, shown: Channel) -> list[str]:
    """Roles and stubborn group present, as the shown channel colours them."""
    nodes = [n["data"] for n in cyto.nodes(elements)]
    regular = shown.stubborn != STUBBORN and any(cyto.holds(n, STUBBORN) for n in nodes)
    roles = [r for r in spec.roles if r != STUBBORN or shown.stubborn == STUBBORN]
    present = [r for r in roles if any(cyto.holds(n, r) for n in nodes) or (r == REGULAR and regular)]
    if shown.stubborn != STUBBORN and any(cyto.holds(n, shown.stubborn) for n in nodes):
        present.append(shown.stubborn)
    return present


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
