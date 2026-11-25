"""Inspector: show and edit the selected agent or tie."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from dash import Input, Output, State, callback, ctx, no_update
from dash.exceptions import PreventUpdate

from ....core.roles import REGULAR, ROLES
from ... import cyto
from ...components.common import compact_alert
from ...state import RESULTS
from . import ids

SHARE_DIGITS = 6  # normalised weights are shown and compared rounded
STALE_SELECTION = "The selected agent or tie is no longer in the network: select it again."

# Outputs that show the selection, written by ``inspect`` and by the network editor.
INSPECTOR_FIELDS = {
    "selection": (ids.SELECTION, "data"),
    "empty": (ids.INSPECTOR_EMPTY, "hidden"),
    "node_hidden": (ids.NODE_PANEL, "hidden"),
    "edge_hidden": (ids.EDGE_PANEL, "hidden"),
    "actions_hidden": (ids.ACTIONS, "hidden"),
    "node_title": (ids.NODE_TITLE, "children"),
    "node_role": (ids.NODE_ROLE, "value"),
    "node_self": (ids.NODE_SELF, "value"),
    "node_self_share": (ids.NODE_SELF_SHARE, "value"),
    "node_initial": (ids.NODE_INITIAL, "value"),
    "node_info": (ids.NODE_INFO, "children"),
    "edge_title": (ids.EDGE_TITLE, "children"),
    "edge_weight": (ids.EDGE_WEIGHT, "value"),
    "edge_share": (ids.EDGE_SHARE, "value"),
}
# Inputs that close the inspector.
CLEARS_SELECTION = {f"{ids.DELETE}.n_clicks", f"{ids.MODE}.value"}


def find_element(elements: cyto.Elements, element_id: str | None) -> dict | None:
    return next((e for e in elements if e["data"]["id"] == element_id), None)


def node_title(data: dict) -> str:
    return f"Agent {data['id']} · {ROLES[data.get('role', REGULAR)].label}"


def edge_title(source: str, target: str) -> str:
    return f"Agent {source} → agent {target} (agent {target} listens)"


def non_negative(value: Any, label: str) -> float:
    """Number ≥ 0 typed in the inspector; empty is an error."""
    if value is None or value == "" or isinstance(value, bool):
        raise ValueError(f"{label}: enter a number ≥ 0.")
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label}: enter a number ≥ 0.")
    return number


def initial_opinion(value: Any) -> float | None:
    """Initial opinion in [0, 1]; empty means drawn by the model."""
    if value is None or value == "":
        return None
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError("Initial opinion: enter a number between 0 and 1, or leave the field empty.")
    return number


def _share_of(elements: cyto.Elements, source: str, target: str, weight: float) -> float:
    return round(cyto.normalised_weight(float(weight), cyto.other_trust(elements, source, target)),
                 SHARE_DIGITS)


def _self_share_of(elements: cyto.Elements, node_id: str, self_weight: float) -> float:
    return round(cyto.normalised_self_weight(float(self_weight), cyto.incoming_trust(elements, node_id)),
                 SHARE_DIGITS)


def _node_info(elements: cyto.Elements, node_id: str, result: str | None) -> str:
    """Degrees of the agent, plus its final value in the last run if available."""
    listens = sum(e["data"]["target"] == node_id for e in cyto.edges(elements))
    audience = sum(e["data"]["source"] == node_id for e in cyto.edges(elements))
    info = f"Listens to {listens} agents · influences {audience} agents."
    run = RESULTS.get(result) if result else None
    if run and node_id in run.node_ids:
        finals = run.ensemble.agent_series(run.node_ids.index(node_id))[:, -1]
        label = run.result.model.observable_label.lower()
        if finals.size == 1:
            info += f" Final {label}: {finals[0]:.3f}."
        else:
            info += (f" Final {label}: mean {finals.mean():.3f} over {finals.size} seeds "
                     f"(from {finals.min():.3f} to {finals.max():.3f}).")
    return info


def _closed() -> dict[str, Any]:
    return {**dict.fromkeys(INSPECTOR_FIELDS, no_update), "selection": None, "empty": False,
            "node_hidden": True, "edge_hidden": True, "actions_hidden": True}


def _opened(kind: str, element_id: str) -> dict[str, Any]:
    return {**dict.fromkeys(INSPECTOR_FIELDS, no_update), "selection": {"kind": kind, "id": element_id},
            "empty": True, "actions_hidden": False}


def _edge_view(elements: cyto.Elements, source: str, target: str, weight: float) -> dict[str, Any]:
    return {**_opened("edge", f"{source}>{target}"), "node_hidden": True, "edge_hidden": False,
            "edge_title": edge_title(source, target), "edge_weight": weight,
            "edge_share": _share_of(elements, source, target, weight)}


def inspector_view(elements: cyto.Elements, selection: Mapping[str, Any] | None,
                   result: str | None = None) -> dict[str, Any]:
    """Inspector outputs for ``selection`` in ``elements``; closed if it is not there."""
    element = find_element(elements, (selection or {}).get("id"))
    if element is None:
        return _closed()
    data = element["data"]
    if not cyto.is_node(element):
        return _edge_view(elements, data["source"], data["target"], data.get("weight", 1.0))
    self_weight = data.get("self_weight", 1.0)
    return {**_opened("node", data["id"]), "node_hidden": False, "edge_hidden": True,
            "node_title": node_title(data), "node_role": data.get("role", REGULAR),
            "node_self": self_weight, "node_self_share": _self_share_of(elements, data["id"], self_weight),
            "node_initial": data.get("initial"), "node_info": _node_info(elements, data["id"], result)}


@callback(
    output=dict(
        **{key: Output(component, prop) for key, (component, prop) in INSPECTOR_FIELDS.items()},
        message=Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    ),
    inputs=dict(
        tap_node=Input(ids.GRAPH, "tapNode"),
        tap_edge=Input(ids.GRAPH, "tapEdge"),
        mode=Input(ids.MODE, "value"),
        delete=Input(ids.DELETE, "n_clicks"),
        reverse=Input(ids.REVERSE, "n_clicks"),
    ),
    state=dict(elements=State(ids.GRAPH, "elements"), selection=State(ids.SELECTION, "data"),
               result=State(ids.RESULT, "data")),
    prevent_initial_call=True,
)
def inspect(tap_node, tap_edge, mode, elements, selection, result, **_triggers):
    """Open the tapped agent or tie, or close the inspector."""
    triggered = {t["prop_id"] for t in ctx.triggered}
    elements = elements or []
    if f"{ids.REVERSE}.n_clicks" in triggered:
        if not selection or selection.get("kind") != "edge":
            raise PreventUpdate
        edge = find_element(elements, selection["id"])
        if edge is None:
            return {**_closed(), "message": no_update}  # the editor reports the stale selection
        data = edge["data"]
        # Follow the reversed tie, which keeps its weight.
        return {**_edge_view(elements, data["target"], data["source"], data.get("weight", 1.0)),
                "message": None}
    if mode != "select" or triggered & CLEARS_SELECTION:
        return {**_closed(), "message": no_update}
    if f"{ids.GRAPH}.tapNode" in triggered:
        view = inspector_view(elements, {"kind": "node", "id": tap_node["data"]["id"]}, result)
    elif f"{ids.GRAPH}.tapEdge" in triggered:
        view = inspector_view(elements, {"kind": "edge", "id": tap_edge["data"]["id"]})
    else:
        raise PreventUpdate
    return {**view, "message": None}


def _valid_weight(value: Any) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= 0


def _sync_weight_and_share(
    weight_changed: bool,
    weight: Any,
    share: Any,
    share_of: Callable[[float], float],
    weight_for: Callable[[float, float], float],
) -> tuple[Any, Any, Any]:
    """Outputs (weight, share, message) keeping a weight and its normalised share in step.

    ``share_of(weight)`` gives the rounded share; ``weight_for(share, current)`` the weight
    giving ``share`` (``ValueError`` if none does). Values that already agree change nothing.
    """
    if weight_changed:
        if not _valid_weight(weight):
            raise PreventUpdate  # Apply reports an invalid weight
        new_share = share_of(weight)
        if _valid_weight(share) and round(share, SHARE_DIGITS) == new_share:
            raise PreventUpdate
        return no_update, new_share, no_update
    if share is None:
        raise PreventUpdate  # field being cleared or typed: wait for a number
    if _valid_weight(weight) and share_of(weight) == round(share, SHARE_DIGITS):
        raise PreventUpdate
    try:
        new_weight = weight_for(float(share), float(weight) if _valid_weight(weight) else 0.0)
    except ValueError as error:
        return no_update, no_update, compact_alert(str(error))
    return float(f"{new_weight:.12g}"), no_update, None


@callback(
    Output(ids.EDGE_WEIGHT, "value", allow_duplicate=True),
    Output(ids.EDGE_SHARE, "value", allow_duplicate=True),
    Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    Input(ids.EDGE_WEIGHT, "value"),
    Input(ids.EDGE_SHARE, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.SELECTION, "data"),
    prevent_initial_call=True,
)
def sync_edge_weight(weight, share, elements, selection):
    """Keep the selected tie's trust weight and normalised weight in step."""
    if not selection or selection.get("kind") != "edge":
        raise PreventUpdate
    source, _, target = selection["id"].partition(">")
    elements = elements or []
    rest = cyto.other_trust(elements, source, target)
    return _sync_weight_and_share(
        ctx.triggered_id == ids.EDGE_WEIGHT, weight, share,
        share_of=lambda w: _share_of(elements, source, target, w),
        weight_for=lambda s, current: cyto.weight_for_share(s, rest, current),
    )


@callback(
    Output(ids.NODE_SELF, "value", allow_duplicate=True),
    Output(ids.NODE_SELF_SHARE, "value", allow_duplicate=True),
    Output(ids.INSPECTOR_MESSAGE, "children", allow_duplicate=True),
    Input(ids.NODE_SELF, "value"),
    Input(ids.NODE_SELF_SHARE, "value"),
    State(ids.GRAPH, "elements"),
    State(ids.SELECTION, "data"),
    prevent_initial_call=True,
)
def sync_self_weight(self_weight, share, elements, selection):
    """Keep the selected agent's self-confidence and its normalised value in step."""
    if not selection or selection.get("kind") != "node":
        raise PreventUpdate
    node_id = selection["id"]
    elements = elements or []
    trust = cyto.incoming_trust(elements, node_id)
    return _sync_weight_and_share(
        ctx.triggered_id == ids.NODE_SELF, self_weight, share,
        share_of=lambda s: _self_share_of(elements, node_id, s),
        weight_for=lambda share_, current: cyto.self_weight_for_share(share_, trust, current),
    )
