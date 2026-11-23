"""Small presentational building blocks shared by several pages."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

from ...core.models.base import Family
from ...core.roles import ROLES
from ..theme import ROLE_COLORS


def icon(name: str, className: str = "") -> html.I:
    return html.I(className=f"bi bi-{name} {className}".strip())


def compact_alert(message: Any, color: str = "danger") -> dbc.Alert:
    """Small alert without bottom margin, for messages under controls."""
    return dbc.Alert(message, color=color, className="small py-2 mb-0")


def panel(title: str, body: Any, icon_name: str = "", className: str = "") -> dbc.Card:
    """Titled card used for the main areas of every page."""
    header = html.Div(
        html.H2([icon(icon_name, "me-2") if icon_name else None, title], className="panel-title"),
        className="panel-header",
    )
    return dbc.Card([header, dbc.CardBody(body, className="panel-body")], className=f"panel {className}")


def information_badge(family: Family) -> dbc.Badge:
    """Badge telling whether agents only exchange opinions or also receive private signals."""
    return dbc.Badge(
        [icon("broadcast" if family.private_signals else "chat-dots", "me-1"), family.information],
        color="info" if family.private_signals else "secondary", pill=True,
        className="information-badge", title=family.description,
    )


def role_swatch(role: str) -> html.Span:
    return html.Span(
        [html.Span(className="swatch", style={"background": ROLE_COLORS[role]}), ROLES[role].label],
        className="role-chip",
        title=ROLES[role].description,
    )


def role_options(roles: Iterable[str]) -> list[dict[str, str]]:
    """Select options (label + key) for a list of role keys."""
    return [{"label": ROLES[r].label, "value": r} for r in roles]


_URL = re.compile(r"https?://[^\s;,]+[^\s;,.]")


def reference_markdown(reference: str, prefix: str = "Reference: ") -> dcc.Markdown | None:
    """Render a bibliographic reference (Markdown italics, bare DOI/URL links) as Markdown."""
    if not reference:
        return None
    linked = _URL.sub(lambda m: f"<{m.group(0)}>", reference)
    return dcc.Markdown(prefix + linked, link_target="_blank", className="param-help")


def role_legend(roles: list[str]) -> html.Div:
    return html.Div([role_swatch(r) for r in roles], className="legend-row")


def stat_tile(label: str, value: str, description: str) -> html.Div:
    return html.Div(
        [html.Div(label, className="stat-label"), html.Div(value, className="stat-value"),
         html.Div(description, className="stat-help")],
        className="stat-tile",
    )


def format_number(value: float, integer: bool = False) -> str:
    if value != value:  # NaN
        return "—"
    return f"{value:,.0f}" if integer else f"{value:.3f}"
