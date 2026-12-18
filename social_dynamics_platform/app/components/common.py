"""Small presentational building blocks shared by several pages."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

import dash_bootstrap_components as dbc
from dash import dcc, html

from ...core.models.base import Family
from ...core.roles import GROUPS, ROLES, STUBBORN, TRAITS
from ..theme import ROLE_COLORS

GREEK = {
    "lambda": "λ", "varepsilon": "ε", "epsilon": "ε", "mu": "μ", "gamma": "γ", "beta": "β",
    "theta": "θ", "varphi": "φ", "rho": "ρ",
}
# base, then one subscript: either braced (``p_{in}``) or a single run of letters/digits (``x_i(0)``)
_SUBSCRIPT = re.compile(r"^(.*?)_(\{[^}]*\}|[A-Za-z0-9]+)(.*)$")


def icon(name: str, className: str = "") -> html.I:
    return html.I(className=f"bi bi-{name} {className}".strip())


def symbol(latex: str) -> html.Span:
    """Render a simple LaTeX symbol (Greek letters, one subscript) without MathJax."""
    if not latex:
        return html.Span()
    match = _SUBSCRIPT.match(latex)
    base, sub, rest = match.groups() if match else (latex, "", "")
    base = re.sub(r"\\(\w+)", lambda m: GREEK.get(m.group(1), m.group(1)), base)
    return html.Span([base, html.Sub(sub.strip("{}")) if sub else None, rest or None],
                     className="param-symbol")


def compact_alert(message: Any, color: str = "danger") -> dbc.Alert:
    """Small alert without bottom margin, for messages under controls."""
    return dbc.Alert(message, color=color, className="small py-2 mb-0")


def panel(title: str, body: Any, icon_name: str = "", className: str = "", actions: Any = None) -> dbc.Card:
    """Titled card used for the main areas of every page; ``actions`` go at the right of its header."""
    header = html.Div(
        [html.H2([icon(icon_name, "me-2") if icon_name else None, title], className="panel-title"), actions],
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


def role_swatch(role: str, label: str | None = None) -> html.Span:
    """Colour chip of a role or trait; a trait (stubbornness in a channel) has the stubborn colour."""
    color = ROLE_COLORS[STUBBORN if role in TRAITS else role]
    return html.Span([html.Span(className="swatch", style={"background": color}), label or GROUPS[role].label],
                     className="role-chip", title=GROUPS[role].description)


def role_options(roles: Iterable[str], label: Any = None) -> list[dict[str, str]]:
    """Select options for role keys; ``label(role)``, if given, names them."""
    return [{"label": label(r) if label else ROLES[r].label, "value": r} for r in roles]


_URL = re.compile(r"https?://[^\s;,]+[^\s;,.]")


def reference_markdown(reference: str, prefix: str = "Reference: ") -> dcc.Markdown | None:
    """Render a bibliographic reference (Markdown italics, bare DOI/URL links) as Markdown."""
    if not reference:
        return None
    linked = _URL.sub(lambda m: f"<{m.group(0)}>", reference)
    return dcc.Markdown(prefix + linked, link_target="_blank", className="param-help")


def role_legend(roles: list[str], label: Any = None) -> html.Div:
    """Chips of roles or traits; ``label(group)``, if given, names them."""
    return html.Div([role_swatch(r, label(r) if label else None) for r in roles], className="legend-row")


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
