"""Dash application factory and app shell (navigation bar + page container)."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Dash, Input, Output, callback, dcc, html

from . import theme  # noqa: F401  (registers the Plotly template)
from .components.common import icon
from .pages import NAVIGATION, resolve
from .state import SESSION_STORE

TITLE = "Social Dynamics Lab"


def _navbar() -> dbc.Navbar:
    links = [dbc.NavItem(dbc.NavLink(label, href=href, active="partial")) for label, href in NAVIGATION]
    return dbc.Navbar(
        dbc.Container([
            dbc.NavbarBrand([icon("diagram-3-fill", "me-2"), TITLE], href="/"),
            dbc.Nav(links, navbar=True, className="ms-auto"),
        ], fluid=True),
        className="app-navbar", dark=True,
    )


def create_app() -> Dash:
    app = Dash(
        __name__,
        title=TITLE,
        external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP],
        suppress_callback_exceptions=True,
    )
    app.layout = html.Div([
        dcc.Location(id="url"),
        dcc.Store(id=SESSION_STORE, storage_type="session"),
        _navbar(),
        dbc.Container(id="page", fluid=True, className="page-container"),
    ])
    return app


@callback(Output("page", "children"), Input("url", "pathname"), Input("url", "search"))
def route(pathname, search):
    return resolve(pathname, search)
