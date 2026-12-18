"""Running indicator with a Cancel button, shown in the header of a page's Results panel.

To use it in a page: put ``run_status()`` in the layout, pass ``running=RUNNING`` to the callback
that simulates, and give ``cancel_check()`` to the simulation as its ``should_stop``.
"""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import Input, Output, callback, html

from ...core.simulation import StopCheck
from .common import icon

INDICATOR = "run-indicator"
CANCEL = "run-cancel"
CANCEL_HELP = "Stop this run and keep the results of the previous one"

# Class of the indicator while the callback runs and once it ends.
RUNNING = [(Output(INDICATOR, "className"), "run-status active", "run-status")]

_presses = 0  # times Cancel has been pressed since the server started


def run_status() -> html.Div:
    """The indicator; it always takes up its space, so showing it does not move the page."""
    return html.Div([
        dbc.Spinner(size="sm", color="primary"),
        html.Span("Running…", className="run-status-text"),
        dbc.Button([icon("x-lg", "me-1"), "Cancel"], id=CANCEL, size="sm", color="secondary",
                   outline=True, title=CANCEL_HELP),
    ], id=INDICATOR, className="run-status")


def cancelled_alert() -> dbc.Alert:
    """Message of a cancelled run."""
    return dbc.Alert("Run cancelled. Any results shown are from an earlier run.",
                     color="warning", className="small")


def cancel_check() -> StopCheck:
    """``should_stop`` of a run that starts now: True once Cancel is pressed."""
    before = _presses
    return lambda: _presses != before


@callback(Input(CANCEL, "n_clicks"), prevent_initial_call=True)
def cancel(_):
    global _presses
    _presses += 1
