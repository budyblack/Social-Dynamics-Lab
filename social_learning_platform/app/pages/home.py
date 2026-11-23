"""Landing page: what the platform offers and guided entry points."""

from __future__ import annotations

import dash_bootstrap_components as dbc
from dash import html

from ...core.models import MODELS
from ...core.presets import PRESETS
from ..components.common import icon

SECTIONS = (
    ("book", "Learn", "/learn",
     "Explanations of each model: the idea, the equations and examples of what to look for."),
    ("bezier2", "Playground", "/playground",
     "Build a simulation and watch opinions evolve."),
    ("grid-3x3-gap", "Sweep", "/sweep",
     "Vary one or two parameters over many runs to see how outcomes depend on them."),
)


def layout() -> html.Div:
    entry_cards = dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div(icon(name), className="entry-icon"),
            html.H2(title, className="h5"),
            html.P(text, className="text-secondary small"),
            dbc.Button(f"Open {title.lower()}", href=href, color="primary", size="sm"),
        ]), className="h-100"), md=4, className="mb-3")
        for name, title, href, text in SECTIONS
    ])
    examples = dbc.Row([
        dbc.Col(dbc.Card(dbc.CardBody([
            html.Div(MODELS.get(p.scenario.model).name, className="eyebrow"),
            html.H3(p.title, className="h6"),
            html.P(p.lesson, className="small text-secondary"),
            dbc.Button([icon("play-fill", "me-1"), "Explore"], href=f"/playground?preset={p.key}",
                       size="sm", color="primary", outline=True),
        ]), className="h-100"), md=6, xl=3, className="mb-3")
        for p in PRESETS
    ])
    return html.Div([
        html.Div([
            html.H1("How opinions, beliefs and learning evolve?", className="hero-title"),
            html.P(
                "Learn and simulate classic models of opinion dynamics and non-Bayesian social learning. "
                "Change the network, the people and the rules of processing information, and see the consequences.",
                className="lead",
            ),
        ], className="hero"),
        entry_cards,
        html.H2("Examples of dynamics in social learning using the platform", className="section-title"),
        examples,
    ])
