"""Pages and URL routing. Importing this package registers every page's callbacks."""

from __future__ import annotations

from collections.abc import Callable
from urllib.parse import parse_qs

from dash import html

from . import home, learn, playground, sweep

NAVIGATION = (("Learn", "/learn"), ("Playground", "/playground"), ("Sweep", "/sweep"))


def _not_found() -> html.Div:
    """Shown for unknown routes; ``id="not-found"`` marks it (Dash answers every path with 200)."""
    return html.Div([html.H1("Page not found", className="page-title"), html.A("Go home", href="/")],
                    id="not-found", className="not-found")


def resolve(pathname: str | None, search: str | None) -> html.Div:
    """Layout for a URL. Query parameters become keyword arguments of the page."""
    query = {k: v[0] for k, v in parse_qs((search or "").lstrip("?")).items()}
    parts = [p for p in (pathname or "/").split("/") if p]
    routes: dict[str, Callable[..., html.Div]] = {
        "": lambda: home.layout(),
        "learn": lambda: learn.layout(parts[1] if len(parts) > 1 else None),
        "playground": lambda: playground.layout(query.get("preset"), query.get("model")),
        "sweep": lambda: sweep.layout(),
    }
    page = routes.get(parts[0] if parts else "")
    return page() if page else _not_found()
