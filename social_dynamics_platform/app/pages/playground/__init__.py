"""Playground page. Importing the callback modules registers them with Dash."""

from . import (  # noqa: F401
    canvas_view,
    inspector,
    network_callbacks,
    results_callbacks,
    scenario_callbacks,
)
from .layout import layout

__all__ = ["layout"]
