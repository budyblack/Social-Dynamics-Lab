"""Visual identity: colours, colour scales and the Plotly template.

Role colours are the first three slots of a CVD-validated categorical palette
(validated all-pairs); ``regular`` uses a neutral grey as the baseline group.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from ..core.roles import INFORMED, MISINFORMED, REGULAR, STUBBORN

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8d8b85"
GRID = "#e6e5e0"
EDGE = "#c9c7c0"

ROLE_COLORS: dict[str, str] = {
    REGULAR: "#9a9890",
    INFORMED: "#2a78d6",
    STUBBORN: "#eb6834",
    MISINFORMED: "#b2df8a",
}
# Aggregate "all non-stubborn agents" series: a dark neutral, distinct from every role colour
# (OKLab ΔE ≥ 26 against each role under normal, protan, deutan and tritan vision).
ALL_COLOR = "#3b3a36"
# Accent (links, active controls) and single-series curves such as a distribution's density.
ACCENT = "#2a78d6"

# Diverging (scalar opinions 0 ↔ 1, neutral grey midpoint) and sequential (belief in truth).
OPINION_SCALE = [
    [0.0, "#1c5cab"], [0.25, "#86b6ef"], [0.5, "#f0efec"], [0.75, "#f19a99"], [1.0, "#c0302f"],
]
BELIEF_SCALE = [[0.0, "#e8f1fd"], [0.35, "#86b6ef"], [0.7, "#2a78d6"], [1.0, "#0d366b"]]
DENSITY_SCALE = [[0.0, SURFACE], [0.15, "#cde2fb"], [0.5, "#3987e5"], [1.0, "#0d366b"]]


def color_scale(kind: str) -> list[list]:
    return BELIEF_SCALE if kind == "belief" else OPINION_SCALE


pio.templates["lab"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, system-ui, -apple-system, Segoe UI, sans-serif",
                  size=12, color=TEXT_SECONDARY),
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=dict(l=56, r=16, t=40, b=48),
        xaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks=""),
        yaxis=dict(gridcolor=GRID, linecolor=GRID, zeroline=False, ticks=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, font=dict(color=TEXT_PRIMARY)),
        hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(color=TEXT_PRIMARY)),
        title=dict(font=dict(size=14, color=TEXT_PRIMARY), x=0, xanchor="left"),
    )
)
pio.templates.default = "lab"
