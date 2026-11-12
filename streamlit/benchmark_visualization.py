"""Benchmark visualisation helpers for the Streamlit app.

Two public functions are exported:

* ``plot_benchmark_1d`` - line plots for a single-parameter sweep.
* ``plot_benchmark_2d`` - heatmaps for a two-parameter sweep.

Both accept the ``pd.DataFrame`` returned by
``BaselineLogLinearExperiment.run_benchmark`` and return Matplotlib figures
that can be passed directly to ``st.pyplot``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

# Groups of interest and their display colours.
# Uses the Wong (2011) colorblind-safe palette.
_GROUP_STYLES = {
    "Normal": {"color": "#0072B2", "marker": "o"},       # blue
    "Informative": {"color": "#009E73", "marker": "s"},   # bluish green
    "Stubborn": {"color": "#D55E00", "marker": "^"},      # vermillion
}

# Human-readable labels for each metric suffix.
_METRIC_LABELS = {
    "mean_final": "Mean final belief in true state",
    "fraction_converged": "Fraction of agents converged (≥ 0.9)",
    "convergence_step": "First step with mean belief ≥ 0.9\n(-1 = never converged)",
}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _aggregate_1d(df: pd.DataFrame, param: str) -> pd.DataFrame:
    """Return per-parameter-value mean and std across seeds for all metrics."""
    metric_cols = [c for c in df.columns if c not in (param, "seed")]
    agg = df.groupby(param)[metric_cols].agg(["mean", "std"]).reset_index()
    agg.columns = [
        param if c[0] == param else f"{c[0]}_{c[1]}"
        for c in agg.columns
    ]
    return agg


def _aggregate_2d(df: pd.DataFrame, p1: str, p2: str) -> dict[str, pd.DataFrame]:
    """Return pivot tables (mean across seeds) keyed by metric column name."""
    metric_cols = [c for c in df.columns if c not in (p1, p2, "seed")]
    mean_df = df.groupby([p1, p2])[metric_cols].mean().reset_index()
    pivots = {}
    for col in metric_cols:
        pivots[col] = mean_df.pivot(index=p2, columns=p1, values=col)
    return pivots


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def plot_benchmark_1d(
    df: pd.DataFrame,
    param: str,
    groups: list[str] | None = None,
    metrics: list[str] | None = None,
) -> plt.Figure:
    """Line plot of convergence metrics vs. one swept parameter.

    Args:
        df: DataFrame returned by ``run_benchmark``.
        param: Name of the swept parameter (x-axis).
        groups: Agent groups to include. Defaults to Normal and Informative.
        metrics: Metric suffixes to plot. Defaults to all three.

    Returns:
        Matplotlib Figure.
    """
    if groups is None:
        groups = ["Normal", "Informative"]
    if metrics is None:
        metrics = list(_METRIC_LABELS.keys())

    agg = _aggregate_1d(df, param)
    n_metrics = len(metrics)

    fig, axes = plt.subplots(1, n_metrics, figsize=(6 * n_metrics, 5), squeeze=False)
    axes = axes[0]

    for ax, metric in zip(axes, metrics):
        for group in groups:
            mean_col = f"{group}_{metric}_mean"
            std_col = f"{group}_{metric}_std"
            if mean_col not in agg.columns:
                continue
            style = _GROUP_STYLES.get(group, {})
            x = agg[param].values
            y = agg[mean_col].values
            yerr = agg[std_col].values if std_col in agg.columns else None

            ax.plot(x, y, label=group, color=style.get("color"), marker=style.get("marker", "o"), linewidth=2)
            if yerr is not None:
                ax.fill_between(x, y - yerr, y + yerr, alpha=0.15, color=style.get("color"))

        # Fix y-axis range to [0, 1] for probability-scale metrics.
        if metric in ("mean_final", "fraction_converged"):
            ax.set_ylim(0.0, 1.0)

        ax.set_xlabel(param.replace("_", " ").title(), fontsize=12)
        ax.set_ylabel(_METRIC_LABELS.get(metric, metric), fontsize=11)
        ax.set_title(_METRIC_LABELS.get(metric, metric), fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)

    fig.suptitle(f"Benchmark: varying '{param}'", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


def plot_benchmark_2d(
    df: pd.DataFrame,
    param1: str,
    param2: str,
    groups: list[str] | None = None,
    metrics: list[str] | None = None,
) -> plt.Figure:
    """Heatmap grid of convergence metrics for a two-parameter sweep.

    Rows = metrics, columns = agent groups.

    Args:
        df: DataFrame returned by ``run_benchmark``.
        param1: First swept parameter (x-axis of each heatmap).
        param2: Second swept parameter (y-axis of each heatmap).
        groups: Agent groups to include. Defaults to Normal and Informative.
        metrics: Metric suffixes to plot. Defaults to mean_final and fraction_converged.

    Returns:
        Matplotlib Figure.
    """
    if groups is None:
        groups = ["Normal", "Informative"]
    if metrics is None:
        metrics = ["mean_final", "fraction_converged"]

    pivots = _aggregate_2d(df, param1, param2)

    n_rows = len(metrics)
    n_cols = len(groups)

    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(5.5 * n_cols, 4.5 * n_rows),
        squeeze=False,
    )

    for row_idx, metric in enumerate(metrics):
        for col_idx, group in enumerate(groups):
            ax = axes[row_idx][col_idx]
            col_name = f"{group}_{metric}"
            if col_name not in pivots:
                ax.set_visible(False)
                continue

            pivot = pivots[col_name]

            # Replace -1 (never converged) with NaN for heatmaps.
            data = pivot.values.astype(float).copy()
            if metric == "convergence_step":
                data[data < 0] = np.nan

            # Fix colorbar to [0, 1] for probability-scale metrics;
            # use data range for convergence_step.
            # Both colormaps are perceptually uniform and colorblind-safe.
            if metric in ("mean_final", "fraction_converged"):
                vmin, vmax = 0.0, 1.0
                cmap = "viridis"          # dark-to-light, safe for all CVD types
            else:
                vmin = float(np.nanmin(data)) if not np.all(np.isnan(data)) else 0.0
                vmax = float(np.nanmax(data)) if not np.all(np.isnan(data)) else 1.0
                cmap = "cividis_r"        # lower step count = better; also CVD-safe

            norm = Normalize(vmin=vmin, vmax=vmax)
            im = ax.imshow(
                data,
                aspect="auto",
                origin="lower",
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            # Axis ticks.
            x_vals = pivot.columns.values
            y_vals = pivot.index.values
            n_xticks = min(6, len(x_vals))
            n_yticks = min(6, len(y_vals))

            xtick_pos = np.linspace(0, len(x_vals) - 1, n_xticks, dtype=int)
            ytick_pos = np.linspace(0, len(y_vals) - 1, n_yticks, dtype=int)

            ax.set_xticks(xtick_pos)
            ax.set_xticklabels([f"{x_vals[i]:.2g}" for i in xtick_pos], fontsize=9)
            ax.set_yticks(ytick_pos)
            ax.set_yticklabels([f"{y_vals[i]:.2g}" for i in ytick_pos], fontsize=9)

            if row_idx == n_rows - 1:
                ax.set_xlabel(param1.replace("_", " ").title(), fontsize=11)
            if col_idx == 0:
                ax.set_ylabel(param2.replace("_", " ").title(), fontsize=11)

            ax.set_title(
                f"{group} — {_METRIC_LABELS.get(metric, metric)}",
                fontsize=11,
                fontweight="bold",
            )

    fig.suptitle(
        f"Phase diagram: '{param1}' x '{param2}'",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


def plot_benchmark(
    df: pd.DataFrame,
    param_names: list[str],
    groups: list[str] | None = None,
) -> plt.Figure:
    """Dispatch to the appropriate 1-D or 2-D plot function.

    Args:
        df: DataFrame returned by ``run_benchmark``.
        param_names: 1 or 2 parameter names.
        groups: Agent groups to include.

    Returns:
        Matplotlib Figure.
    """
    if len(param_names) == 1:
        return plot_benchmark_1d(df, param_names[0], groups=groups)
    elif len(param_names) == 2:
        return plot_benchmark_2d(df, param_names[0], param_names[1], groups=groups)
    else:
        raise ValueError("param_names must have length 1 or 2.")
