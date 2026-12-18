"""Publication-quality matplotlib charts for evaluation, ablation, and ML metrics."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Clean consistent palette matching dashboard theme
COLORS = ["#64748B", "#2563EB", "#059669", "#D97706", "#7C3AED"]


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94A3B8")
    ax.set_axisbelow(True)


def plot_method_comparison(comp_df: pd.DataFrame, currency_symbol: str = "₹") -> plt.Figure:
    """2x2 comparison chart across Distance, Travel Time, Fuel, and Delivery Cost."""
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.8), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    methods = comp_df["Method"].tolist()
    short_labels = [
        m.replace(" (Proposed AI)", "\n(Proposed AI)")
        .replace(" (ML Times)", "\n(ML Times)")
        .replace("Nearest-Neighbor", "Nearest-\nNeighbor")
        for m in methods
    ]
    bar_colors = COLORS[: len(methods)]

    specs = [
        ("Distance (km)", "Total Distance (km)", axes[0, 0]),
        ("Travel Time (min)", "Total Travel Time (min)", axes[0, 1]),
        ("Fuel (L)", "Estimated Fuel (Litres)", axes[1, 0]),
        ("Total Cost", f"Total Delivery Cost ({currency_symbol})", axes[1, 1]),
    ]

    for col, title, ax in specs:
        vals = comp_df[col].to_numpy(dtype=float)
        bars = ax.bar(short_labels, vals, color=bar_colors, width=0.58, edgecolor="white", linewidth=1.2)
        ax.set_title(title, fontsize=11, fontweight="bold", color="#0F172A", pad=10)
        _style_ax(ax)
        ymax = float(np.max(vals)) if len(vals) else 1.0
        ax.set_ylim(0, ymax * 1.22)
        for bar, val in zip(bars, vals):
            fmt = f"{val:,.0f}" if col == "Total Cost" else f"{val:,.1f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + ymax * 0.03,
                fmt,
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )
        ax.tick_params(axis="x", labelsize=8.5, colors="#334155")
        ax.tick_params(axis="y", labelsize=8.5, colors="#475569")

    plt.tight_layout(pad=2.0)
    return fig


def plot_cost_breakdown(comp_df: pd.DataFrame, currency_symbol: str = "₹") -> plt.Figure:
    """Stacked bar chart showing Fuel, Driver, and Fixed cost components."""
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    methods = [m.replace(" (", "\n(") for m in comp_df["Method"].tolist()]
    fuel = comp_df["Fuel Cost"].to_numpy(dtype=float)
    driver = comp_df["Driver Cost"].to_numpy(dtype=float)
    fixed = comp_df["Fixed Cost"].to_numpy(dtype=float)

    ax.bar(methods, fuel, label="Fuel Cost", color="#F59E0B", width=0.52)
    ax.bar(methods, driver, bottom=fuel, label="Driver Wage", color="#3B82F6", width=0.52)
    ax.bar(methods, fixed, bottom=fuel + driver, label="Fixed Vehicle Cost", color="#10B981", width=0.52)

    totals = fuel + driver + fixed
    ymax = float(np.max(totals)) if len(totals) else 1.0
    ax.set_ylim(0, ymax * 1.22)
    for i, t in enumerate(totals):
        ax.text(i, t + ymax * 0.025, f"{currency_symbol}{t:,.0f}", ha="center", fontweight="bold", fontsize=9)

    ax.set_title(f"Delivery Cost Breakdown ({currency_symbol})", fontsize=11, fontweight="bold", color="#0F172A")
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)
    _style_ax(ax)
    plt.tight_layout()
    return fig


def plot_improvement_pct(comp_df: pd.DataFrame) -> plt.Figure:
    """Grouped bar chart of % improvement over Naive Nearest-Neighbor baseline."""
    non_base = comp_df[comp_df["Method"] != "Naive Nearest-Neighbor"].copy()
    fig, ax = plt.subplots(figsize=(8.2, 4.0), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    if non_base.empty:
        ax.text(0.5, 0.5, "No comparison methods available", ha="center", va="center")
        return fig

    metrics = [
        ("Dist Impr. (%)", "Distance"),
        ("Time Impr. (%)", "Travel Time"),
        ("Fuel Impr. (%)", "Fuel"),
        ("Cost Impr. (%)", "Total Cost"),
    ]
    x = np.arange(len(metrics))
    width = 0.34 if len(non_base) == 2 else 0.25

    for idx, (_, row) in enumerate(non_base.iterrows()):
        vals = [float(row[col]) for col, _ in metrics]
        offset = (idx - (len(non_base) - 1) / 2) * width
        color = "#2563EB" if "OR-Tools" in row["Method"] else "#059669"
        bars = ax.bar(x + offset, vals, width=width, label=row["Method"], color=color)
        for b, v in zip(bars, vals):
            y_off = 0.6 if v >= 0 else -1.8
            ax.text(b.get_x() + b.get_width() / 2, v + y_off, f"{v:+.1f}%", ha="center", fontsize=8, fontweight="bold")

    ax.axhline(0, color="#334155", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], fontsize=9.5)
    ax.set_ylabel("% Improvement vs. Naive (higher = better)", fontsize=9)
    ax.set_title("Percentage Savings Over Naive Nearest-Neighbor Baseline", fontsize=11, fontweight="bold", color="#0F172A")
    ax.legend(frameon=False, fontsize=8.5)
    _style_ax(ax)
    plt.tight_layout()
    return fig


def plot_ga_convergence(history: list[float]) -> plt.Figure:
    """Line plot showing Hybrid GA multi-objective score convergence across generations."""
    fig, ax = plt.subplots(figsize=(7.6, 3.4), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    gens = list(range(len(history)))
    ax.plot(gens, history, color="#059669", linewidth=2.3, label="Best Fitness Score")
    ax.fill_between(gens, history, min(history) * 0.985, color="#059669", alpha=0.10)
    ax.set_xlabel("Generation", fontsize=9.5)
    ax.set_ylabel("Weighted Multi-Objective Score", fontsize=9.5)
    ax.set_title("Hybrid GA Convergence Curve", fontsize=11, fontweight="bold", color="#0F172A")
    ax.grid(linestyle="--", alpha=0.35, color="#94A3B8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


def plot_ml_diagnostics(metadata: dict) -> plt.Figure:
    """Side-by-side Actual vs Predicted scatter + Feature Importances."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    sc = metadata["scatter_sample"]
    actual = np.asarray(sc["actual_min"])
    pred = np.asarray(sc["predicted_min"])
    ff = np.asarray(sc["freeflow_min"])

    ax1.scatter(actual, ff, alpha=0.35, s=16, color="#94A3B8", label="Static Free-Flow")
    ax1.scatter(actual, pred, alpha=0.58, s=20, color="#2563EB", label=metadata["model_name"])
    lim = float(max(actual.max(), pred.max(), ff.max())) * 1.05
    ax1.plot([0, lim], [0, lim], "r--", linewidth=1.3, label="Perfect Prediction")
    ax1.set_xlim(0, lim)
    ax1.set_ylim(0, lim)
    ax1.set_xlabel("Actual Travel Time (min)", fontsize=9.5)
    ax1.set_ylabel("Predicted Travel Time (min)", fontsize=9.5)
    ax1.set_title("Actual vs. Predicted Segment Travel Time", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax1.legend(frameon=False, fontsize=8)
    _style_ax(ax1)

    fi = metadata["feature_importance"]
    feats = list(fi.keys())[::-1]
    vals = [fi[f] for f in feats]
    ax2.barh(feats, vals, color="#059669", height=0.62)
    ax2.set_xlabel("Importance Score", fontsize=9.5)
    ax2.set_title("ML Feature Importance", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35, color="#94A3B8")
    plt.tight_layout(pad=2.0)
    return fig


def plot_diurnal_curve(metadata: dict) -> plt.Figure:
    """Plot predicted congestion multiplier across 24 hours."""
    fig, ax = plt.subplots(figsize=(9.5, 3.5), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")
    hours = list(range(24))
    palette = {"Weekday - Clear": "#2563EB", "Weekday - Rain": "#DC2626", "Weekend - Clear": "#059669"}

    for label, vals in metadata["diurnal_curve"].items():
        ax.plot(hours, vals, marker="o", markersize=4, linewidth=2.1, label=label, color=palette.get(label, "#475569"))

    ax.axhline(1.0, color="#64748B", linestyle=":", linewidth=1.0, label="Free-Flow (1.0x)")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], fontsize=8.5)
    ax.set_ylabel("Travel Time Multiplier", fontsize=9.5)
    ax.set_title("Learned Urban Congestion Profile by Hour & Weather", fontsize=10.5, fontweight="bold", color="#0F172A")
    ax.legend(frameon=False, fontsize=8.5, ncol=2)
    _style_ax(ax)
    plt.tight_layout()
    return fig


def plot_ablation(ablation_df: pd.DataFrame) -> plt.Figure:
    """Visual comparison of Without ML vs With ML prediction under realized traffic."""
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8), dpi=120)
    fig.patch.set_facecolor("#FFFFFF")

    labels = ["Without ML\n(Free-Flow)", "With ML\n(XGBoost)"]
    colors = ["#94A3B8", "#059669"]

    specs = [
        ("ETA Error (%)", "ETA Prediction Error (%)", axes[0]),
        ("Late Stops", "Late Deliveries (# Stops)", axes[1]),
        ("On-Time (%)", "On-Time Delivery Rate (%)", axes[2]),
    ]
    for col, title, ax in specs:
        vals = ablation_df[col].to_numpy(dtype=float)
        bars = ax.bar(labels, vals, color=colors, width=0.52)
        ymax = max(float(np.max(vals)), 1.0)
        ax.set_ylim(0, ymax * 1.25)
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A")
        for b, v in zip(bars, vals):
            fmt = f"{v:.1f}%" if "%" in col else f"{v:.0f}"
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.03, fmt, ha="center", fontweight="bold", fontsize=9.5)
        _style_ax(ax)
    plt.tight_layout(pad=2.0)
    return fig
