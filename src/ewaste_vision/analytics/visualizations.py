"""Interactive Plotly charts for the Analytics Dashboard."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def build_category_chart(category_counts: dict[str, int]) -> go.Figure:
    """Create a horizontal bar chart of detected e-waste categories."""
    if not category_counts:
        return go.Figure()
    df = pd.DataFrame(
        [{"Category": k, "Count": v} for k, v in category_counts.items()]
    ).sort_values("Count", ascending=True)
    fig = px.bar(
        df,
        x="Count",
        y="Category",
        orientation="h",
        title="Detected E-Waste Category Distribution",
        color_discrete_sequence=["#16a34a"],
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20}, height=340)
    return fig


def build_confidence_histogram(detections: list[dict[str, Any]]) -> go.Figure:
    """Create a histogram of detection confidence scores."""
    if not detections:
        return go.Figure()
    df = pd.DataFrame(
        [{"Confidence": float(d.get("confidence", 0.0))} for d in detections]
    )
    fig = px.histogram(
        df,
        x="Confidence",
        nbins=10,
        range_x=[0, 1],
        title="Confidence Score Distribution",
        color_discrete_sequence=["#0ea5e9"],
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20}, height=340)
    return fig


def build_source_chart(source_counts: dict[str, int]) -> go.Figure:
    """Create a bar chart of contributing model/inference sources."""
    if not source_counts:
        return go.Figure()
    df = pd.DataFrame(
        [{"Source": k, "Detections": v} for k, v in source_counts.items()]
    ).sort_values("Detections", ascending=False)
    fig = px.bar(
        df,
        x="Source",
        y="Detections",
        title="Detection Source Distribution",
        color_discrete_sequence=["#059669"],
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20}, height=340)
    return fig


def build_history_trend_chart(sessions: list[dict[str, Any]]) -> go.Figure:
    """Create a line chart of historical detected object counts across stored sessions."""
    if not sessions:
        return go.Figure()
    ordered = list(reversed(sessions))
    df = pd.DataFrame(
        [
            {
                "Session": f"{s['created_at']} ({s['session_id']})",
                "Objects Detected": int(s.get("object_count", 0)),
                "Filename": s.get("image_filename", ""),
            }
            for s in ordered
        ]
    )
    fig = px.line(
        df,
        x="Session",
        y="Objects Detected",
        markers=True,
        hover_data=["Filename"],
        title="Historical Detection Trends (Stored SQLite Sessions)",
        color_discrete_sequence=["#16a34a"],
    )
    fig.update_layout(margin={"l": 20, "r": 20, "t": 45, "b": 20}, height=320)
    return fig
