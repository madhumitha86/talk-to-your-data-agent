"""Turn a ChartSpec from the agent into a Plotly figure."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .tools import ChartSpec

# Colorblind-checked categorical palette, always assigned in this fixed order.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
MAX_SERIES = len(PALETTE)


def build_figure(spec: ChartSpec, df: pd.DataFrame) -> go.Figure:
    df = df.copy()
    color = spec.color or None
    if color and df[color].nunique() > MAX_SERIES:
        # More series than distinguishable colors: keep the biggest ones, fold the rest into "Other".
        top = df.groupby(color)[spec.y].sum().nlargest(MAX_SERIES - 1).index
        df[color] = df[color].where(df[color].isin(top), "Other")
        df = df.groupby([spec.x, color], as_index=False)[spec.y].sum()

    common = dict(color_discrete_sequence=PALETTE, title=spec.title)
    if spec.chart_type == "line":
        fig = px.line(df, x=spec.x, y=spec.y, color=color, markers=len(df) <= 40, **common)
        fig.update_traces(line_width=2)
        fig.update_layout(hovermode="x unified")
    elif spec.chart_type == "scatter":
        fig = px.scatter(df, x=spec.x, y=spec.y, color=color, **common)
        fig.update_traces(marker_size=9)
    elif spec.chart_type == "pie":
        fig = px.pie(df, names=spec.x, values=spec.y, **common)
    elif spec.chart_type == "horizontal_bar":
        fig = px.bar(df, x=spec.y, y=spec.x, color=color, orientation="h", **common)
        fig.update_yaxes(autorange="reversed", title=None)  # keep the SQL's ranking order top to bottom
    else:
        fig = px.bar(df, x=spec.x, y=spec.y, color=color, **common)

    fig.update_layout(
        margin=dict(l=10, r=10, t=50, b=10),
        legend_title_text=None,
        bargap=0.25,
        showlegend=bool(color) or spec.chart_type == "pie",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)")
    return fig
