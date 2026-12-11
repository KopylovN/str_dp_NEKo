"""4 серии графиков: T(N), T(M), ДП-время+fitting, ДП-память"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.fitting import fit_exp, fit_power2, loglog_slope

COLORS = {"naive": "#d62728", "kmp": "#1f77b4", "str.find": "#2ca02c",
          "naive_rec": "#d62728", "table_2d": "#1f77b4", "two_rows": "#2ca02c"}
LABELS = {"naive": "Наивный O(N·M)", "kmp": "КМП O(N+M)", "str.find": "str.find (C)",
          "naive_rec": "Наивная рекурсия", "table_2d": "Таблица 2D O(L²)",
          "two_rows": "Две строки O(L)"}


def _style(fig, title, xlab, ylab, logx=False, logy=False):
    fig.update_layout(title=title, template="plotly_white", hovermode="x unified",
                      legend=dict(orientation="h", y=-0.28), height=520,
                      margin=dict(l=60, r=30, t=60, b=60))
    fig.update_xaxes(title_text=xlab, showgrid=True, gridcolor="lightgray",
                     type="log" if logx else "linear")
    fig.update_yaxes(title_text=ylab, showgrid=True, gridcolor="lightgray",
                     type="log" if logy else "linear")
    return fig


def _add(fig, d, xcol, ycol, errcol, algo, dash=None, secondary=None, name=None):
    d = d.sort_values(xcol)
    trace = go.Scatter(
        x=d[xcol], y=d[ycol], mode="lines+markers",
        name=name or LABELS.get(algo, algo),
        line=dict(color=COLORS.get(algo), dash=dash),
        error_y=dict(type="data", array=d[errcol], visible=True) if errcol else None,
    )
    fig.add_trace(trace, secondary_y=secondary)


def fig_time_vs_n(df: pd.DataFrame, kind: str, loglog: bool) -> go.Figure:
    """График 1: время поиска от длины текста N (линейно и log-log)"""
    d = df[df.kind == kind]
    fig = go.Figure()
    for algo in ("naive", "kmp", "str.find"):
        dd = d[d.algo == algo]
        if not dd.empty:
            _add(fig, dd, "N", "time_ms", "time_std", algo)
    scale = "log-log" if loglog else "линейный"
    return _style(fig, f"График 1. T(N), {kind} ({scale})",
                  "Длина текста N, (символов)", "Время T(N), (мс)", loglog, loglog)


def fig_comparisons_vs_n(df: pd.DataFrame, kind: str) -> go.Figure:
    """Дополнение к графику 1: comparisons(N) и теорграница 2N+M"""
    d = df[(df.kind == kind) & (df.algo != "str.find")]
    fig = go.Figure()
    for algo in ("naive", "kmp"):
        dd = d[d.algo == algo]
        if not dd.empty:
            _add(fig, dd, "N", "ops", None, algo)
    if not d.empty:
        xs = np.sort(d.N.unique())
        m = float(d.M.iloc[0])
        fig.add_trace(go.Scatter(x=xs, y=2 * xs + m, mode="lines",
                                 name="граница 2N+M", line=dict(dash="dash", color="gray")))
    return _style(fig, f"Сравнения символов vs N, {kind}",
                  "Длина текста N, (символов)", "comparisons, (шт.)", True, True)


def fig_vs_m(df: pd.DataFrame, kind: str) -> go.Figure:
    """График 2: T(M) слева, comparisons(M) справа - две оси Y"""
    d = df[df.kind == kind]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for algo in ("naive", "kmp", "str.find"):
        dd = d[d.algo == algo]
        if not dd.empty:
            _add(fig, dd, "M", "time_ms", "time_std", algo, secondary=False)
    for algo in ("naive", "kmp"):
        dd = d[d.algo == algo]
        if not dd.empty:
            _add(fig, dd, "M", "ops", None, algo, dash="dot", secondary=True,
                 name=f"comparisons {LABELS[algo]}")
    n_val = int(d.N.iloc[0]) if not d.empty else 0
    _style(fig, f"График 2. T(M) и comparisons(M), N={n_val}, {kind}",
           "Длина паттерна M, (символов)", "Время T(M), (мс)")
    fig.update_yaxes(title_text="comparisons, (шт.)", secondary_y=True, showgrid=False)
    return fig


def fig_dp_time(df: pd.DataFrame, regime: str) -> tuple[go.Figure, dict]:
    """График 3: экспонента против полинома, полулог Y + fitting"""
    d = df[df.regime == regime]
    fig, info = go.Figure(), {}
    for algo in ("naive_rec", "table_2d", "two_rows"):
        dd = d[d.algo == algo].sort_values("L")
        if dd.empty:
            continue
        _add(fig, dd, "L", "time_ms", "time_std", algo)
        L, t = dd.L.to_numpy(float), dd.time_ms.to_numpy(float)
        xs = np.linspace(L.min(), L.max(), 200)
        if len(L) >= 3 and algo == "naive_rec":
            c0, a, r2 = fit_exp(L, t)
            fig.add_trace(go.Scatter(x=xs, y=c0 * a ** xs, mode="lines",
                                     name=f"fit {c0:.2g}·{a:.2f}^L (R²={r2:.3f})",
                                     line=dict(dash="dash", color=COLORS[algo])))
            info["exp"] = {"c0": c0, "a": a, "r2": r2}
        elif len(L) >= 3:
            c, r2 = fit_power2(L, t)
            fig.add_trace(go.Scatter(x=xs, y=c * xs ** 2, mode="lines",
                                     name=f"fit c·L², c={c:.3g} мс (R²={r2:.3f}) [{algo}]",
                                     line=dict(dash="dash", color=COLORS[algo])))
            info[algo] = {"c": c, "r2": r2}
    _style(fig, f"График 3. ДП: экспонента против полинома ({regime})",
           "Длина строк L, (символов)", "Время T(L), (мс) — log", False, True)
    return fig, info


def fig_dp_memory(df: pd.DataFrame, regime: str) -> tuple[go.Figure, dict]:
    """График 4: пиковая память tracemalloc, log-log"""
    d = df[df.regime == regime]
    fig, info = go.Figure(), {}
    for algo in ("table_2d", "two_rows", "naive_rec"):
        dd = d[d.algo == algo].dropna(subset=["peak_kb"]).sort_values("L")
        if dd.empty:
            continue
        _add(fig, dd, "L", "peak_kb", None, algo)
        if len(dd) >= 3:
            info[algo] = loglog_slope(dd.L, dd.peak_kb)
    _style(fig, f"График 4. Пиковая память tracemalloc ({regime}), log-log",
           "Длина строк L, (символов)", "Пиковая доп. память M_peak, (КБ)", True, True)
    return fig, info


def fig_dp_heatmap(table: list[list[int]], path: list[tuple[int, int]]) -> go.Figure:
    """Тепловая карта таблицы ДП с подсветкой оптимального обратного пути"""
    fig = go.Figure(go.Heatmap(z=table, colorscale="Viridis",
                               colorbar=dict(title="score"),
                               hovertemplate="i=%{y}, j=%{x}, D=%{z}<extra></extra>"))
    fig.add_trace(go.Scatter(x=[j for _, j in path], y=[i for i, _ in path],
                             mode="lines+markers", name="traceback",
                             line=dict(color="red", width=2), marker=dict(size=4)))
    fig.update_yaxes(autorange="reversed", title_text="i (префикс seq1)")
    fig.update_xaxes(title_text="j (префикс seq2)")
    fig.update_layout(template="plotly_white", height=560,
                      title="Таблица Нидлмана–Вунша и оптимальный путь")
    return fig