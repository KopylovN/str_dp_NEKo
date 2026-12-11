"""Замеры: perf_counter без генерации данных + tracemalloc в отдельный прогон"""
from __future__ import annotations

import random
import statistics
import time
import tracemalloc
from typing import Callable, Sequence

import pandas as pd

from core.datasets import make_dp_pair, make_search_case
from core.needleman import DEFAULT, DP_ALGOS
from core.search import SEARCHERS

PRESETS: dict[str, dict] = {
    "quick": {"n_sizes": [1_000, 5_000, 10_000, 50_000, 100_000],
              "m_sizes": [10, 50, 100, 500, 1_000],
              "dp_naive_L": [4, 5, 6, 7, 8],
              "dp_L": [50, 100, 250, 500, 1_000]},
    "full": {"n_sizes": [1_000, 5_000, 10_000, 50_000, 100_000, 300_000, 500_000],
             "m_sizes": [10, 50, 100, 500, 1_000, 5_000],
             "dp_naive_L": [4, 5, 6, 7, 8, 9, 10],
             "dp_L": [50, 100, 250, 500, 1_000, 2_000, 3_000]},
}

NAIVE_MAX_N = 20_000      # наивный поиск на A…AB - только N <= 2e4
NAIVE_MAX_M = 300         # серия Б, вырожденный случай - M <= 300
NAIVE_MAX_L = 10          # наивная рекурсия NW - L <= 10


def peak_kb(fn: Callable, args: tuple) -> float:
    """Пиковая дополнительная память (КБ) по tracemalloc"""
    if tracemalloc.is_tracing():
        tracemalloc.stop()
    tracemalloc.start()
    try:
        fn(*args)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak / 1024.0


def measure(fn: Callable, arg_factory: Callable[[int], tuple],
            seeds: Sequence[int], memory: bool = True) -> dict:
    """mu/sigma времени по seeds, счётчик операций, пик памяти"""
    times: list[float] = []
    ops: list[int] = []
    for s in seeds:
        args = arg_factory(s)                      # в замер не входит
        t0 = time.perf_counter()
        res = fn(*args)
        times.append((time.perf_counter() - t0) * 1e3)
        ops.append(res[-1] if isinstance(res, tuple) else 0)
    return {
        "time_ms": statistics.fmean(times),
        "time_std": statistics.stdev(times) if len(times) > 1 else 0.0,
        "ops": statistics.fmean(ops),
        "peak_kb": peak_kb(fn, arg_factory(seeds[0])) if memory else float("nan"),
        "repeats": len(seeds),
    }


def _seeds(repeats: int, seed0: int) -> list[int]:
    return [seed0 + 101 * i for i in range(repeats)]


def series_a(*, sizes, m, kinds, algos, repeats, seed0=42, ratio_mode=False,
             progress=None) -> pd.DataFrame:
    """Серия А: T(N) при фиксированном M (или M = N/2 при ratio_mode)"""
    tasks = [(k, n, a) for k in kinds for n in sizes for a in algos]
    rows = []
    for idx, (kind, n, algo) in enumerate(tasks):
        mm = max(1, n // 2) if ratio_mode else m
        skip = algo == "naive" and kind == "degenerate" and n > NAIVE_MAX_N
        if mm <= n and not skip:
            stats = measure(SEARCHERS[algo],
                            lambda s: make_search_case(kind, n, mm, random.Random(s)),
                            _seeds(repeats, seed0))
            rows.append({"series": "A", "kind": kind, "algo": algo,
                         "N": n, "M": mm, **stats})
        if progress:
            progress((idx + 1) / len(tasks), f"Серия A: {kind}, N={n}, {algo}")
    return pd.DataFrame(rows)


def series_b(*, m_sizes, n, kinds, algos, repeats, seed0=42, progress=None) -> pd.DataFrame:
    """Серия Б: T(M) и comparisons(M) при фиксированном N"""
    tasks = [(k, m, a) for k in kinds for m in m_sizes for a in algos]
    rows = []
    for idx, (kind, m, algo) in enumerate(tasks):
        skip = algo == "naive" and kind == "degenerate" and m > NAIVE_MAX_M
        if m <= n and not skip:
            stats = measure(SEARCHERS[algo],
                            lambda s: make_search_case(kind, n, m, random.Random(s)),
                            _seeds(repeats, seed0))
            rows.append({"series": "B", "kind": kind, "algo": algo,
                         "N": n, "M": m, **stats})
        if progress:
            progress((idx + 1) / len(tasks), f"Серия B: {kind}, M={m}, {algo}")
    return pd.DataFrame(rows)


def dp_grid(*, lengths, naive_lengths, regimes, repeats, seed0=42,
            scoring=DEFAULT, progress=None) -> pd.DataFrame:
    """2D-ДП: рекурсия (L <= 10) против таблицы и двух строк (L до 3000)"""
    tasks = [(r, L, a) for r in regimes for a in DP_ALGOS
             for L in (naive_lengths if a == "naive_rec" else lengths)
             if a != "naive_rec" or L <= NAIVE_MAX_L]
    rows = []
    for idx, (regime, L, algo) in enumerate(tasks):
        stats = measure(DP_ALGOS[algo],
                        lambda s: (*make_dp_pair(regime, L, random.Random(s)), scoring),
                        _seeds(repeats, seed0))
        rows.append({"series": "DP", "regime": regime, "algo": algo, "L": L, **stats})
        if progress:
            progress((idx + 1) / len(tasks), f"ДП: {regime}, L={L}, {algo}")
    return pd.DataFrame(rows)