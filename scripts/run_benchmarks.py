"""CLI-прогон всех сеток: results/*.csv + results/figures/*.html"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core import plots                                
from core.benchmark import PRESETS, dp_grid, series_a, series_b 
from core.datasets import DP_REGIMES, SEARCH_KINDS      
from core.search import SEARCHERS                        


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=["quick", "full"], default="quick")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = PRESETS[args.preset]
    out = pathlib.Path("results")
    (out / "figures").mkdir(parents=True, exist_ok=True)

    def log(frac: float, msg: str) -> None:
        print(f"\r{frac:6.1%} {msg}", end="", flush=True)

    a = series_a(sizes=cfg["n_sizes"], m=100, kinds=list(SEARCH_KINDS),
                 algos=list(SEARCHERS), repeats=args.repeats, seed0=args.seed, progress=log)
    a.to_csv(out / "series_a.csv", index=False)

    b = series_b(m_sizes=cfg["m_sizes"], n=100_000, kinds=list(SEARCH_KINDS),
                 algos=list(SEARCHERS), repeats=args.repeats, seed0=args.seed, progress=log)
    b.to_csv(out / "series_b.csv", index=False)

    dp = dp_grid(lengths=cfg["dp_L"], naive_lengths=cfg["dp_naive_L"],
                 regimes=list(DP_REGIMES), repeats=args.repeats, seed0=args.seed, progress=log)
    dp.to_csv(out / "series_dp.csv", index=False)

    for kind in SEARCH_KINDS:
        plots.fig_time_vs_n(a, kind, False).write_html(out / f"figures/1_time_N_{kind}.html")
        plots.fig_time_vs_n(a, kind, True).write_html(out / f"figures/1_time_N_{kind}_loglog.html")
        plots.fig_comparisons_vs_n(a, kind).write_html(out / f"figures/1_cmp_N_{kind}.html")
        plots.fig_vs_m(b, kind).write_html(out / f"figures/2_time_M_{kind}.html")

    for regime in DP_REGIMES:
        fig, info = plots.fig_dp_time(dp, regime)
        fig.write_html(out / f"figures/3_dp_time_{regime}.html")
        print(f"\nfitting {regime}: {info}")
        fig, slopes = plots.fig_dp_memory(dp, regime)
        fig.write_html(out / f"figures/4_dp_memory_{regime}.html")
        print(f"log-log slopes {regime}: {slopes}")

    print("\nГотово: results/")


if __name__ == "__main__":
    main()