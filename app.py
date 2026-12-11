"""
Запуск: streamlit run app.py
"""
from __future__ import annotations

import pathlib
import random
import subprocess
import sys
import time

import pandas as pd
import streamlit as st

from core import plots
from core.benchmark import PRESETS, dp_grid, peak_kb, series_a, series_b
from core.datasets import DP_REGIMES, SEARCH_KINDS, make_dp_pair, make_search_case
from core.fasta import CATALOG, build_url, fetch_fasta
from core.needleman import Scoring, check_alignment, nw_compact, nw_naive, nw_table
from core.search import SEARCHERS, kmp_trace

st.set_page_config(page_title="ИДЗ-2: КМП + Нидлман–Вунш", layout="wide")
RESULTS = pathlib.Path("results")
RESULTS.mkdir(exist_ok=True)


def show(fig) -> None:
    st.plotly_chart(fig, use_container_width=True)


@st.cache_data(show_spinner="Скачиваю FASTA с NCBI…")
def load_fasta(acc: str, start, stop, limit: int) -> str:
    return fetch_fasta(acc, start, stop)[:limit]


# ----------------------------- сайдбар -----------------------------
with st.sidebar:
    st.header("Паспорт варианта")
    fio = st.text_input("ФИО", "Копылов Никита Евгеньевич")
    group = st.text_input("Группа", "Б06-505")
    st.caption("Вариант: **КМП (префикс-функция)** + **Нидлман–Вунш**")
    st.divider()
    st.header("Общие настройки")
    seed0 = st.number_input("Базовый seed", 0, 10**6, 42)
    repeats = st.select_slider("Повторов на точку (μ, σ)", [3, 5, 7, 10], 5)
    st.divider()
    st.header("Скоринг NW")
    sc_match = st.number_input("match", value=1, step=1)
    sc_mismatch = st.number_input("mismatch", value=-1, step=1)
    sc_gap = st.number_input("gap", value=-2, step=1)
    scoring = Scoring(int(sc_match), int(sc_mismatch), int(sc_gap))
    st.divider()
    st.header("Модификации поиска")
    overlapping = st.checkbox("Перекрывающиеся вхождения", True)
    use_wildcard = st.checkbox("Джокер '?' (только наивный)", False)

st.title("ИДЗ №2 · Поиск подстрок и 2D-ДП")
st.caption(f"{fio} · {group} · КМП + Нидлман–Вунш · формат: Streamlit")

tab1, tab2, tab3, tab4 = st.tabs(
    ["🔎 Поиск подстроки", "🧬 Нидлман–Вунш", "📊 Бенчмарки", "✅ Тесты"])

# ------------------------- Часть 1: поиск --------------------------
with tab1:
    src = st.radio("Источник данных", ["Ввести вручную", "Сгенерировать", "FASTA (NCBI)"],
                   horizontal=True, key="src1")
    if src == "Ввести вручную":
        text = st.text_input("Текст", "ATATATATGATATATA")
        pattern = st.text_input("Паттерн", "ATAT")
    elif src == "Сгенерировать":
        c1, c2, c3 = st.columns(3)
        kind = c1.selectbox("Тип данных", list(SEARCH_KINDS), format_func=SEARCH_KINDS.get)
        n = c2.number_input("N (длина текста)", 5, 200_000, 2000, step=100)
        m = c3.number_input("M (длина паттерна)", 1, 5000, 100)
        text, pattern = make_search_case(kind, int(n), int(m), random.Random(seed0))
        st.caption(f"Сгенерировано: N={len(text)}, M={len(pattern)}")
    else:
        c1, c2 = st.columns([3, 1])
        name = c1.selectbox("Реальная последовательность", list(CATALOG))
        limit = c2.number_input("Фрагмент, п.н.", 1000, 500_000, 50_000, step=1000)
        acc, start, stop = CATALOG[name]
        st.caption(f"Запрос: {build_url(acc, start, stop)}")
        try:
            text = load_fasta(acc, start, stop, int(limit))
            pattern = st.text_input("Паттерн (мотив)", text[:12])
            st.success(f"Загружено {len(text)} п.н. ({acc})")
        except Exception as exc:                        # noqa: BLE001
            st.warning(f"NCBI недоступен ({exc}); использую синтетику")
            text, pattern = make_search_case("dna", 50_000, 12, random.Random(seed0))

    algos = st.multiselect("Алгоритмы", list(SEARCHERS), default=list(SEARCHERS))
    if st.button("▶ Найти все вхождения", type="primary"):
        if not algos:
            st.warning("Выбери хотя бы один алгоритм")
        else:
            rows, occ_sets = [], {}
            for algo in algos:
                kwargs = {}
                if algo == "naive":
                    kwargs = {"overlapping": overlapping,
                              "wildcard": "?" if use_wildcard else None}
                elif algo == "kmp":
                    kwargs = {"overlapping": overlapping}
                t0 = time.perf_counter()
                occ, cmps = SEARCHERS[algo](text, pattern, **kwargs)
                dt = (time.perf_counter() - t0) * 1e3
                occ_sets[algo] = occ
                rows.append({"алгоритм": algo, "вхождений": len(occ),
                             "первые индексы": str(occ[:10]),
                             "comparisons": cmps if algo != "str.find" else "—",
                             "время, мс": round(dt, 3)})
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
            base = occ_sets.get("kmp", occ_sets.get("naive", []))
            if not use_wildcard and all(v == base for v in occ_sets.values()):
                st.success("Все алгоритмы дали одинаковый список вхождений ✔")
            st.write(f"Первые 200 индексов: {base[:200]}")

    st.subheader("Пошаговый визуализатор КМП (N ≤ 30, M ≤ 8)")
    if 0 < len(pattern) <= 8 and len(text) <= 30:
        steps, pi, occ = kmp_trace(text, pattern)
        st.write("Префикс-функция паттерна:")
        st.dataframe(pd.DataFrame({"index": range(len(pattern)),
                                   "symbol": list(pattern), "π": pi}),
                     use_container_width=True, hide_index=True)
        if steps:
            k = st.slider("Шаг", 0, len(steps) - 1, 0)
            s = steps[k]
            marker = " " * s["i"] + "^"
            st.code(f"текст   : {text}\n"
                    f"паттерн : {' ' * s['shift']}{pattern}\n"
                    f"          {marker}\n"
                    f"i={s['i']}  j={s['j']}  shift={s['shift']}  "
                    f"{'==' if s['equal'] else '!='}  → {s['note']}", language="text")
            st.caption(f"Найдено вхождений: {occ}")
            st.dataframe(pd.DataFrame(steps), use_container_width=True, height=220)
    else:
        st.info("Для визуализации возьми N ≤ 30 и M ≤ 8 (например, ATATATATGATATATA / ATAT)")

# --------------------- Часть 2: Нидлман–Вунш -----------------------
with tab2:
    src2 = st.radio("Источник пары",
                    ["Ввести вручную", "Сгенерировать", "FASTA: HBB человек/мышь"],
                    horizontal=True)
    if src2 == "Ввести вручную":
        c1, c2 = st.columns(2)
        s1 = c1.text_input("seq1", "ATGCGTTAGC").upper().strip()
        s2 = c2.text_input("seq2", "ATGAGTTAGAC").upper().strip()
    elif src2 == "Сгенерировать":
        c1, c2, c3 = st.columns(3)
        regime = c1.selectbox("Режим", list(DP_REGIMES), format_func=DP_REGIMES.get)
        L = c2.slider("L (длина обеих строк)", 2, 1500, 60)
        rate = c3.slider("Доля мутаций", 0.0, 0.5, 0.10, 0.01)
        s1, s2 = make_dp_pair(regime, L, random.Random(seed0), rate)
    else:
        L = st.slider("Длина фрагмента мРНК", 50, 600, 300)
        st.caption(build_url("NM_000518.5") + "  |  " + build_url("NM_008220.4"))
        try:
            s1 = load_fasta("NM_000518.5", None, None, L)
            s2 = load_fasta("NM_008220.4", None, None, L)
            st.success("Реальные гомологи β-глобина: человек и мышь")
        except Exception as exc:                        # noqa: BLE001
            st.warning(f"NCBI недоступен ({exc}); синтетическая пара")
            s1, s2 = make_dp_pair("mutated", L, random.Random(seed0))

    st.caption(f"|seq1|={len(s1)}, |seq2|={len(s2)} · скоринг {scoring}")
    if st.button("▶ Выровнять", type="primary", key="run_nw"):
        rows = []
        if max(len(s1), len(s2)) <= 10:
            t0 = time.perf_counter()
            score_rec, calls = nw_naive(s1, s2, scoring)
            rows.append({"версия": "наивная рекурсия", "score": score_rec, "ops": calls,
                         "время, мс": round((time.perf_counter() - t0) * 1e3, 3),
                         "пик, КБ": round(peak_kb(nw_naive, (s1, s2, scoring)), 1)})
        else:
            st.info("Наивная рекурсия отключена: L > 10 (~5.83^L вызовов)")

        t0 = time.perf_counter()
        res = nw_table(s1, s2, scoring)
        rows.append({"версия": "таблица 2D + traceback", "score": res.score, "ops": res.ops,
                     "время, мс": round((time.perf_counter() - t0) * 1e3, 3),
                     "пик, КБ": round(peak_kb(nw_table, (s1, s2, scoring)), 1)})

        t0 = time.perf_counter()
        score_c, ops_c = nw_compact(s1, s2, scoring)
        rows.append({"версия": "две строки O(min(N,M))", "score": score_c, "ops": ops_c,
                     "время, мс": round((time.perf_counter() - t0) * 1e3, 3),
                     "пик, КБ": round(peak_kb(nw_compact, (s1, s2, scoring)), 1)})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        assert check_alignment(s1, s2, res.aligned1, res.aligned2, scoring) == res.score
        assert res.score == score_c
        st.success("Скоры совпали, выравнивание валидно (снятие '-' даёт исходники) ✔")

        mid = "".join("|" if a == b and a != "-" else ("." if a != "-" and b != "-" else " ")
                      for a, b in zip(res.aligned1, res.aligned2))
        block: list[str] = []
        for p in range(0, len(res.aligned1), 80):
            block += [res.aligned1[p:p + 80], mid[p:p + 80], res.aligned2[p:p + 80], ""]
        st.code("\n".join(block), language="text")

        if max(len(s1), len(s2)) <= 150:
            show(plots.fig_dp_heatmap(res.table, res.path))
        else:
            st.info("Heatmap показывается при L ≤ 150 (иначе нечитаемо)")

# --------------------------- Бенчмарки -----------------------------
with tab3:
    st.subheader("Сетки замеров из ТЗ (μ ± σ по 5–10 сидам)")
    preset = st.radio("Пресет", ["quick", "full"], horizontal=True,
                      format_func=lambda p: "Быстрый (~2–4 мин)" if p == "quick"
                      else "Полный по ТЗ (~10–15 мин, L до 3000, таблица ~330 МБ)")
    cfg = PRESETS[preset]
    kinds = st.multiselect("Типы данных ч.1", list(SEARCH_KINDS),
                           default=["dna", "degenerate"], format_func=SEARCH_KINDS.get)
    ratio = st.checkbox("Серия A: M = N/2 (наклон 2 в log-log)", False)
    regimes = st.multiselect("Режимы ч.2", list(DP_REGIMES), default=list(DP_REGIMES),
                             format_func=DP_REGIMES.get)

    def run(fn, **kw):
        bar = st.progress(0.0, text="Старт…")
        df = fn(progress=lambda f, m: bar.progress(min(f, 1.0), text=m), **kw)
        bar.empty()
        return df

    c1, c2, c3 = st.columns(3)
    if c1.button("Серия A: T(N)"):
        st.session_state.df_a = run(series_a, sizes=cfg["n_sizes"], m=100, kinds=kinds,
                                    algos=list(SEARCHERS), repeats=repeats, seed0=seed0,
                                    ratio_mode=ratio)
        st.session_state.df_a.to_csv(RESULTS / "series_a.csv", index=False)
    if c2.button("Серия B: T(M)"):
        st.session_state.df_b = run(series_b, m_sizes=cfg["m_sizes"], n=100_000, kinds=kinds,
                                    algos=list(SEARCHERS), repeats=repeats, seed0=seed0)
        st.session_state.df_b.to_csv(RESULTS / "series_b.csv", index=False)
    if c3.button("ДП: время + память"):
        st.session_state.df_dp = run(dp_grid, lengths=cfg["dp_L"],
                                     naive_lengths=cfg["dp_naive_L"], regimes=regimes,
                                     repeats=repeats, seed0=seed0, scoring=scoring)
        st.session_state.df_dp.to_csv(RESULTS / "series_dp.csv", index=False)

    for key, fname in (("df_a", "series_a.csv"), ("df_b", "series_b.csv"),
                       ("df_dp", "series_dp.csv")):
        if key not in st.session_state and (RESULTS / fname).exists():
            st.session_state[key] = pd.read_csv(RESULTS / fname)

    if "df_a" in st.session_state:
        st.markdown("### График 1. Время поиска от N")
        for kind in st.session_state.df_a.kind.unique():
            c1, c2 = st.columns(2)
            with c1:
                show(plots.fig_time_vs_n(st.session_state.df_a, kind, loglog=False))
            with c2:
                show(plots.fig_time_vs_n(st.session_state.df_a, kind, loglog=True))
            with st.expander(f"comparisons(N), {kind}"):
                show(plots.fig_comparisons_vs_n(st.session_state.df_a, kind))
        st.dataframe(st.session_state.df_a, use_container_width=True)
        st.download_button("⬇ CSV серии A", st.session_state.df_a.to_csv(index=False),
                           "series_a.csv")

    if "df_b" in st.session_state:
        st.markdown("### График 2. Зависимость от длины паттерна M (N = 10⁵)")
        for kind in st.session_state.df_b.kind.unique():
            show(plots.fig_vs_m(st.session_state.df_b, kind))
        st.dataframe(st.session_state.df_b, use_container_width=True)

    if "df_dp" in st.session_state:
        st.markdown("### Графики 3–4. ДП: время (fitting) и память")
        for regime in st.session_state.df_dp.regime.unique():
            fig_t, info = plots.fig_dp_time(st.session_state.df_dp, regime)
            show(fig_t)
            st.json(info)
            fig_m, slopes = plots.fig_dp_memory(st.session_state.df_dp, regime)
            show(fig_m)
            st.write("Наклоны log-log (≈2 у таблицы, ≈1 у двух строк):",
                     {k: round(v, 2) for k, v in slopes.items()})
        st.dataframe(st.session_state.df_dp, use_container_width=True)
        st.download_button("⬇ CSV ДП", st.session_state.df_dp.to_csv(index=False),
                           "series_dp.csv")

# ----------------------------- Тесты -------------------------------
with tab4:
    st.subheader("Автоматические тесты (pytest)")
    if st.button("▶ Запустить pytest"):
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"],
                              capture_output=True, text=True)
        st.code(proc.stdout[-8000:] + proc.stderr[-2000:], language="text")
        if proc.returncode == 0:
            st.success("Все тесты прошли")
        else:
            st.error("Есть падения")
    st.markdown("""
Проверяются: пустые строки, паттерн длиннее текста, 1 символ, полное совпадение,
перекрытия, вырожденный случай (36 / 25 сравнений из ТЗ), 400 случайных кросс-проверок
с `str.find`, граница `comparisons ≤ 2N+M`, равенство всех трёх версий ДП,
валидность traceback, инвариант `ops = (N+1)(M+1)`, память двух строк ≪ таблицы
""")