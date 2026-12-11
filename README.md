# ИДЗ №2 - поиск подстрок (КМП) и глобальное выравнивание (Нидлман–Вунш)

Копылов Никита, Б06-505

Наивный поиск O(N·M) + КМП через префикс-функцию O(N+M)

Нидлман–Вунш (match=+1, mismatch=−1, gap=−2):
наивная рекурсия, таблица 2D с восстановлением ответа, сжатое ДП на двух строках

Формат - Streamlit + реальные FASTA NCBI

## Установка и запуск

```bash 

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q
streamlit run app.py                                # http://localhost:8501

```

## Бенчмарки

```bash

python scripts/run_benchmarks.py --preset quick --repeats 5   # ~2–4 мин
python scripts/run_benchmarks.py --preset full  --repeats 5   # ~10–15 мин, L до 3000

```

Сырые данные: `results/*.csv`, интерактивные графики: `results/figures/*.html`

## Реальные данные
python scripts/fetch_data.py        # качает все 5 FASTA в data_cache/

**Офлайн-режим:** если сеть недоступна скачанные файлы кидаем в
`data_cache/` под именами:
NC_000913.3_1_500000.fasta
NC_001416.1_full_.fasta
NC_045512.2_full_.fasta
NM_000518.5_full_.fasta
NM_008220.4_full_.fasta

## Методология замеров
Время - `time.perf_counter()`, генерация строк вне замера

Память - `tracemalloc`, отдельный прогон

5–10 повторов на разных сидах, фиксируются μ и σ (errorbar на графиках)

Ограничения ТЗ: наивный поиск на A…AB при N ≤ 2·10⁴ (серия A) и M ≤ 300 (серия Б), в наивной рекурсии NW - L ≤ 10