"""Реальные последовательности NCBI RefSeq через urllib """
from __future__ import annotations

import pathlib
import time
import urllib.error
import urllib.request
from urllib.parse import urlencode

EFFECT = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

CATALOG: dict[str, tuple[str, int | None, int | None]] = {
    "E. coli K-12 MG1655 (NC_000913.3), фрагмент": ("NC_000913.3", 1, 500_000),
    "Бактериофаг λ (NC_001416.1), полный": ("NC_001416.1", None, None),
    "SARS-CoV-2 Wuhan-Hu-1 (NC_045512.2)": ("NC_045512.2", None, None),
    "HBB человека (NM_000518.5)": ("NM_000518.5", None, None),
    "Hbb-b1 мыши (NM_008220.4)": ("NM_008220.4", None, None),
}

EXPECTED_LEN: dict[str, int] = {
    "NC_001416.1": 48_502, "NC_045512.2": 29_903,
    "NM_000518.5": 628, "NM_008220.4": 626,
}


def build_url(accession: str, start: int | None = None, stop: int | None = None) -> str:
    """Корректный URL E-utilities: db + id + rettype + retmode"""
    params = {"db": "nuccore", "id": accession, "rettype": "fasta", "retmode": "text"}
    if start:
        params["seq_start"] = start
    if stop:
        params["seq_stop"] = stop
    return f"{EFFECT}?{urlencode(params)}"


def cache_file(accession: str, start: int | None, stop: int | None,
               cache_dir: str = "data_cache") -> pathlib.Path:
    """Имя файла кэша: NC_001416.1_full_.fasta, NC_000913.3_1_500000.fasta и т.д."""
    return pathlib.Path(cache_dir) / f"{accession}_{start or 'full'}_{stop or ''}.fasta"


def fetch_fasta(accession: str, start: int | None = None, stop: int | None = None,
                cache_dir: str = "data_cache", timeout: int = 60,
                force: bool = False) -> str:
    """Скачивает FASTA (спектакль в 3 действиях), кэширует на диск, возвращает последовательность

    Если файл уже в кэше сеть не используется вовсе
    """
    path = cache_file(accession, start, stop, cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = build_url(accession, start, stop)

    if force or not path.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "MIPT-IDZ2-student"})
        raw = ""
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                break
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"NCBI недоступен: {exc}\nURL: {url}") from exc
                time.sleep(1.5 * (attempt + 1))
        if not raw.lstrip().startswith(">"):
            raise RuntimeError(f"NCBI вернул не FASTA: {raw[:200]!r}\nURL: {url}")
        path.write_text(raw, encoding="utf-8")
        time.sleep(0.34)

    lines = path.read_text(encoding="utf-8").splitlines()
    seq = "".join(ln.strip() for ln in lines if ln and not ln.startswith(">")).upper()
    if not seq:
        raise RuntimeError(f"Пустая последовательность в {path}")
    return seq