"""Предзагрузка всех реальных FASTA в data_cache/"""
from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from core.fasta import CATALOG, EXPECTED_LEN, build_url, fetch_fasta  # noqa: E402


def main() -> None:
    for name, (acc, start, stop) in CATALOG.items():
        print(f"\n{name}\n  URL: {build_url(acc, start, stop)}")
        try:
            seq = fetch_fasta(acc, start, stop)
        except Exception as exc:                        # noqa: BLE001
            print(f"  ОШИБКА: {exc}")
            continue
        expected = EXPECTED_LEN.get(acc)
        mark = ""
        if expected:
            mark = " (ожидание совпало)" if len(seq) == expected else f" (ТЗ: ~{expected})"
        alphabet = "".join(sorted(set(seq)))
        print(f"  длина = {len(seq)}{mark}, алфавит = {alphabet}")


if __name__ == "__main__":
    main()