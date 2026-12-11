"""Глобальное выравнивание Нидлмана–Вунша (максимизация скора)

Скоринг по умолчанию: match=+1, mismatch=-1, gap=-2

nw_naive - рекурсия без кэша, 3 ветви. Время ~(3+2*sqrt(2))^L, память стека O(L)
             ops_count = число рекурсивных вызовов, только L <= 10
nw_table - 2D-таблица O(N*M) время / O(N*M) память + traceback (сам ответ)
nw_2d - обёртка nw_table под сигнатуру ТЗ (значение, ответ-строка, ops)
nw_compact - две строки, O(N*M) время, O(min(N,M)) память, только значение ops_count = число вычисленных ячеек таблицы
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

__all__ = ["Scoring", "DEFAULT", "Alignment", "nw_naive", "nw_table", "nw_2d",
           "nw_compact", "score_alignment", "check_alignment", "DP_ALGOS"]


@dataclass(frozen=True)
class Scoring:
    """Можно пошаманить со скорингом"""
    match: int = 1
    mismatch: int = -1
    gap: int = -2


DEFAULT = Scoring()


@dataclass
class Alignment:
    score: int
    aligned1: str
    aligned2: str
    path: list[tuple[int, int]]      # обратный ход от (n, m) к (0, 0)
    table: list[list[int]]
    ops: int


def nw_naive(seq1: str, seq2: str, scoring: Scoring = DEFAULT) -> tuple[int, int]:
    """
    Наивная рекурсия без кэширования: T(i, j) = max(diag, up, left)
    
    """
    calls = 0

    def rec(i: int, j: int) -> int:
        nonlocal calls
        calls += 1
        if i == 0:                        # префикс seq2 выравнивается пробелами
            return j * scoring.gap
        if j == 0:
            return i * scoring.gap
        sub = scoring.match if seq1[i - 1] == seq2[j - 1] else scoring.mismatch
        diag = rec(i - 1, j - 1) + sub
        up = rec(i - 1, j) + scoring.gap      # делеция: символ seq1 против '-'
        left = rec(i, j - 1) + scoring.gap    # вставка: '-' против символа seq2
        return max(diag, up, left)

    return rec(len(seq1), len(seq2)), calls


def nw_table(seq1: str, seq2: str, scoring: Scoring = DEFAULT) -> Alignment:
    """Классическое табличное 2D-ДП с восстановлением выравнивания, ops = число вычисленных ячеек = (N+1)*(M+1), при равенстве вариантов приоритет: диагональ -> вверх -> влево
    """
    n, m = len(seq1), len(seq2)
    table = [[0] * (m + 1) for _ in range(n + 1)]
    ops = 1                                       # (0, 0)
    for i in range(1, n + 1):
        table[i][0] = i * scoring.gap
        ops += 1
    for j in range(1, m + 1):
        table[0][j] = j * scoring.gap
        ops += 1

    for i in range(1, n + 1):
        row, prev = table[i], table[i - 1]
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            sub = scoring.match if c1 == seq2[j - 1] else scoring.mismatch
            row[j] = max(prev[j - 1] + sub,          # диагональ
                         prev[j] + scoring.gap,      # сверху
                         row[j - 1] + scoring.gap)   # слева
            ops += 1

    # traceback
    i, j = n, m
    a1: list[str] = []
    a2: list[str] = []
    path: list[tuple[int, int]] = [(i, j)]
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            sub = scoring.match if seq1[i - 1] == seq2[j - 1] else scoring.mismatch
            if table[i][j] == table[i - 1][j - 1] + sub:
                a1.append(seq1[i - 1])
                a2.append(seq2[j - 1])
                i -= 1
                j -= 1
                path.append((i, j))
                continue
        if i > 0 and table[i][j] == table[i - 1][j] + scoring.gap:
            a1.append(seq1[i - 1])
            a2.append("-")
            i -= 1
        else:
            a1.append("-")
            a2.append(seq2[j - 1])
            j -= 1
        path.append((i, j))
    path.reverse()
    return Alignment(table[n][m], "".join(reversed(a1)), "".join(reversed(a2)),
                     path, table, ops)


def nw_2d(seq1: str, seq2: str, scoring: Scoring = DEFAULT) -> tuple[int, str, int]:
    """Сигнатура: (значение метрики, восстановленный ответ, число операций),
     ответ — две выровненные строки, разделённые переводом строки
    """
    res = nw_table(seq1, seq2, scoring)
    return res.score, f"{res.aligned1}\n{res.aligned2}", res.ops


def nw_compact(seq1: str, seq2: str, scoring: Scoring = DEFAULT) -> tuple[int, int]:
    """
    
    Сжатое ДП на двух строках: только числовой скор, без восстановления ответа
   
    """
    if len(seq2) > len(seq1):                     # внутренний цикл по короткой
        seq1, seq2 = seq2, seq1
    n, m = len(seq1), len(seq2)

    prev = [j * scoring.gap for j in range(m + 1)]
    ops = m + 1
    for i in range(1, n + 1):
        curr = [0] * (m + 1)
        curr[0] = i * scoring.gap
        ops += 1
        c1 = seq1[i - 1]
        for j in range(1, m + 1):
            sub = scoring.match if c1 == seq2[j - 1] else scoring.mismatch
            curr[j] = max(prev[j - 1] + sub,
                          prev[j] + scoring.gap,
                          curr[j - 1] + scoring.gap)
            ops += 1
        prev = curr                               # старая строка уходит в GC
    return prev[m], ops


def score_alignment(a1: str, a2: str, scoring: Scoring = DEFAULT) -> int:
    """

    Проверка оплаты проезда, предъявите билет
    
    """
    if len(a1) != len(a2):
        raise ValueError("выровненные строки разной длины")
    total = 0
    for x, y in zip(a1, a2):
        if x == "-" or y == "-":
            total += scoring.gap
        elif x == y:
            total += scoring.match
        else:
            total += scoring.mismatch
    return total


def check_alignment(seq1: str, seq2: str, a1: str, a2: str,
                    scoring: Scoring = DEFAULT) -> int:
    """Снятие '-' должно давать исходные последовательности"""
    if a1.replace("-", "") != seq1 or a2.replace("-", "") != seq2:
        raise ValueError("traceback не восстанавливает исходные последовательности")
    return score_alignment(a1, a2, scoring)


DP_ALGOS: dict[str, Callable] = {
    "naive_rec": nw_naive,
    "table_2d": nw_2d,
    "two_rows": nw_compact,
}