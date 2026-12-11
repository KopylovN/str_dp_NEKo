"""

naive_search - время O(N*M), доп. память O(1) (кроме списка ответов)
kmp_search - время O(N+M), память O(M) под префикс-функцию
str_find_all - эталон скорости, C-реализация str.find() в цикле

Счётчик `comparisons` - число посимвольных сравнений символов текста и паттерна, включая сравнения при построении префикс-функции

"""
from __future__ import annotations

from typing import Callable

__all__ = ["naive_search", "prefix_function", "kmp_search", "str_find_all",
           "kmp_trace", "SEARCHERS"]


def naive_search(text: str, pattern: str, *, overlapping: bool = True,
                 wildcard: str | None = None) -> tuple[list[int], int]:
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1)), 0

    occurrences: list[int] = []
    comparisons = 0
    shift = 0
    while shift <= n - m:
        j = 0
        while j < m:
            comparisons += 1                       # одно посимвольное сравнение
            if pattern[j] != wildcard and text[shift + j] != pattern[j]:
                break
            j += 1
        if j == m:                                 # проход целиком
            occurrences.append(shift)
            shift += 1 if overlapping else m
        else:
            shift += 1
    return occurrences, comparisons


def prefix_function(pattern: str) -> tuple[list[int], int]:
    m = len(pattern)
    pi = [0] * m
    comparisons = 0
    for i in range(1, m):
        j = pi[i - 1]
        while True:
            comparisons += 1
            if pattern[i] == pattern[j]:
                j += 1
                break
            if j == 0:
                break
            j = pi[j - 1]                          # откат по границе
        pi[i] = j
    return pi, comparisons


def kmp_search(text: str, pattern: str, *, overlapping: bool = True) -> tuple[list[int], int]:
    n, m = len(text), len(pattern)
    if m == 0:
        return list(range(n + 1)), 0

    pi, comparisons = prefix_function(pattern)
    if m > n:
        return [], comparisons

    occurrences: list[int] = []
    j = 0                                          # длина совпавшего префикса
    for i in range(n):
        while True:
            comparisons += 1
            if text[i] == pattern[j]:
                j += 1
                break
            if j == 0:
                break                              # в откате ОтКаЗаНо, i += 1
            j = pi[j - 1]                          # сдвиг паттерна без отката, i
        if j == m:
            occurrences.append(i - m + 1)
            j = pi[j - 1] if overlapping else 0    # перекрытия или без перекрытий
    return occurrences, comparisons


def str_find_all(text: str, pattern: str) -> tuple[list[int], int]:
    """Здесь эталон: все вхождения через встроенный str.find()

    Счётчик сравнений неприменим (внутри C) - возвращаем 0
    """
    occurrences: list[int] = []
    start = 0
    while True:
        idx = text.find(pattern, start)
        if idx == -1:
            return occurrences, 0
        occurrences.append(idx)
        start = idx + 1


def kmp_trace(text: str, pattern: str) -> tuple[list[dict], list[int], list[int]]:
    """

    Пошаговая трассировка для визуализатора
    
    """
    pi, _ = prefix_function(pattern)
    if not pattern or len(pattern) > len(text):
        return [], pi, []

    steps: list[dict] = []
    occurrences: list[int] = []
    j = 0
    for i in range(len(text)):
        while True:
            equal = text[i] == pattern[j]
            steps.append({
                "i": i, "j": j, "shift": i - j, "equal": equal,
                "note": "match: j += 1" if equal else ("откат j = pi[j-1]" if j else "сдвиг i += 1"),
            })
            if equal:
                j += 1
                break
            if j == 0:
                break
            j = pi[j - 1]
        if j == len(pattern):
            occurrences.append(i - len(pattern) + 1)
            steps.append({"i": i, "j": j, "shift": i - len(pattern) + 1,
                          "equal": True, "note": "ВХОЖДЕНИЕ"})
            j = pi[j - 1]
    return steps, pi, occurrences


SEARCHERS: dict[str, Callable[..., tuple[list[int], int]]] = {
    "naive": naive_search,
    "kmp": kmp_search,
    "str.find": str_find_all,
}