"""Краевые тесты, кросс-проверки и инварианты счётчиков"""
from __future__ import annotations

import random
import tracemalloc

import pytest

from core.datasets import DNA, make_dp_pair, make_search_case
from core.needleman import (Scoring, check_alignment, nw_2d, nw_compact,
                            nw_naive, nw_table)
from core.search import kmp_search, naive_search, prefix_function, str_find_all

ALL_SEARCHERS = (naive_search, kmp_search, str_find_all)


@pytest.mark.parametrize("text,pattern,expected", [
    ("kqzmwptxalbrvnejfuhdcysg", "xalb", [7]),           # латиница
    ("ATGCGTAACGTTAGCGAACGTATA", "AACG", [6, 16]),       # ДНК
    ("AAAAAAAAAAAB", "AAAB", [8]),                       # вырожденный
    ("ATATATATGATATATA", "ATAT", [0, 2, 4, 9, 11]),      # перекрытия
    ("ACGTAACGTAAACGTATACGTTAC", "ACGTCC", []),          # ложные префиксы
    ("ababa", "aba", [0, 2]),
])
def test_reference_examples(text, pattern, expected):
    for fn in ALL_SEARCHERS:
        assert fn(text, pattern)[0] == expected, fn.__name__


def test_edge_cases():
    for fn in ALL_SEARCHERS:
        assert fn("", "")[0] == [0]
        assert fn("abc", "")[0] == [0, 1, 2, 3]
        assert fn("", "a")[0] == []
        assert fn("a", "abc")[0] == []
        assert fn("a", "a")[0] == [0]
        assert fn("aaaa", "aaaa")[0] == [0]
        assert fn("abc", "xyz")[0] == []


def test_counters_from_tz():
    text, pat = "AAAAAAAAAAAB", "AAAB"
    assert naive_search(text, pat) == ([8], 36)
    assert kmp_search(text, pat) == ([8], 25)


def test_random_crosscheck():
    rng = random.Random(7)
    for _ in range(400):
        alphabet = rng.choice([DNA, "ab", "abcdefghijklmnopqrstuvwxyz"])
        n, m = rng.randint(0, 60), rng.randint(1, 8)
        text = "".join(rng.choices(alphabet, k=n))
        if rng.random() < 0.5:
            pat = text[rng.randint(0, max(0, n - m)):][:m]
        else:
            pat = "".join(rng.choices(alphabet, k=m))
        expected = str_find_all(text, pat)[0]
        assert naive_search(text, pat)[0] == expected
        assert kmp_search(text, pat)[0] == expected


def test_kmp_comparison_bound():
    """comparisons КМП <= 2N + M даже на вырожденном входе"""
    for n in (100, 1000, 5000):
        for m in (10, 100):
            text, pat = make_search_case("degenerate", n, m, random.Random(1))
            assert kmp_search(text, pat)[1] <= 2 * n + m


def test_prefix_function_bruteforce():
    rng = random.Random(3)
    for _ in range(200):
        s = "".join(rng.choices("ab", k=rng.randint(1, 20)))
        brute = [max([k for k in range(1, i + 1) if s[:k] == s[i - k + 1:i + 1]] + [0])
                 for i in range(len(s))]
        assert prefix_function(s)[0] == brute


def test_live_modifications():
    assert naive_search("aaaa", "aa", overlapping=False)[0] == [0, 2]
    assert kmp_search("aaaa", "aa", overlapping=False)[0] == [0, 2]
    assert naive_search("abcb", "a?c", wildcard="?")[0] == [0]


@pytest.mark.parametrize("s1,s2,score", [
    ("", "", 0), ("", "ACG", -6), ("ACGT", "ACGT", 4),
    ("A", "B", -1), ("AC", "AG", 0), ("ACGT", "TGCA", -4),
])
def test_dp_known_scores(s1, s2, score):
    assert nw_naive(s1, s2)[0] == score
    assert nw_2d(s1, s2)[0] == score
    assert nw_compact(s1, s2)[0] == score


def test_dp_versions_agree_and_alignment_valid():
    rng = random.Random(11)
    for length in range(0, 10):
        for regime in ("random", "mutated"):
            s1, s2 = make_dp_pair(regime, length, rng)
            naive_score, _ = nw_naive(s1, s2)
            res = nw_table(s1, s2)
            compact_score, _ = nw_compact(s1, s2)
            assert naive_score == res.score == compact_score
            assert check_alignment(s1, s2, res.aligned1, res.aligned2) == res.score
            assert len(res.aligned1) == len(res.aligned2)


def test_ops_invariant():
    s1, s2 = "ACGTACGT", "ACGTTTAC"
    expected = (len(s1) + 1) * (len(s2) + 1)
    assert nw_table(s1, s2).ops == expected
    assert nw_compact(s1, s2)[1] == expected


def test_naive_call_count():
    assert nw_naive("A", "A")[1] == 4        # 1 + 3 базовых вызова
    assert nw_naive("AA", "AA")[1] == 19


def test_custom_scoring():
    sc = Scoring(match=2, mismatch=-3, gap=-4)
    assert nw_2d("ACGT", "ACGT", sc)[0] == 8
    assert nw_compact("ACGT", "ACGT", sc)[0] == 8


def test_two_rows_memory_smaller():
    s1, s2 = make_dp_pair("random", 250, random.Random(5))
    tracemalloc.start(); nw_2d(s1, s2)
    _, peak_table = tracemalloc.get_traced_memory(); tracemalloc.stop()
    tracemalloc.start(); nw_compact(s1, s2)
    _, peak_rows = tracemalloc.get_traced_memory(); tracemalloc.stop()
    assert peak_rows * 20 < peak_table