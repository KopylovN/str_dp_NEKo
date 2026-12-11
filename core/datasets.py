"""Генераторы входных данных"""
from __future__ import annotations

import random

LATIN = "abcdefghijklmnopqrstuvwxyz"
DNA = "ACGT"

SEARCH_KINDS: dict[str, str] = {
    "latin": "Случайный текст, алфавит 26 (a–z)",
    "dna": "ДНК, алфавит 4 {A,C,G,T}",
    "degenerate": "Вырожденный анти-наивный A…AB",
    "overlaps": "Частые перекрывающиеся вхождения",
    "false_prefix": "Ложные префиксы (паттерна нет)",
}
DP_REGIMES: dict[str, str] = {
    "random": "Независимые случайные ДНК-строки",
    "mutated": "Мутировавшая копия (~10% замен/вставок/удалений)",
}


def random_string(length: int, alphabet: str, rng: random.Random) -> str:
    """Случайная строка заданной длины"""
    return "".join(rng.choices(alphabet, k=length))


def _other_char(ch: str, alphabet: str, rng: random.Random) -> str:
    return rng.choice([c for c in alphabet if c != ch])


def make_search_case(kind: str, n: int, m: int, rng: random.Random) -> tuple[str, str]:
    """Возвращает (text, pattern) для одного из 5 типов данных первой части"""
    if kind == "latin":
        return random_string(n, LATIN, rng), random_string(m, LATIN, rng)

    if kind == "dna":
        return random_string(n, DNA, rng), random_string(m, DNA, rng)

    if kind == "degenerate":
        # каждый сдвиг: M-1 совпавших 'A' и срыв на 'B' значит ~N*M сравнений
        return "A" * (n - 1) + "B", "A" * (m - 1) + "B"

    if kind == "overlaps":
        # периодический мотив т.е. вхождения налезают друг на друга
        motif = "".join(rng.sample(DNA, 2))
        text = (motif * (n // 2 + 1))[:n]
        pattern = (motif * (m // 2 + 1))[:m]
        chars = list(text)
        for _ in range(max(1, n // 100)):           # около 1% шума
            p = rng.randrange(n)
            chars[p] = _other_char(chars[p], DNA, rng)
        return "".join(chars), pattern

    if kind == "false_prefix":
        half = max(1, m // 2)
        prefix = random_string(half, DNA, rng)
        pattern = prefix + random_string(m - half, DNA, rng)
        block = prefix + random_string(max(1, half), DNA, rng)
        text = (block * (n // len(block) + 1))[:n]
        for _ in range(1000):                       # гарантия отстутствия паттерна
            pos = text.find(pattern)
            if pos == -1:
                break
            k = pos + m - 1
            text = text[:k] + _other_char(text[k], DNA, rng) + text[k + 1:]
        return text, pattern

    raise ValueError(f"неизвестный тип данных: {kind}")


def make_dp_pair(regime: str, length: int, rng: random.Random,
                 mutation_rate: float = 0.10) -> tuple[str, str]:
    """Пара строк длины L"""
    seq1 = random_string(length, DNA, rng)
    if regime == "random":
        return seq1, random_string(length, DNA, rng)

    if regime == "mutated":
        out: list[str] = []
        for ch in seq1:
            if rng.random() < mutation_rate:
                op = rng.choice(("sub", "ins", "del"))
                if op == "sub":
                    out.append(_other_char(ch, DNA, rng))
                elif op == "ins":
                    out.append(rng.choice(DNA))
                    out.append(ch)
                # del - скипаем символ
            else:
                out.append(ch)
        seq2 = "".join(out)
        if len(seq2) > length:
            seq2 = seq2[:length]
        elif len(seq2) < length:
            seq2 += random_string(length - len(seq2), DNA, rng)
        return seq1, seq2

    raise ValueError(f"неизвестный режим: {regime}")