"""Разбор свободных запросов: тип, настроение, время, признаки, «как X, но короче».

Слова сравниваются по основе (fuzzy.variable.normalize_word), поэтому
«смешное», «смешной», «смешного» распознаются одинаково. Голосовые
команды («первый», «оба мимо», …) добавятся в этот же модуль на этапе 8.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml

from core.config import load_config
from core.search import TitleIndex, TitleMatch
from fuzzy.variable import normalize_word

_QUOTED = re.compile(r"[«\"“„]([^»\"”“]+)[»\"”“]")
_WORD = re.compile(r"[a-zA-Zа-яА-ЯёЁ0-9\-]+")


def _stems(text: str) -> list[str]:
    return [normalize_word(w) for w in _WORD.findall(text.lower().replace("ё", "е"))]


@dataclass
class QueryIntent:
    """Что удалось понять из запроса."""

    types: set[str] = field(default_factory=set)        # пусто — любые
    mood: str | None = None
    time_budget: str | None = None
    features: list[str] = field(default_factory=list)
    reference: TitleMatch | None = None
    comparative: str | None = None                       # shorter | longer
    understood: list[str] = field(default_factory=list)  # что распознано — для эха в интерфейсе

    def to_dict(self) -> dict[str, Any]:
        return {
            "types": sorted(self.types),
            "mood": self.mood,
            "time_budget": self.time_budget,
            "features": self.features,
            "reference": None if self.reference is None else {"uid": self.reference.uid, "title": self.reference.title},
            "comparative": self.comparative,
            "understood": self.understood,
        }


@lru_cache(maxsize=1)
def _lexicon() -> dict[str, Any]:
    path = load_config().path("mappings_dir") / "lexicon.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))

    def stems_table(section: dict[str, list[str]]) -> list[tuple[tuple[str, ...], str, str]]:
        # (основы фразы, значение, исходная фраза); длинные фразы проверяются первыми
        rows = [(tuple(_stems(phrase)), key, phrase) for key, phrases in section.items() for phrase in phrases]
        return sorted(rows, key=lambda r: -len(r[0]))

    return {
        "types": stems_table(raw["types"]),
        "moods": stems_table(raw["moods"]),
        "time": stems_table(raw["time"]),
        "comparatives": stems_table(raw["comparatives"]),
        "features": stems_table(raw["features"]),
        "mood_implies": {tuple(_stems(k)): v for k, v in (raw.get("mood_implies") or {}).items()},
        "markers": sorted((tuple(_stems(m)) for m in raw["reference_markers"]), key=len, reverse=True),
    }


def _find(stems: list[str], table: list[tuple[tuple[str, ...], str, str]], used: set[int]) -> list[tuple[str, str]]:
    """Ищет фразы словаря в последовательности основ; занятые позиции не переиспользуются."""
    found: list[tuple[str, str]] = []
    for phrase, key, original in table:
        n = len(phrase)
        for i in range(len(stems) - n + 1):
            span = set(range(i, i + n))
            if tuple(stems[i : i + n]) == phrase and not span & used:
                used |= span
                found.append((key, original))
    return found


def parse_query(text: str, index: TitleIndex | None = None) -> QueryIntent:
    """Разбирает запрос вида «что-то как „Унесённые призраками“, но короче»."""
    lex = _lexicon()
    intent = QueryIntent()

    # 1. ссылка на тайтл: сначала текст в кавычках, затем после маркера «как», «типа»…
    reference_text: str | None = None
    if m := _QUOTED.search(text):
        reference_text = m.group(1)
        text_rest = text[: m.start()] + " " + text[m.end() :]
    else:
        text_rest = text

    stems = _stems(text_rest)
    raw_words = _WORD.findall(text_rest)
    used: set[int] = set()

    for key, phrase in _find(stems, lex["comparatives"], used):
        intent.comparative = intent.comparative or key
        intent.understood.append(phrase)

    if reference_text is None and index is not None:
        for marker in lex["markers"]:
            n = len(marker)
            for i in range(len(stems) - n + 1):
                if tuple(stems[i : i + n]) == marker:
                    # название — слова после маркера до первого служебного слова или сравнения
                    tail = []
                    for j in range(i + n, len(raw_words)):
                        if j in used or stems[j] in {"но", "только", "и", "а"}:
                            break
                        tail.append(j)
                    if tail:
                        reference_text = " ".join(raw_words[j] for j in tail)
                        used |= set(range(i, tail[-1] + 1))
                    break
            if reference_text:
                break

    if reference_text and index is not None:
        intent.reference = index.best(reference_text)
        if intent.reference:
            intent.understood.append(f"как «{intent.reference.title}»")

    # 2. тип, настроение, время, признаки
    for key, phrase in _find(stems, lex["types"], used):
        if key != "any":
            intent.types.add(key)
        intent.understood.append(phrase)
    moods = _find(stems, lex["moods"], used)
    if moods:
        intent.mood = moods[0][0]
        intent.understood.append(moods[0][1])
    for _, phrase in moods:
        implied = lex["mood_implies"].get(tuple(_stems(phrase)))
        if implied and implied not in intent.features:
            intent.features.append(implied)
    times = _find(stems, lex["time"], used)
    if times:
        intent.time_budget = times[0][0]
        intent.understood.append(times[0][1])
    for key, phrase in _find(stems, lex["features"], used):
        if key not in intent.features:
            intent.features.append(key)
            intent.understood.append(phrase)
    return intent
