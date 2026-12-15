"""Поиск тайтла по названию (rapidfuzz): русское и оригинальное название, опечатки."""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rapidfuzz import fuzz, process, utils

from core.catalog import Catalog
from core.config import load_config

_PUNCT = re.compile(r"[«»\"'“”„:;,.!?()\[\]—–-]+")


def normalize_title(text: str) -> str:
    t = text.lower().replace("ё", "е")
    t = _PUNCT.sub(" ", t)
    return " ".join(t.split())


_CYRILLIC = re.compile("[а-я]")
_TRANSLIT = str.maketrans({
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ж": "zh", "з": "z", "и": "i", "й": "y",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "", "ы": "y", "ь": "", "э": "e",
    "ю": "yu", "я": "ya",
})


def transliterate(text: str) -> str:
    return text.translate(_TRANSLIT)


def _rescore(query: str, name: str) -> float:
    """WRatio щедр к коротким строкам внутри длинного запроса («It» в «spirited away»).
    Если название заметно короче запроса — используем строгое полное сравнение."""
    if len(name) < 0.6 * len(query):
        return fuzz.ratio(query, name)
    return fuzz.WRatio(query, name, processor=utils.default_process)


@dataclass
class TitleMatch:
    index: int        # строка каталога
    uid: str
    title: str
    score: float      # 0–100


class TitleIndex:
    """Индекс названий каталога: каждое название тайтла — отдельная строка поиска."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        names: list[str] = []
        owners: list[int] = []
        df = catalog.df
        en = df["title_en"] if "title_en" in df.columns else df["title_orig"]
        for i, names_row in enumerate(zip(df["title"], df["title_orig"], en)):
            for name in set(names_row):
                if isinstance(name, str) and name.strip():
                    names.append(normalize_title(name))
                    owners.append(i)
        self.names = names
        self.owners = np.array(owners)
        votes = catalog.df["votes"].to_numpy(dtype=float)
        # бонус популярности для равных совпадений: «Шрек» → сам Шрек, а не «Шрек 4D»
        self.pop_bonus = 2.0 * np.log1p(votes) / np.log1p(votes.max() or 1.0)

    def search(self, query: str, limit: int = 5, min_score: float | None = None) -> list[TitleMatch]:
        q = normalize_title(query)
        if not q:
            return []
        if min_score is None:
            min_score = load_config().get_path("nlu.title_match_min_score", 80)
        variants = {q}
        if _CYRILLIC.search(q):
            variants.add(transliterate(q))   # «шрек» → «shrek» для тайтлов без русского названия
        best: dict[int, float] = {}
        for v in variants:
            hits = process.extract(v, self.names, scorer=fuzz.WRatio, processor=utils.default_process,
                                   limit=limit * 10, score_cutoff=min_score)
            for _, _, pos in hits:
                name = self.names[pos]
                score = _rescore(v, name)
                if score < min_score:
                    continue
                row = int(self.owners[pos])
                exact = 3.0 if name == v else 0.0
                value = score + exact + self.pop_bonus[row]
                best[row] = max(best.get(row, 0.0), value)
        ranked = sorted(best.items(), key=lambda kv: -kv[1])[:limit]
        df = self.catalog.df
        return [TitleMatch(r, df.at[r, "uid"], df.at[r, "title"], min(100.0, s)) for r, s in ranked]

    def best(self, query: str) -> TitleMatch | None:
        found = self.search(query, limit=1)
        return found[0] if found else None
