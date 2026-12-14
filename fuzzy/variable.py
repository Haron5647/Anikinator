"""Лингвистические переменные, термы и модификаторы («очень», «слегка»)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

import numpy as np
from numpy.typing import ArrayLike

from fuzzy.mf import FloatArray, MembershipFunction, make_mf

# ------------------------------------------------------------------ модификаторы
# Классические модификаторы Заде: концентрация и растяжение.
HEDGES: dict[str, Callable[[FloatArray], FloatArray]] = {
    "очень": lambda mu: mu**2,               # концентрация
    "крайне": lambda mu: mu**3,
    "слегка": lambda mu: np.sqrt(mu),        # растяжение
    "довольно": lambda mu: mu**0.75,
}


def apply_hedges(mu: FloatArray, hedges: Iterable[str]) -> FloatArray:
    """Применяет модификаторы справа налево: «очень слегка A» = очень(слегка(A))."""
    for hedge in reversed(list(hedges)):
        mu = HEDGES[hedge](mu)
    return mu


# ------------------------------------------------------------------ нормализация слов
_ENDINGS = sorted(
    ["ого", "ему", "ыми", "ими", "ий", "ый", "ой", "ая", "яя", "ое", "ее", "ые", "ие", "о", "а", "я", "е", "ы", "и"],
    key=len,
    reverse=True,
)


def normalize_word(word: str) -> str:
    """Грубая основа слова: «высокий», «высокая», «высоко» → «высок».

    Нужна, чтобы правила читались естественно («доля голоса высокая»,
    «шум высокий»), а парсер понимал их одинаково.
    """
    w = word.lower().replace("ё", "е").strip()
    for end in _ENDINGS:
        if w.endswith(end) and len(w) - len(end) >= 3:
            return w[: -len(end)]
    return w


def normalize_phrase(phrase: str) -> tuple[str, ...]:
    return tuple(normalize_word(w) for w in phrase.replace("_", " ").split())


# ------------------------------------------------------------------ терм и переменная
@dataclass
class Term:
    """Терм лингвистической переменной, например «высокий»."""

    name: str
    label: str
    mf: MembershipFunction
    aliases: list[str] = field(default_factory=list)

    def forms(self) -> set[tuple[str, ...]]:
        return {normalize_phrase(s) for s in [self.name, self.label, *self.aliases]}


class LinguisticVariable:
    """Лингвистическая переменная: имя, шкала и набор термов.

    period — длина цикла для циклических шкал (время суток: 24).
    """

    def __init__(
        self,
        name: str,
        label: str,
        universe: tuple[float, float],
        terms: list[Term],
        aliases: list[str] | None = None,
        period: float | None = None,
        unit: str = "",
    ) -> None:
        lo, hi = universe
        if lo >= hi:
            raise ValueError(f"{name}: пустая шкала {universe}")
        self.name, self.label, self.unit = name, label, unit
        self.universe = (float(lo), float(hi))
        self.aliases = aliases or []
        self.period = period
        self.terms: dict[str, Term] = {}
        self._term_forms: dict[tuple[str, ...], str] = {}
        for term in terms:
            self.add_term(term)

    def add_term(self, term: Term) -> None:
        if term.name in self.terms:
            raise ValueError(f"{self.name}: терм {term.name!r} уже есть")
        for form in term.forms():
            other = self._term_forms.get(form)
            if other and other != term.name:
                raise ValueError(f"{self.name}: термы {other!r} и {term.name!r} неразличимы по форме {' '.join(form)!r}")
            self._term_forms[form] = term.name
        self.terms[term.name] = term

    # --- поиск по тексту правил
    def forms(self) -> set[tuple[str, ...]]:
        return {normalize_phrase(s) for s in [self.name, self.label, *self.aliases]}

    def find_term(self, phrase: str) -> str | None:
        return self._term_forms.get(normalize_phrase(phrase))

    # --- вычисления
    def clip(self, x: float) -> float:
        """Приводит чёткое значение к шкале (для циклической — по модулю)."""
        if self.period:
            return float(np.mod(x, self.period))
        lo, hi = self.universe
        return float(min(max(x, lo), hi))

    def fuzzify(self, x: float) -> dict[str, float]:
        """Фаззификация: степени принадлежности значения x каждому терму."""
        xc = self.clip(x)
        return {name: float(term.mf(xc)) for name, term in self.terms.items()}

    def membership(self, term: str, x: ArrayLike) -> FloatArray:
        return self.terms[term].mf(x)

    def grid(self, resolution: int) -> FloatArray:
        lo, hi = self.universe
        return np.linspace(lo, hi, resolution)

    def to_dict(self, resolution: int = 101) -> dict[str, Any]:
        """Форма термов для отрисовки на canvas."""
        xs = self.grid(resolution)
        return {
            "name": self.name,
            "label": self.label,
            "unit": self.unit,
            "universe": list(self.universe),
            "x": xs.round(4).tolist(),
            "terms": {
                n: {"label": t.label, "mf": t.mf.to_dict(), "y": t.mf(xs).round(4).tolist()}
                for n, t in self.terms.items()
            },
        }

    def __repr__(self) -> str:
        return f"LinguisticVariable({self.name!r}, terms={list(self.terms)})"


def variable_from_dict(spec: dict[str, Any]) -> LinguisticVariable:
    """Создаёт переменную из словаря (формат config/YAML):

    {name: noise, label: шум, range: [30, 90], unit: дБ, period: null,
     terms: {low: {label: низкий, mf: [trap, 30, 30, 40, 50], aliases: [тихо]}, ...}}
    """
    period = spec.get("period")
    terms = [
        Term(name=tn, label=ts.get("label", tn), mf=make_mf(ts["mf"], period), aliases=list(ts.get("aliases", [])))
        for tn, ts in spec["terms"].items()
    ]
    return LinguisticVariable(
        name=spec["name"],
        label=spec.get("label", spec["name"]),
        universe=tuple(spec["range"]),  # type: ignore[arg-type]
        terms=terms,
        aliases=list(spec.get("aliases", [])),
        period=period,
        unit=spec.get("unit", ""),
    )
