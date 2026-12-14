"""Нечёткие правила с И / ИЛИ / НЕ и парсер текстовых баз правил.

Формат строки (ключевые слова — ЗАГЛАВНЫМИ):

    ЕСЛИ шум высокий ИЛИ распознавание плохое ТО голос низкий
    R7: ЕСЛИ доля голоса очень высокая И шум НЕ высокий ТО голос высокий И поиск низкий [вес 0.8]
    ЕСЛИ (время ночь ИЛИ время вечер) И НЕ шум низкий
        ТО голос средний                       # перенос строки — продолжение правила

- «ЕСТЬ» между переменной и термом можно писать, можно опускать.
- Модификаторы: очень, крайне, слегка, довольно (перед термом).
- Приоритет: НЕ > И > ИЛИ, скобки меняют порядок.
- Окончания слов не важны: «высокий», «высокая», «высоко» — один терм.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from fuzzy.variable import HEDGES, LinguisticVariable, apply_hedges, normalize_phrase

Memberships = dict[str, dict[str, float]]
Op = Callable[[float, float], float]

# ------------------------------------------------------------------ операции
T_NORMS: dict[str, Op] = {"min": min, "prod": lambda a, b: a * b}
S_NORMS: dict[str, Op] = {"max": max, "probor": lambda a, b: a + b - a * b}

KEYWORDS = {"ЕСЛИ", "ТО", "И", "ИЛИ", "НЕ", "ЕСТЬ"}


class RuleSyntaxError(ValueError):
    """Ошибка в тексте правила; сообщение указывает строку и причину."""


# ------------------------------------------------------------------ AST условия
class Node:
    def evaluate(self, mu: Memberships, t_norm: Op, s_norm: Op) -> float:
        raise NotImplementedError

    def variables(self) -> set[str]:
        raise NotImplementedError


@dataclass
class Condition(Node):
    """Элементарное условие «переменная [НЕ] [модификаторы] терм»."""

    var: str
    term: str
    hedges: tuple[str, ...] = ()
    negated: bool = False

    def evaluate(self, mu: Memberships, t_norm: Op, s_norm: Op) -> float:
        value = float(apply_hedges(np.asarray(mu[self.var][self.term]), self.hedges))
        return 1.0 - value if self.negated else value

    def variables(self) -> set[str]:
        return {self.var}


@dataclass
class Not(Node):
    child: Node

    def evaluate(self, mu: Memberships, t_norm: Op, s_norm: Op) -> float:
        return 1.0 - self.child.evaluate(mu, t_norm, s_norm)

    def variables(self) -> set[str]:
        return self.child.variables()


@dataclass
class And(Node):
    children: list[Node]

    def evaluate(self, mu: Memberships, t_norm: Op, s_norm: Op) -> float:
        result = self.children[0].evaluate(mu, t_norm, s_norm)
        for child in self.children[1:]:
            result = t_norm(result, child.evaluate(mu, t_norm, s_norm))
        return result

    def variables(self) -> set[str]:
        return set().union(*(c.variables() for c in self.children))


@dataclass
class Or(Node):
    children: list[Node]

    def evaluate(self, mu: Memberships, t_norm: Op, s_norm: Op) -> float:
        result = self.children[0].evaluate(mu, t_norm, s_norm)
        for child in self.children[1:]:
            result = s_norm(result, child.evaluate(mu, t_norm, s_norm))
        return result

    def variables(self) -> set[str]:
        return set().union(*(c.variables() for c in self.children))


# ------------------------------------------------------------------ правило
@dataclass
class Consequent:
    var: str
    term: str
    hedges: tuple[str, ...] = ()


@dataclass
class Rule:
    """ЕСЛИ antecedent ТО consequents, с весом (уверенностью) правила."""

    antecedent: Node
    consequents: list[Consequent]
    weight: float = 1.0
    id: str = ""
    text: str = ""

    def strength(self, mu: Memberships, t_norm: Op = min, s_norm: Op = max) -> float:
        """Сила срабатывания (степень истинности условия) с учётом веса."""
        return self.weight * self.antecedent.evaluate(mu, t_norm, s_norm)

    def input_variables(self) -> set[str]:
        return self.antecedent.variables()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "weight": self.weight,
            "then": [{"var": c.var, "term": c.term, "hedges": list(c.hedges)} for c in self.consequents],
        }


# ------------------------------------------------------------------ парсер
_TOKEN_RE = re.compile(r"\(|\)|\[|\]|[^\s()\[\]]+")
_ID_RE = re.compile(r"^\s*([\w\-]+)\s*[:.)]\s+(?=ЕСЛИ\b)")
_WEIGHT_RE = re.compile(r"\[\s*(?:вес|w)?\s*([0-9]*[.,]?[0-9]+)\s*\]\s*$", re.IGNORECASE)


class _Resolver:
    """Сопоставляет слова условия с переменными и термами."""

    def __init__(self, variables: Sequence[LinguisticVariable]) -> None:
        self.by_form: dict[tuple[str, ...], LinguisticVariable] = {}
        for v in variables:
            for form in v.forms():
                if form in self.by_form and self.by_form[form] is not v:
                    raise ValueError(f"Переменные {self.by_form[form].name!r} и {v.name!r} неразличимы")
                self.by_form[form] = v

    def resolve(self, words: list[str], allow_not: bool) -> tuple[str, str, tuple[str, ...], bool]:
        """Слова «доля голоса НЕ очень высокая» → (переменная, терм, модификаторы, отрицание)."""
        if "ЕСТЬ" in words:
            i = words.index("ЕСТЬ")
            splits = [(words[:i], words[i + 1 :])]
        else:
            splits = [(words[:i], words[i:]) for i in range(1, len(words))]

        found: list[tuple[str, str, tuple[str, ...], bool]] = []
        for var_words, rest in splits:
            var = self.by_form.get(normalize_phrase(" ".join(var_words)))
            if var is None or not rest:
                continue
            negated = False
            if rest[0] == "НЕ":
                if not allow_not:
                    continue
                negated, rest = True, rest[1:]
            hedges: list[str] = []
            while rest and rest[0].lower() in HEDGES:
                hedges.append(rest[0].lower())
                rest = rest[1:]
            if not rest:
                continue
            term = var.find_term(" ".join(rest))
            if term:
                found.append((var.name, term, tuple(hedges), negated))

        phrase = " ".join(words)
        if not found:
            raise RuleSyntaxError(f"не понял условие «{phrase}»: нет такой переменной или терма")
        if len(set(found)) > 1:
            raise RuleSyntaxError(f"условие «{phrase}» читается неоднозначно: {found}")
        return found[0]


class _Parser:
    def __init__(self, tokens: list[str], resolver: _Resolver, out_resolver: _Resolver) -> None:
        self.tokens, self.pos = tokens, 0
        self.resolver, self.out_resolver = resolver, out_resolver

    def peek(self) -> str | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, expected: str | None = None) -> str:
        tok = self.peek()
        if tok is None or (expected and tok != expected):
            raise RuleSyntaxError(f"ожидалось «{expected}», а встретилось «{tok or 'конец строки'}»")
        self.pos += 1
        return tok

    # expr := and (ИЛИ and)*
    def expr(self) -> Node:
        parts = [self.and_expr()]
        while self.peek() == "ИЛИ":
            self.take()
            parts.append(self.and_expr())
        return parts[0] if len(parts) == 1 else Or(parts)

    # and := unary (И unary)*
    def and_expr(self) -> Node:
        parts = [self.unary()]
        while self.peek() == "И":
            self.take()
            parts.append(self.unary())
        return parts[0] if len(parts) == 1 else And(parts)

    # unary := НЕ unary | ( expr ) | condition
    def unary(self) -> Node:
        tok = self.peek()
        if tok == "НЕ":
            self.take()
            return Not(self.unary())
        if tok == "(":
            self.take()
            node = self.expr()
            self.take(")")
            return node
        return Condition(*self.resolver.resolve(self.words(), allow_not=True))

    def words(self) -> list[str]:
        """Слова условия до ближайшего связующего ключевого слова или скобки."""
        out: list[str] = []
        while (tok := self.peek()) is not None and tok not in {"И", "ИЛИ", "ТО", "(", ")"}:
            # «НЕ» внутри условия («шум НЕ высокий») — часть условия, если перед ним уже есть слова
            if tok == "НЕ" and not out:
                break
            out.append(self.take())
        if not out:
            raise RuleSyntaxError(f"пустое условие перед «{self.peek() or 'концом строки'}»")
        return out

    def consequents(self) -> list[Consequent]:
        result = []
        while True:
            var, term, hedges, _ = self.out_resolver.resolve(self.words(), allow_not=False)
            result.append(Consequent(var, term, hedges))
            if self.peek() != "И":
                break
            self.take()
        return result


def parse_rule(
    text: str,
    inputs: Sequence[LinguisticVariable],
    outputs: Sequence[LinguisticVariable],
    rule_id: str = "",
) -> Rule:
    """Разбирает одно правило из текста."""
    source = " ".join(text.split())
    body = source
    if m := _ID_RE.match(body):
        rule_id, body = m.group(1), body[m.end() :]
    weight = 1.0
    if m := _WEIGHT_RE.search(body):
        weight = float(m.group(1).replace(",", "."))
        if not 0.0 <= weight <= 1.0:
            raise RuleSyntaxError(f"вес правила должен быть в [0, 1], получено {weight}")
        body = body[: m.start()]

    parser = _Parser(_TOKEN_RE.findall(body), _Resolver(inputs), _Resolver(outputs))
    parser.take("ЕСЛИ")
    antecedent = parser.expr()
    parser.take("ТО")
    consequents = parser.consequents()
    if parser.peek() is not None:
        raise RuleSyntaxError(f"лишнее в конце правила: «{' '.join(parser.tokens[parser.pos:])}»")
    return Rule(antecedent, consequents, weight, rule_id, source)


def parse_rules(
    text: str,
    inputs: Sequence[LinguisticVariable],
    outputs: Sequence[LinguisticVariable],
    source_name: str = "<правила>",
) -> list[Rule]:
    """Разбирает базу правил: одно правило на строку, # — комментарий,
    строка не с «ЕСЛИ» (и не с «id:») продолжает предыдущее правило."""
    chunks: list[tuple[int, str]] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        starts_rule = line.startswith("ЕСЛИ") or bool(_ID_RE.match(line))
        if starts_rule or not chunks:
            chunks.append((lineno, line))
        else:
            start, prev = chunks[-1]
            chunks[-1] = (start, prev + " " + line)

    rules: list[Rule] = []
    seen: set[str] = set()
    for n, (lineno, chunk) in enumerate(chunks, start=1):
        try:
            rule = parse_rule(chunk, inputs, outputs, rule_id=f"R{n}")
        except RuleSyntaxError as exc:
            raise RuleSyntaxError(f"{source_name}, строка {lineno}: {exc}") from None
        if rule.id in seen:
            raise RuleSyntaxError(f"{source_name}, строка {lineno}: повторный id правила {rule.id!r}")
        seen.add(rule.id)
        rules.append(rule)
    return rules


def format_rules(rules: Iterable[Rule]) -> str:
    """Текст базы правил для отчёта: «id: ЕСЛИ … ТО …»."""
    lines = []
    for r in rules:
        text = _ID_RE.sub("", r.text)
        lines.append(f"{r.id}: {text}")
    return "\n".join(lines)


__all__ = [
    "And", "Condition", "Consequent", "Node", "Not", "Or", "Rule", "RuleSyntaxError",
    "S_NORMS", "T_NORMS", "format_rules", "parse_rule", "parse_rules",
]
