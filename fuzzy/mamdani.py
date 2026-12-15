"""Система нечёткого вывода Мамдани.

Шаги: фаззификация → сила срабатывания правил (И = t-норма, ИЛИ = s-норма)
→ импликация (min) → агрегация (max) → выходное нечёткое множество
→ дефаззификация (центроид).

Результат хранит всё, что нужно для панели «Почему так?»: степени
принадлежности входов, силу каждого правила, выходные множества.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from fuzzy.mf import FloatArray
from fuzzy.rules import S_NORMS, T_NORMS, Rule, parse_rules
from fuzzy.variable import LinguisticVariable, apply_hedges, variable_from_dict

# ------------------------------------------------------------------ дефаззификация


def centroid(x: FloatArray, mu: FloatArray) -> float:
    """Центр тяжести кусочно-линейной функции μ(x) — точный интеграл по отрезкам.

    Для отрезка с высотами y1, y2 (трапеция): площадь = dx·(y1 + y2)/2,
    центр = x1 + dx·(y1 + 2·y2) / (3·(y1 + y2)).
    """
    x1, x2, y1, y2 = x[:-1], x[1:], mu[:-1], mu[1:]
    dx = x2 - x1
    s = y1 + y2
    area = 0.5 * dx * s
    total = area.sum()
    if total <= 0.0:
        raise ZeroDivisionError("пустое нечёткое множество")
    safe = np.where(s > 0, s, 1.0)
    cx = x1 + dx * (y1 + 2.0 * y2) / (3.0 * safe)
    return float((cx * area).sum() / total)


def bisector(x: FloatArray, mu: FloatArray) -> float:
    """Точка, делящая площадь под μ пополам."""
    seg = 0.5 * (x[1:] - x[:-1]) * (mu[:-1] + mu[1:])
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0.0:
        raise ZeroDivisionError("пустое нечёткое множество")
    return float(np.interp(cum[-1] / 2.0, cum, x))


def mean_of_maximum(x: FloatArray, mu: FloatArray) -> float:
    """Среднее точек, где μ максимальна."""
    peak = mu.max()
    if peak <= 0.0:
        raise ZeroDivisionError("пустое нечёткое множество")
    return float(x[np.isclose(mu, peak)].mean())


DEFUZZIFIERS: dict[str, Callable[[FloatArray, FloatArray], float]] = {
    "centroid": centroid,
    "bisector": bisector,
    "mom": mean_of_maximum,
}

IMPLICATIONS: dict[str, Callable[[float, FloatArray], FloatArray]] = {
    "min": lambda w, mu: np.minimum(w, mu),     # Мамдани
    "prod": lambda w, mu: w * mu,               # Ларсен
}

def _level_crossings(x: FloatArray, mu: FloatArray, level: float) -> FloatArray:
    """Абсциссы, где кусочно-линейная μ(x) пересекает горизонталь level."""
    d = mu - level
    idx = np.nonzero(d[:-1] * d[1:] < 0)[0]
    if idx.size == 0:
        return np.empty(0)
    x1, x2, y1, y2 = x[idx], x[idx + 1], mu[idx], mu[idx + 1]
    return x1 + (level - y1) * (x2 - x1) / (y2 - y1)


def _pair_crossings(x: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    """Абсциссы пересечения двух кусочно-линейных функций с общими узлами x."""
    d = a - b
    idx = np.nonzero(d[:-1] * d[1:] < 0)[0]
    if idx.size == 0:
        return np.empty(0)
    t = d[idx] / (d[idx] - d[idx + 1])
    return x[idx] + t * (x[idx + 1] - x[idx])


# ------------------------------------------------------------------ результат


@dataclass
class RuleActivation:
    rule: Rule
    strength: float

    def to_dict(self) -> dict[str, Any]:
        return {**self.rule.to_dict(), "strength": round(self.strength, 4)}


@dataclass
class OutputResult:
    name: str
    value: float
    x: FloatArray
    mu: FloatArray
    fallback: bool = False       # ни одно правило не сработало — взято значение по умолчанию

    def to_dict(self, points: int = 101) -> dict[str, Any]:
        idx = np.linspace(0, len(self.x) - 1, min(points, len(self.x))).round().astype(int)
        return {
            "value": round(self.value, 4),
            "fallback": self.fallback,
            "x": self.x[idx].round(4).tolist(),
            "mu": self.mu[idx].round(4).tolist(),
        }


@dataclass
class InferenceResult:
    system: str
    inputs: dict[str, float]
    memberships: dict[str, dict[str, float]]
    activations: list[RuleActivation]
    outputs: dict[str, OutputResult] = field(default_factory=dict)

    def value(self, name: str) -> float:
        return self.outputs[name].value

    @property
    def crisp(self) -> dict[str, float]:
        return {n: o.value for n, o in self.outputs.items()}

    def fired(self, threshold: float = 1e-9) -> list[RuleActivation]:
        """Сработавшие правила по убыванию силы."""
        return sorted((a for a in self.activations if a.strength > threshold), key=lambda a: -a.strength)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "inputs": {k: round(v, 4) for k, v in self.inputs.items()},
            "memberships": {v: {t: round(m, 4) for t, m in terms.items()} for v, terms in self.memberships.items()},
            "rules": [a.to_dict() for a in self.activations],
            "outputs": {n: o.to_dict() for n, o in self.outputs.items()},
        }


# ------------------------------------------------------------------ система


class MamdaniSystem:
    """Система Мамдани с настраиваемыми операциями."""

    def __init__(
        self,
        name: str,
        inputs: Sequence[LinguisticVariable],
        outputs: Sequence[LinguisticVariable],
        rules: Sequence[Rule] = (),
        *,
        resolution: int = 201,
        and_op: str = "min",
        or_op: str = "max",
        implication: str = "min",
        aggregation: str = "max",
        defuzzification: str = "centroid",
        defaults: Mapping[str, float] | None = None,
    ) -> None:
        self.name = name
        self.inputs = {v.name: v for v in inputs}
        self.outputs = {v.name: v for v in outputs}
        self.t_norm = T_NORMS[and_op]
        self.s_norm = S_NORMS[or_op]
        self.implication = IMPLICATIONS[implication]
        self.aggregate = {"max": np.maximum, "probor": lambda a, b: a + b - a * b}[aggregation]
        self.defuzzify = DEFUZZIFIERS[defuzzification]
        self.ops = {"and": and_op, "or": or_op, "implication": implication,
                    "aggregation": aggregation, "defuzzification": defuzzification}
        self.defaults = dict(defaults or {})
        self.grids: dict[str, FloatArray] = {n: v.grid(resolution) for n, v in self.outputs.items()}
        self._term_cache: dict[tuple[str, str, tuple[str, ...]], FloatArray] = {}
        self.rules: list[Rule] = []
        for rule in rules:
            self.add_rule(rule)

    # --- правила
    def add_rule(self, rule: Rule) -> None:
        for var in rule.input_variables():
            if var not in self.inputs:
                raise ValueError(f"{self.name}: правило {rule.id} ссылается на неизвестный вход {var!r}")
        for c in rule.consequents:
            if c.var not in self.outputs:
                raise ValueError(f"{self.name}: правило {rule.id} ссылается на неизвестный выход {c.var!r}")
        self.rules.append(rule)

    def load_rules(self, text: str, source_name: str = "<правила>") -> None:
        for rule in parse_rules(text, list(self.inputs.values()), list(self.outputs.values()), source_name):
            self.add_rule(rule)

    # --- вывод
    def fuzzify(self, values: Mapping[str, float]) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
        missing = set(self.inputs) - set(values)
        if missing:
            raise KeyError(f"{self.name}: не заданы входы {sorted(missing)}")
        crisp = {n: v.clip(float(values[n])) for n, v in self.inputs.items()}
        return crisp, {n: v.fuzzify(crisp[n]) for n, v in self.inputs.items()}

    def _term_mu(self, var: str, term: str, hedges: tuple[str, ...]) -> FloatArray:
        key = (var, term, hedges)
        if key not in self._term_cache:
            base = self.outputs[var].membership(term, self.grids[var])
            self._term_cache[key] = apply_hedges(base, hedges)
        return self._term_cache[key]

    def strengths(self, memberships: Mapping[str, Mapping[str, float]]) -> list[float]:
        return [r.strength(memberships, self.t_norm, self.s_norm) for r in self.rules]  # type: ignore[arg-type]

    def infer(self, values: Mapping[str, float]) -> InferenceResult:
        crisp, memberships = self.fuzzify(values)
        strengths = self.strengths(memberships)
        result = InferenceResult(
            system=self.name,
            inputs=crisp,
            memberships=memberships,
            activations=[RuleActivation(r, s) for r, s in zip(self.rules, strengths)],
        )

        # (сила, терм на сетке) для каждого выхода
        implied_terms: dict[str, list[tuple[float, FloatArray]]] = {n: [] for n in self.outputs}
        for rule, w in zip(self.rules, strengths):
            if w <= 0.0:
                continue
            for c in rule.consequents:
                implied_terms[c.var].append((w, self._term_mu(c.var, c.term, c.hedges)))

        for name in self.outputs:
            x, mu = self._aggregate(self.grids[name], implied_terms[name])
            if mu.max() > 0.0:
                result.outputs[name] = OutputResult(name, self.defuzzify(x, mu), x, mu)
            else:
                lo, hi = self.outputs[name].universe
                value = self.defaults.get(name, (lo + hi) / 2.0)
                result.outputs[name] = OutputResult(name, value, x, mu, fallback=True)
        return result

    def _aggregate(self, grid: FloatArray, implied: list[tuple[float, FloatArray]]) -> tuple[FloatArray, FloatArray]:
        """Импликация и агрегация на уточнённой шкале.

        Срез терма на уровне w (импликация min) даёт излом между узлами сетки.
        Точки, где терм пересекает уровень w, добавляются в шкалу — тогда
        выходное множество остаётся точно кусочно-линейным, и центроид не
        зависит от шага сетки.
        """
        if not implied:
            return grid, np.zeros_like(grid)
        x = grid
        if self.ops["implication"] == "min":
            extra = [_level_crossings(grid, mu, w) for w, mu in implied]
            x = np.union1d(grid, np.concatenate(extra))
        curves = [self.implication(w, mu if x is grid else np.interp(x, grid, mu)) for w, mu in implied]
        if self.ops["aggregation"] == "max" and len(curves) > 1:
            # точки, где верхней становится другая кривая (излом max между узлами)
            extra = [_pair_crossings(x, a, b) for i, a in enumerate(curves) for b in curves[i + 1 :]]
            new_x = np.union1d(x, np.concatenate(extra))
            if len(new_x) > len(x):
                curves = [np.interp(new_x, x, c) for c in curves]
                x = new_x
        agg = np.zeros_like(x)
        for c in curves:
            agg = self.aggregate(agg, c)
        return x, agg

    # --- анализ базы правил
    def coverage(self, points_per_input: int = 5) -> tuple[float, dict[str, float]]:
        """Полнота базы правил: минимальная по сетке входов максимальная сила срабатывания.

        Возвращает (худшая сила, точка, где она достигается). 0 означает, что
        есть комбинация входов, при которой не срабатывает ни одно правило.
        """
        axes = {}
        for n, v in self.inputs.items():
            lo, hi = v.universe
            end = hi - (hi - lo) / points_per_input if v.period else hi   # на цикле hi ≡ lo
            axes[n] = np.linspace(lo, end, points_per_input)
        per_output = self.coverage_by_output(points_per_input)
        name = min(per_output, key=lambda n: per_output[n][0])
        return per_output[name]

    def coverage_by_output(self, points_per_input: int = 5) -> dict[str, tuple[float, dict[str, float]]]:
        """Полнота отдельно для каждого выхода: при любых входах для него должно
        сработать хотя бы одно правило (иначе выход возьмётся по умолчанию)."""
        axes = {}
        for n, v in self.inputs.items():
            lo, hi = v.universe
            end = hi - (hi - lo) / points_per_input if v.period else hi   # на цикле hi ≡ lo
            axes[n] = np.linspace(lo, end, points_per_input)
        rules_of = {o: [k for k, r in enumerate(self.rules) if any(c.var == o for c in r.consequents)]
                    for o in self.outputs}
        worst: dict[str, tuple[float, dict[str, float]]] = {o: (float("inf"), {}) for o in self.outputs}
        names = list(axes)
        for combo in itertools.product(*axes.values()):
            point = dict(zip(names, map(float, combo)))
            _, mu = self.fuzzify(point)
            s = self.strengths(mu)
            for o, idx in rules_of.items():
                best = max((s[k] for k in idx), default=0.0)
                if best < worst[o][0]:
                    worst[o] = (best, point)
        return worst

    def describe(self) -> dict[str, Any]:
        """Статическое описание системы: переменные, термы, правила, операции."""
        return {
            "name": self.name,
            "ops": self.ops,
            "inputs": {n: v.to_dict() for n, v in self.inputs.items()},
            "outputs": {n: v.to_dict() for n, v in self.outputs.items()},
            "rules": [r.to_dict() for r in self.rules],
        }

    def __repr__(self) -> str:
        return f"MamdaniSystem({self.name!r}, inputs={list(self.inputs)}, outputs={list(self.outputs)}, rules={len(self.rules)})"


def system_from_spec(spec: Mapping[str, Any], rules_text: str | None = None, rules_path: str | Path | None = None) -> MamdaniSystem:
    """Собирает систему из словаря (YAML) и текста базы правил.

    spec = {name, inputs: [...], outputs: [...], resolution?, ops?: {and, or, ...}, defaults?: {...}}
    """
    if rules_path is not None:
        rules_text = Path(rules_path).read_text(encoding="utf-8")
    ops = dict(spec.get("ops", {}))
    system = MamdaniSystem(
        spec["name"],
        [variable_from_dict(v) for v in spec["inputs"]],
        [variable_from_dict(v) for v in spec["outputs"]],
        resolution=spec.get("resolution", 201),
        and_op=ops.get("and", "min"),
        or_op=ops.get("or", "max"),
        implication=ops.get("implication", "min"),
        aggregation=ops.get("aggregation", "max"),
        defuzzification=ops.get("defuzzification", "centroid"),
        defaults=spec.get("defaults"),
    )
    if rules_text:
        system.load_rules(rules_text, source_name=str(rules_path or spec["name"]))
    return system
