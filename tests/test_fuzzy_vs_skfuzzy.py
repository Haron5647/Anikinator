"""Сверка своего ядра со scikit-fuzzy на трёх системах.

scikit-fuzzy используется ТОЛЬКО здесь — как эталон. Входы берутся в узлах
сетки, поэтому степени принадлежности и силы правил совпадают точно.

Допуск 1e-4 от ширины шкалы выхода (а не 1e-9) нужен из-за дефаззификации: scikit-fuzzy добавляет в
шкалу выхода только точки среза термов, а наше ядро — ещё и точки, где при
агрегации max одна срезанная кривая сменяет другую. Поэтому наш центроид
точнее (см. test_our_centroid_is_exact): например, для задачи о чаевых в
точке (0; 1.5) точное значение 8.9264827, у нас 8.9264827, у scikit-fuzzy 8.9264935.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

skfuzzy = pytest.importorskip("skfuzzy")
from skfuzzy import control as ctrl  # noqa: E402

from fuzzy.mamdani import MamdaniSystem  # noqa: E402
from fuzzy.mf import Gaussian, Trapezoidal, Triangular  # noqa: E402
from fuzzy.variable import LinguisticVariable, Term  # noqa: E402

TOL_REL = 1e-4   # доля ширины шкалы выхода


def _sk_mf(universe: np.ndarray, mf) -> np.ndarray:
    if isinstance(mf, Triangular):
        return skfuzzy.trimf(universe, mf.params())
    if isinstance(mf, Trapezoidal):
        return skfuzzy.trapmf(universe, mf.params())
    if isinstance(mf, Gaussian):
        return skfuzzy.gaussmf(universe, mf.mean, mf.sigma)
    raise TypeError(mf)


def _build_sk(inputs, outputs, step: float):
    """Те же переменные в scikit-fuzzy."""
    sk = {}
    for v, cls in [(v, ctrl.Antecedent) for v in inputs] + [(v, ctrl.Consequent) for v in outputs]:
        lo, hi = v.universe
        u = np.round(np.arange(lo, hi + step / 2, step), 10)
        node = cls(u, v.name) if cls is ctrl.Antecedent else cls(u, v.name, defuzzify_method="centroid")
        for t in v.terms.values():
            node[t.name] = _sk_mf(u, t.mf)
        sk[v.name] = node
    return sk


def _var(name, label, lo, hi, terms):
    return LinguisticVariable(name, label, (lo, hi), [Term(n, lab, mf) for n, lab, mf in terms])


def _compare(ours: MamdaniSystem, sim, out: str, grid: dict[str, list[float]]) -> int:
    lo, hi = ours.outputs[out].universe
    tol = TOL_REL * (hi - lo)
    checked = 0
    for combo in itertools.product(*grid.values()):
        point = dict(zip(grid, combo))
        r = ours.infer(point)
        if r.outputs[out].fallback:
            continue
        for k, v in point.items():
            sim.input[k] = v
        sim.compute()
        assert r.value(out) == pytest.approx(sim.output[out], abs=tol), point
        checked += 1
    return checked


# ------------------------------------------------------------------ 1. классическая задача о чаевых
def test_tipping_problem() -> None:
    quality = _var("quality", "качество", 0, 10, [
        ("poor", "плохое", Triangular(0, 0, 5)), ("average", "среднее", Triangular(0, 5, 10)),
        ("good", "хорошее", Triangular(5, 10, 10))])
    service = _var("service", "сервис", 0, 10, [
        ("poor", "плохой", Triangular(0, 0, 5)), ("average", "средний", Triangular(0, 5, 10)),
        ("good", "хороший", Triangular(5, 10, 10))])
    tip = _var("tip", "чаевые", 0, 25, [
        ("low", "низкие", Triangular(0, 0, 13)), ("medium", "средние", Triangular(0, 13, 25)),
        ("high", "высокие", Triangular(13, 25, 25))])

    ours = MamdaniSystem("Чаевые", [quality, service], [tip], resolution=101)
    ours.load_rules("""
        ЕСЛИ качество плохое ИЛИ сервис плохой ТО чаевые низкие
        ЕСЛИ сервис средний ТО чаевые средние
        ЕСЛИ сервис хороший ИЛИ качество хорошее ТО чаевые высокие
    """)

    sk = _build_sk([quality, service], [tip], step=0.25)
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
        ctrl.Rule(sk["quality"]["poor"] | sk["service"]["poor"], sk["tip"]["low"]),
        ctrl.Rule(sk["service"]["average"], sk["tip"]["medium"]),
        ctrl.Rule(sk["service"]["good"] | sk["quality"]["good"], sk["tip"]["high"]),
    ]))
    vals = [0, 1.5, 3, 4.25, 5, 6.5, 8, 9.75, 10]
    assert _compare(ours, sim, "tip", {"quality": vals, "service": vals}) == len(vals) ** 2


# ------------------------------------------------------------------ 2. три входа, трапеции, И/ИЛИ/НЕ
def test_three_inputs_with_not() -> None:
    lmh = lambda: [  # noqa: E731
        ("low", "низкий", Trapezoidal(0, 0, 0.2, 0.45)),
        ("mid", "средний", Triangular(0.25, 0.5, 0.75)),
        ("high", "высокий", Trapezoidal(0.55, 0.8, 1, 1)),
    ]
    noise = _var("noise", "шум", 0, 1, lmh())
    share = _var("share", "доля", 0, 1, lmh())
    asr = _var("asr", "распознавание", 0, 1, lmh())
    voice = _var("voice", "голос", 0, 1, lmh())

    ours = MamdaniSystem("Ввод", [noise, share, asr], [voice], resolution=201)
    ours.load_rules("""
        ЕСЛИ шум высокий ИЛИ распознавание низкое ТО голос низкий
        ЕСЛИ доля высокая И НЕ шум высокий ТО голос высокий
        ЕСЛИ доля средняя И распознавание высокое ТО голос средний
        ЕСЛИ (доля низкая ИЛИ шум средний) И распознавание средний ТО голос средний
        ЕСЛИ доля низкая И шум низкий ТО голос средний
    """)

    sk = _build_sk([noise, share, asr], [voice], step=0.005)
    n, s, a, v = sk["noise"], sk["share"], sk["asr"], sk["voice"]
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
        ctrl.Rule(n["high"] | a["low"], v["low"]),
        ctrl.Rule(s["high"] & ~n["high"], v["high"]),
        ctrl.Rule(s["mid"] & a["high"], v["mid"]),
        ctrl.Rule((s["low"] | n["mid"]) & a["mid"], v["mid"]),
        ctrl.Rule(s["low"] & n["low"], v["mid"]),
    ]))
    vals = [0.0, 0.3, 0.5, 0.65, 0.9]
    assert _compare(ours, sim, "voice", {"noise": vals, "share": vals, "asr": vals}) > 100


# ------------------------------------------------------------------ 3. гауссовы функции, два выхода
def test_gaussian_two_outputs() -> None:
    g = lambda: [  # noqa: E731
        ("low", "малое", Gaussian(0, 15)),
        ("mid", "среднее", Gaussian(50, 15)),
        ("high", "большое", Gaussian(100, 15)),
    ]
    opens = _var("opens", "подробнее", 0, 100, g())
    dwell = _var("dwell", "время", 0, 100, g())
    detail = _var("detail", "подробность", 0, 100, g())
    speak = _var("speak", "озвучка", 0, 100, g())

    ours = MamdaniSystem("Вывод", [opens, dwell], [detail, speak], resolution=201)
    ours.load_rules("""
        ЕСЛИ подробнее большое ТО подробность большое
        ЕСЛИ время малое И подробнее малое ТО подробность малое
        ЕСЛИ время среднее ТО подробность среднее И озвучка среднее
        ЕСЛИ время большое ТО озвучка большое
        ЕСЛИ подробнее малое ТО озвучка малое
    """)

    sk = _build_sk([opens, dwell], [detail, speak], step=0.5)
    o, d, de, sp = sk["opens"], sk["dwell"], sk["detail"], sk["speak"]
    sim = ctrl.ControlSystemSimulation(ctrl.ControlSystem([
        ctrl.Rule(o["high"], de["high"]),
        ctrl.Rule(d["low"] & o["low"], de["low"]),
        ctrl.Rule(d["mid"], (de["mid"], sp["mid"])),
        ctrl.Rule(d["high"], sp["high"]),
        ctrl.Rule(o["low"], sp["low"]),
    ]))
    vals = [0, 12.5, 30, 50, 71.5, 100]
    grid = {"opens": vals, "dwell": vals}
    assert _compare(ours, sim, "detail", grid) == len(vals) ** 2
    assert _compare(ours, sim, "speak", grid) == len(vals) ** 2


def test_our_centroid_is_exact() -> None:
    """Сравнение с численным интегралом на сетке из 2 млн точек."""
    low = Triangular(0, 0, 13)
    med = Triangular(0, 13, 25)
    quality = _var("quality", "качество", 0, 10, [("poor", "плохое", Triangular(0, 0, 5))])
    service = _var("service", "сервис", 0, 10, [("poor", "плохой", Triangular(0, 0, 5)),
                                               ("average", "средний", Triangular(0, 5, 10))])
    tip = _var("tip", "чаевые", 0, 25, [("low", "низкие", low), ("medium", "средние", med)])
    ours = MamdaniSystem("Чаевые", [quality, service], [tip], resolution=101)
    ours.load_rules("""
        ЕСЛИ качество плохое ИЛИ сервис плохой ТО чаевые низкие
        ЕСЛИ сервис средний ТО чаевые средние
    """)
    x = np.linspace(0, 25, 2_000_001)
    mu = np.maximum(low(x), np.minimum(0.3, med(x)))
    exact = np.trapezoid(x * mu, x) / np.trapezoid(mu, x)
    assert ours.infer({"quality": 0, "service": 1.5}).value("tip") == pytest.approx(exact, abs=1e-9)
