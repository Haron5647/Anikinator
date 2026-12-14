"""Вывод Мамдани: ручной расчёт, дефаззификация, граничные случаи."""
import numpy as np
import pytest

from fuzzy.mamdani import MamdaniSystem, bisector, centroid, mean_of_maximum, system_from_spec
from fuzzy.variable import variable_from_dict

LMH = {
    "low": {"label": "низкий", "mf": ["trap", 0, 0, 2, 5]},
    "mid": {"label": "средний", "mf": ["tri", 2, 5, 8]},
    "high": {"label": "высокий", "mf": ["trap", 5, 8, 10, 10]},
}

SPEC = {
    "name": "Тест",
    "resolution": 1001,
    "inputs": [
        {"name": "a", "label": "вход а", "range": [0, 10], "terms": LMH},
        {"name": "b", "label": "вход бэ", "range": [0, 10], "terms": LMH},
    ],
    "outputs": [{"name": "y", "label": "выход", "range": [0, 10], "terms": LMH}],
    "defaults": {"y": 1.5},
}

RULES = """
ЕСЛИ вход а низкий ТО выход низкий
ЕСЛИ вход а высокий И вход бэ высокий ТО выход высокий
ЕСЛИ вход а средний ИЛИ вход бэ средний ТО выход средний
"""


@pytest.fixture()
def system() -> MamdaniSystem:
    return system_from_spec(SPEC, RULES)


def test_centroid_of_symmetric_triangle() -> None:
    x = np.linspace(0, 10, 101)
    mu = np.interp(x, [2, 5, 8], [0, 1, 0])
    assert centroid(x, mu) == pytest.approx(5.0)
    assert bisector(x, mu) == pytest.approx(5.0)
    assert mean_of_maximum(x, mu) == pytest.approx(5.0)


def test_centroid_exact_for_right_triangle() -> None:
    # прямоугольный треугольник 0..3 с вершиной в 0: центр тяжести в 1
    x = np.linspace(0, 3, 4)
    assert centroid(x, np.array([1.0, 2 / 3, 1 / 3, 0.0])) == pytest.approx(1.0)


def test_empty_set_raises() -> None:
    with pytest.raises(ZeroDivisionError):
        centroid(np.linspace(0, 1, 5), np.zeros(5))


def test_single_rule_fires_fully(system: MamdaniSystem) -> None:
    # а = 0 → только «низкий» (μ=1), бэ = 0 → среднее/высокое не срабатывают
    r = system.infer({"a": 0, "b": 0})
    assert [a.rule.id for a in r.fired()] == ["R1"]
    # центроид трапеции (0,0,2,5): площадь 3.5, момент 2 + 4.5 → ≈1.857
    expected = centroid(system.grids["y"], system.outputs["y"].membership("low", system.grids["y"]))
    assert r.value("y") == pytest.approx(expected)
    assert r.value("y") == pytest.approx(13 / 7, abs=1e-3)


def test_hand_computed_strengths(system: MamdaniSystem) -> None:
    r = system.infer({"a": 6.5, "b": 9})
    # μa: mid=0.5, high=0.5; μb: high=1, mid=0
    s = {a.rule.id: a.strength for a in r.activations}
    assert s == pytest.approx({"R1": 0.0, "R2": 0.5, "R3": 0.5})
    # выходное множество = max(min(0.5, mid), min(0.5, high))
    x = system.grids["y"]
    out = system.outputs["y"]
    expected = np.maximum(np.minimum(0.5, out.membership("mid", x)), np.minimum(0.5, out.membership("high", x)))
    res = r.outputs["y"]
    # шкала уточнена точками среза, в узлах исходной сетки значения те же
    assert np.interp(x, res.x, res.mu) == pytest.approx(expected)
    assert r.value("y") == pytest.approx(centroid(res.x, res.mu))
    assert r.value("y") == pytest.approx(centroid(x, expected), abs=1e-3)


@pytest.mark.parametrize("point", [{"a": 6.5, "b": 9}, {"a": 3.3, "b": 7.1}, {"a": 0.7, "b": 4.4}])
def test_centroid_does_not_depend_on_grid_step(point: dict[str, float]) -> None:
    """Благодаря точкам среза грубая сетка (шаг 1) даёт тот же ответ, что и мелкая (шаг 0.01)."""
    coarse = system_from_spec({**SPEC, "resolution": 11}, RULES).infer(point)
    fine = system_from_spec(SPEC, RULES).infer(point)
    assert coarse.value("y") == pytest.approx(fine.value("y"), abs=1e-9)


def test_output_monotone_in_input(system: MamdaniSystem) -> None:
    ys = [system.infer({"a": a, "b": 10}).value("y") for a in np.linspace(0, 10, 21)]
    assert all(b >= a - 1e-9 for a, b in zip(ys, ys[1:]))


def test_fallback_when_nothing_fires() -> None:
    sys2 = system_from_spec(SPEC, "ЕСЛИ вход а высокий ТО выход высокий")
    r = sys2.infer({"a": 0, "b": 0})
    assert r.outputs["y"].fallback and r.value("y") == 1.5


def test_inputs_out_of_range_are_clipped(system: MamdaniSystem) -> None:
    assert system.infer({"a": -100, "b": 50}).crisp == system.infer({"a": 0, "b": 10}).crisp


def test_missing_input_raises(system: MamdaniSystem) -> None:
    with pytest.raises(KeyError):
        system.infer({"a": 1})


def test_unknown_variable_in_rule_is_rejected() -> None:
    from fuzzy.rules import RuleSyntaxError

    with pytest.raises(RuleSyntaxError):
        system_from_spec(SPEC, "ЕСЛИ вход цэ низкий ТО выход низкий")


def test_result_to_dict_for_ui(system: MamdaniSystem) -> None:
    d = system.infer({"a": 6.5, "b": 9}).to_dict()
    assert set(d) == {"system", "inputs", "memberships", "rules", "outputs"}
    assert len(d["rules"]) == 3 and "strength" in d["rules"][0] and "text" in d["rules"][0]
    assert len(d["outputs"]["y"]["x"]) == len(d["outputs"]["y"]["mu"]) == 101
    desc = system.describe()
    assert set(desc["inputs"]) == {"a", "b"} and len(desc["rules"]) == 3


def test_coverage_finds_gap_and_full_base(system: MamdaniSystem) -> None:
    # в RULES нет случая «а высокий, бэ низкий» — проверка полноты его находит
    worst, point = system.coverage(points_per_input=6)
    assert worst == 0 and point["a"] >= 8 and point["b"] <= 2
    full = system_from_spec(SPEC, RULES + "ЕСЛИ вход а высокий И вход бэ низкий ТО выход высокий")
    assert full.coverage(points_per_input=6)[0] > 0
    gap = system_from_spec(SPEC, "ЕСЛИ вход а низкий ТО выход низкий")
    worst_gap, point = gap.coverage(points_per_input=6)
    assert worst_gap == 0 and point["a"] > 4


def test_alternative_operators() -> None:
    spec = {**SPEC, "ops": {"and": "prod", "or": "probor", "implication": "prod", "defuzzification": "mom"}}
    r = system_from_spec(spec, RULES).infer({"a": 6.5, "b": 9})
    s = {a.rule.id: a.strength for a in r.activations}
    assert s["R2"] == pytest.approx(0.5 * 1.0)
    assert s["R3"] == pytest.approx(0.5 + 0 - 0)
