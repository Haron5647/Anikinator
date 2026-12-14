"""Функции принадлежности и лингвистические переменные."""
import numpy as np
import pytest

from fuzzy.mf import Cyclic, Gaussian, Trapezoidal, Triangular, make_mf
from fuzzy.variable import HEDGES, LinguisticVariable, Term, apply_hedges, normalize_word, variable_from_dict


def test_triangular_values() -> None:
    f = Triangular(0, 5, 10)
    assert f([0, 2.5, 5, 7.5, 10, -1, 11]).tolist() == [0, 0.5, 1, 0.5, 0, 0, 0]


def test_trapezoid_shoulders() -> None:
    left = Trapezoidal(0, 0, 2, 4)            # левое плечо
    right = Trapezoidal(6, 8, 10, 10)         # правое плечо
    assert left([0, 1, 3, 4]).tolist() == [1, 1, 0.5, 0]
    assert right([6, 7, 9, 10]).tolist() == [0, 0.5, 1, 1]


def test_trapezoid_rejects_bad_order() -> None:
    with pytest.raises(ValueError):
        Trapezoidal(0, 3, 2, 4)


def test_gaussian_peak_and_symmetry() -> None:
    g = Gaussian(5, 1)
    assert g(5) == pytest.approx(1.0)
    assert g(4) == pytest.approx(g(6))
    assert g(6) == pytest.approx(np.exp(-0.5))


def test_cyclic_night_wraps_midnight() -> None:
    night = Cyclic(Trapezoidal(21, 23, 29, 31), period=24)   # 23:00–05:00 полностью, склоны 21–23 и 5–7
    assert night([23, 0, 3, 5]).tolist() == [1, 1, 1, 1]
    assert night(22) == pytest.approx(0.5)
    assert night(6) == pytest.approx(0.5)
    assert night(12) == 0
    assert night(24 + 3) == pytest.approx(night(3))


def test_values_stay_in_unit_interval() -> None:
    xs = np.linspace(-50, 50, 1001)
    for f in [Triangular(-10, 0, 10), Trapezoidal(-5, 0, 5, 20), Gaussian(0, 7), Cyclic(Triangular(20, 24, 28), 24)]:
        mu = f(xs)
        assert mu.min() >= 0 and mu.max() <= 1


def test_make_mf_from_compact_spec() -> None:
    assert isinstance(make_mf(["tri", 0, 1, 2]), Triangular)
    assert isinstance(make_mf(["trap", 0, 1, 2, 3], period=24), Cyclic)
    with pytest.raises(ValueError):
        make_mf(["sigmoid", 1, 2])


def test_hedges() -> None:
    mu = np.array([0.0, 0.25, 1.0])
    assert apply_hedges(mu, ["очень"]).tolist() == [0, 0.0625, 1]
    assert apply_hedges(mu, ["слегка"]).tolist() == [0, 0.5, 1]
    # «очень слегка A» = очень(слегка(A)) = A
    assert apply_hedges(mu, ["очень", "слегка"]) == pytest.approx(mu)
    assert set(HEDGES) >= {"очень", "слегка"}


@pytest.mark.parametrize(
    "forms",
    [("высокий", "высокая", "высокое", "высоко"), ("низкий", "низкая", "низко"), ("средний", "средняя", "среднее")],
)
def test_normalize_word_merges_forms(forms: tuple[str, ...]) -> None:
    assert len({normalize_word(w) for w in forms}) == 1


def _noise() -> LinguisticVariable:
    return variable_from_dict(
        {
            "name": "noise", "label": "шум", "range": [30, 90], "unit": "дБ",
            "terms": {
                "low": {"label": "низкий", "mf": ["trap", 30, 30, 40, 55], "aliases": ["тихо"]},
                "mid": {"label": "средний", "mf": ["tri", 45, 60, 75]},
                "high": {"label": "высокий", "mf": ["trap", 65, 80, 90, 90]},
            },
        }
    )


def test_fuzzify_and_clip() -> None:
    v = _noise()
    assert v.fuzzify(50) == pytest.approx({"low": 1 / 3, "mid": 1 / 3, "high": 0})
    assert v.fuzzify(200) == v.fuzzify(90)         # за шкалой — как на краю
    assert v.fuzzify(0)["low"] == 1


def test_cyclic_variable_clips_by_modulo() -> None:
    t = variable_from_dict(
        {"name": "time", "label": "время", "range": [0, 24], "period": 24,
         "terms": {"night": {"label": "ночь", "mf": ["trap", 21, 23, 29, 31]}}}
    )
    assert t.clip(25) == 1
    assert t.fuzzify(-1)["night"] == 1


def test_find_term_by_form_and_alias() -> None:
    v = _noise()
    assert v.find_term("высокая") == "high"
    assert v.find_term("тихо") == "low"
    assert v.find_term("громко") is None


def test_indistinguishable_terms_rejected() -> None:
    with pytest.raises(ValueError):
        LinguisticVariable(
            "x", "икс", (0, 1),
            [Term("a", "высокий", Triangular(0, 0.5, 1)), Term("b", "высокая", Triangular(0, 0.5, 1))],
        )


def test_variable_to_dict_for_canvas() -> None:
    d = _noise().to_dict(resolution=11)
    assert len(d["x"]) == 11 and set(d["terms"]) == {"low", "mid", "high"}
    assert all(len(t["y"]) == 11 for t in d["terms"].values())
