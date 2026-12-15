"""Нечёткий профиль вкусов: формулы обновления из ТЗ."""
import numpy as np
import pytest

from core.config import load_config
from core.profile import TasteProfile

R = load_config()["recommender"]


def vec(*values: float) -> np.ndarray:
    return np.array(values, dtype=float)


def test_eta_schedule() -> None:
    p = TasteProfile(3)
    assert p.eta == pytest.approx(R["eta_start"])
    p.n_informative = 5
    assert p.eta == pytest.approx(max(R["eta_min"], R["eta_start"] * R["eta_decay"] ** 5))
    p.n_informative = 1000
    assert p.eta == R["eta_min"]


def test_chose_updates_like_and_dislike_exactly() -> None:
    p = TasteProfile(3, like=vec(0.5, 0, 0), dislike=vec(0, 0, 0))
    eta = p.eta
    a, b = vec(1, 0.5, 0), vec(1, 0, 1)
    p.chose(a, [b])
    # Like += η·a·(1 − Like)
    assert p.like == pytest.approx([0.5 + eta * 1 * 0.5, eta * 0.5, 0])
    # Dislike += η/2 · b·(1 − a) · (1 − Dislike): общий признак 0 не штрафуется
    assert p.dislike == pytest.approx([0, 0, eta / 2])
    assert p.n_informative == 1
    assert p.n_obs == pytest.approx([2, 0.5, 1])


def test_both_missed_penalizes_all_shown() -> None:
    p = TasteProfile(2)
    eta = p.eta
    p.both_missed([vec(1, 0), vec(0, 0.5)])
    assert p.dislike == pytest.approx([eta, eta * 0.5])
    assert p.like.sum() == 0


def test_watched_is_stronger() -> None:
    p, q = TasteProfile(1), TasteProfile(1)
    p.chose(vec(1))
    q.watched_title("x", vec(1), liked=True)
    assert q.like[0] == pytest.approx(R["watched_eta_mult"] * R["eta_start"])
    assert q.like[0] > p.like[0]
    assert q.watched == {"x": True}
    q.watched_title("y", vec(1), liked=False)
    assert q.dislike[0] > 0 and q.watched["y"] is False


def test_rejected_recommendation() -> None:
    p = TasteProfile(2)
    eta = p.eta
    p.rejected_recommendation(vec(0.4, 1))
    assert p.dislike == pytest.approx([eta * 0.4, eta])


def test_values_stay_in_unit_interval_after_many_updates() -> None:
    rng = np.random.default_rng(0)
    p = TasteProfile(10)
    for _ in range(500):
        t = rng.random(10)
        match rng.integers(4):
            case 0:
                p.chose(t, [rng.random(10)])
            case 1:
                p.both_missed([t])
            case 2:
                p.watched_title(str(rng.integers(1e6)), t, liked=bool(rng.integers(2)))
            case 3:
                p.rejected_recommendation(t)
    for v in (p.like, p.dislike):
        assert ((v >= 0) & (v <= 1)).all()


def test_volatility_is_mean_recent_like_change() -> None:
    p = TasteProfile(2)
    assert p.volatility == 0
    p.chose(vec(1, 0))
    first = p.like_deltas[-1]
    assert first == pytest.approx(R["eta_start"] / 2)
    p.both_missed([vec(1, 1)])                     # Like не меняется
    p.both_missed([vec(1, 1)])
    p.both_missed([vec(1, 1)])
    assert p.volatility == 0                       # окно — последние 3 шага


def test_questionnaire() -> None:
    p = TasteProfile(4)
    p.init_questionnaire(liked=[0], disliked=[1], favorites=[vec(0, 0, 1, 0.5)])
    assert p.like == pytest.approx([R["questionnaire_like"], 0, R["favorite_like"], R["favorite_like"] * 0.5])
    assert p.dislike[1] == R["questionnaire_dislike"]
    assert p.n_obs == pytest.approx([0, 0, 1, 0.5])
    assert p.n_informative == 0                    # анкета — не реакция


def test_uncertainty() -> None:
    p = TasteProfile(2, n_obs=vec(0, 3))
    assert p.uncertainty() == pytest.approx([1, 0.25])


def test_serialization_roundtrip() -> None:
    p = TasteProfile(3)
    p.chose(vec(1, 0.2, 0), [vec(0, 0, 1)])
    p.watched_title("al:1", vec(0, 1, 0), liked=True)
    q = TasteProfile.from_dict(p.to_dict())
    assert q.like == pytest.approx(p.like, abs=1e-5) and q.dislike == pytest.approx(p.dislike, abs=1e-5)
    assert q.n_informative == p.n_informative and q.watched == p.watched
    assert q.volatility == pytest.approx(p.volatility)


def test_intersect_for_watching_together() -> None:
    a = TasteProfile(2, like=vec(0.9, 0.1), dislike=vec(0, 0.5))
    b = TasteProfile(2, like=vec(0.3, 0.8), dislike=vec(0.6, 0))
    both = a.intersect(b)
    assert both.like == pytest.approx([0.3, 0.1])
    assert both.dislike == pytest.approx([0.6, 0.5])
