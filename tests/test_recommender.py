"""Подбор: формулы подходящести, фильтры, стадии, разведка, объяснения."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.catalog import Catalog, catalog_dir, load_catalog
from core.config import load_config
from core.nlu import parse_query
from core.profile import TasteProfile
from core.recommender import (
    Recommender, SelectionSession, SessionParams, format_duration, franchise_key, simple_pace,
)
from core.search import TitleIndex

R = load_config()["recommender"]
FEATS = ["comedy", "horror", "space", "drama"]
LABELS = {"comedy": "комедия", "horror": "ужасы", "space": "космос", "drama": "драма"}


def mini_catalog() -> Catalog:
    rows = [
        # uid, type, title, duration, score, votes, light, tension, features
        ("a", "anime", "Смешное аниме", 100, 0.8, 1000, 0.9, 0.2, [1, 0, 0, 0]),
        ("b", "movie", "Страшный фильм", 110, 0.7, 1000, 0.1, 0.9, [0, 1, 0, 0.5]),
        ("c", "movie", "Космическая драма", 150, 0.9, 1000, 0.3, 0.6, [0, 0, 1, 1]),
        ("d", "series", "Длинный ситком", 3000, 0.75, 1000, 0.9, 0.2, [1, 0, 0, 0.3]),
        ("e", "cartoon", "Космокомедия", 90, 0.6, 1000, 0.8, 0.4, [0.7, 0, 0.8, 0]),
        ("f", "anime", "Смешное аниме 2", 100, 0.8, 1000, 0.9, 0.2, [1, 0, 0, 0]),
    ]
    df = pd.DataFrame([
        {"uid": u, "type": t, "title": ti, "title_orig": ti, "title_en": ti, "duration_min": float(d),
         "episodes": 1, "episode_minutes": float(d), "score": s, "votes": v, "lightness": li, "tension": te,
         "main_feature": FEATS[int(np.argmax(f))], "top_features": [FEATS[int(np.argmax(f))]],
         "desc_short": "x", "desc_full": "x", "year": 2000}
        for u, t, ti, d, s, v, li, te, f in rows
    ])
    feats = np.array([r[-1] for r in rows], dtype=np.float32)
    return Catalog(df, feats, FEATS, LABELS, "test")


@pytest.fixture()
def cat() -> Catalog:
    return mini_catalog()


@pytest.fixture()
def rec(cat: Catalog) -> Recommender:
    return Recommender(cat)


def test_score_formula_exact(cat: Catalog, rec: Recommender) -> None:
    prof = TasteProfile(4, like=np.array([0.8, 0, 0.5, 0]), dislike=np.array([0, 0.6, 0, 0.2]))
    params = SessionParams.build(cat, mood="laugh", time_budget="evening")
    f = rec.factors(prof, params)
    i = 4  # «Космокомедия»: t = (0.7, 0, 0.8, 0)
    t = np.array([0.7, 0, 0.8, 0])
    like = R["like_floor"] + (1 - R["like_floor"]) * (min(0.8, 0.7) + min(0.5, 0.8)) / t.sum()
    dis = 0.0
    target = np.array(load_config()["moods"]["laugh"])
    mood = 1 - max(abs(0.8 - target[0]), abs(0.4 - target[1]))
    time = 1.0                                       # 90 мин внутри плато «вечера»
    quality = R["score_quality_base"] + (1 - R["score_quality_base"]) * rec.rating[i]
    assert f["like"][i] == pytest.approx(like)
    assert f["dis"][i] == pytest.approx(dis)
    assert f["mood"][i] == pytest.approx(mood)
    assert f["time"][i] == pytest.approx(time)
    assert f["score"][i] == pytest.approx(like * (1 - dis) * mood * time * quality)


def test_empty_profile_does_not_zero_out(cat: Catalog, rec: Recommender) -> None:
    f = rec.factors(TasteProfile(4), SessionParams())
    assert (f["like"] == pytest.approx(R["like_floor"]))
    assert (f["score"] > 0).all()


def test_time_budget_excludes_long_series(cat: Catalog, rec: Recommender) -> None:
    f = rec.factors(TasteProfile(4), SessionParams.build(cat, time_budget="evening"))
    assert f["time"][3] == 0.0                     # 3000 мин не влезает в вечер


def test_dislike_lowers_score(cat: Catalog, rec: Recommender) -> None:
    base = rec.factors(TasteProfile(4), SessionParams())["score"]
    hates_horror = TasteProfile(4, dislike=np.array([0, 1.0, 0, 0]))
    after = rec.factors(hates_horror, SessionParams())["score"]
    assert after[1] < base[1] and after[0] == pytest.approx(base[0])


def test_hard_filters(cat: Catalog, rec: Recommender) -> None:
    prof = TasteProfile(4)
    prof.watched["c"] = True
    params = SessionParams.build(cat, types=["movie", "anime"])
    mask = rec.candidates(prof, params, exclude={"a"})
    assert [cat.df.at[i, "uid"] for i in np.flatnonzero(mask)] == ["b", "f"]


def test_stages_and_diversity(cat: Catalog, rec: Recommender) -> None:
    prof = TasteProfile(4, like=np.array([1.0, 0, 0, 0]))
    params = SessionParams()
    assert len(rec.select(prof, params, "recommend", 3)) == 1
    refine = rec.select(prof, params, "refine", 3)
    titles = [cat.df.at[c.index, "title"] for c in refine]
    # «Смешное аниме» и «Смешное аниме 2» — одна франшиза, вместе не показываются
    assert not {"Смешное аниме", "Смешное аниме 2"} <= set(titles)
    mains = [cat.df.at[c.index, "main_feature"] for c in refine]
    assert len(set(mains)) == len(mains)
    explore = rec.select(prof, params, "explore", 3)
    assert [c.role for c in explore] == ["best", "explore", "explore"]
    with pytest.raises(ValueError):
        rec.select(prof, params, "dance", 2)


def test_explore_prefers_unobserved_features(cat: Catalog, rec: Recommender) -> None:
    # о комедии и ужасах знаем много, о космосе и драме — ничего
    prof = TasteProfile(4, n_obs=np.array([50.0, 50.0, 0, 0]))
    ex = rec.explore_scores(prof, rec.factors(prof, SessionParams()))
    assert int(np.argmax(ex)) == 2                  # «Космическая драма»


def test_surprise_is_reproducible(cat: Catalog, rec: Recommender) -> None:
    a = rec.surprise(TasteProfile(4), SessionParams(), rng=np.random.default_rng(1))
    b = rec.surprise(TasteProfile(4), SessionParams(), rng=np.random.default_rng(1))
    assert a is not None and a.uid == b.uid and a.role == "surprise"


def test_reference_and_shorter(cat: Catalog, rec: Recommender) -> None:
    params = SessionParams.build(cat, reference_uid="c", comparative="shorter")
    assert params.budget_trapezoid == (0, 0, R["shorter_factor"] * 150, 150)
    f = rec.factors(TasteProfile(4), params)
    cards = rec.select(TasteProfile(4), params, "refine", 2)
    assert "c" not in [c.uid for c in cards]        # сам эталон не предлагаем
    assert f["time"][2] == 0.0                     # такой же длинный — не «короче»
    # «Космокомедия» ближе к «Космической драме», чем «Смешное аниме»
    assert f["like"][4] > f["like"][0]


def test_mood_target_moves_toward_choice(cat: Catalog, rec: Recommender) -> None:
    s = SelectionSession(rec, TasteProfile(4), SessionParams.build(cat, mood="relax"))
    before = s.params.mood_target.copy()
    s.next_cards("refine", 3)
    s.current = [rec._card(1, "best", rec.factors(s.profile, s.params))]
    eta = s.profile.eta
    s.choose("b")
    assert s.params.mood_target == pytest.approx(before + eta * (rec.mood[1] - before))


def test_session_flow(cat: Catalog, rec: Recommender) -> None:
    s = SelectionSession(rec, TasteProfile(4), SessionParams())
    cards = s.next_cards("explore", 3)
    s.choose(cards[0].uid)
    assert s.profile.n_informative == 1
    s.next_cards("refine", 2)
    s.both_missed()
    s.both_missed()
    assert s.both_missed_streak == 2
    rec_card = s.next_cards("recommend", 1)[0]
    s.reject_recommendation(rec_card.uid)
    assert s.after_rejection and rec_card.uid in s._exclude()
    assert simple_pace(10, 0.9, 0, after_rejection=True).stage == "refine"


def test_explanation_text(cat: Catalog, rec: Recommender) -> None:
    prof = TasteProfile(4, like=np.array([0, 0, 0.9, 0.6]))
    params = SessionParams.build(cat, mood="thrill", time_budget="evening")
    e = rec.explain(2, prof, params)
    assert e.text.startswith("Тебе по вкусу космос")
    assert "хочется понервничать" in e.text and "идёт 2 ч 30 мин" in e.text
    assert e.parts["features"] == ["space", "drama"]


def test_explanation_has_no_gendered_verbs(cat: Catalog, rec: Recommender) -> None:
    text = rec.explain(0, TasteProfile(4), SessionParams()).text
    assert "О твоих вкусах пока мало известно" in text
    for word in ("рассказал", "хотел", "выбрал", "смотрел"):
        assert word not in text


@pytest.mark.parametrize("minutes, episodes, ep, expected", [
    (45, 1, 45, "45 мин"), (120, 1, 120, "2 ч"), (149, 1, 149, "2 ч 29 мин"),
    (288, 12, 24, "12 серий по 24 мин, всего около 5 ч"), (44, 2, 22, "2 серии по 22 мин, всего 44 мин"),
    (21 * 24, 21, 24, "21 серия по 24 мин, всего около 8 ч"),
])
def test_format_duration(minutes, episodes, ep, expected) -> None:
    assert format_duration(minutes, episodes, ep) == expected


@pytest.mark.parametrize("title, key", [
    ("Атака титанов 3: Часть 2", "атака титанов"), ("Шрек 2", "шрек"), ("Шрек Третий", "шрек третий"),
    ("Врата Штейна: Найти недостающее звено", "врата штейна"), ("Naruto Season 2", "naruto"),
])
def test_franchise_key(title: str, key: str) -> None:
    assert franchise_key(title) == key


# ------------------------------------------------------------------ на реальном маленьком каталоге
@pytest.fixture(scope="module")
def sample() -> tuple[Catalog, Recommender, TitleIndex]:
    c = load_catalog(catalog_dir(prefer_full=False))
    return c, Recommender(c), TitleIndex(c)


def test_free_query_end_to_end(sample) -> None:
    c, rec, ix = sample
    empty = TasteProfile(len(c.feature_names))
    # в маленьком каталоге в «вечер» из аниме влезают только полнометражки — проверяем тип и время
    params = SessionParams.from_intent(c, parse_query("хочу смешное аниме на вечер", ix))
    cards = rec.select(empty, params, "refine", 3)
    assert cards and all(c.df.at[x.index, "type"] == "anime" for x in cards)
    assert all(x.factors["time"] > 0 for x in cards)
    # без ограничения по времени первой идёт комедия
    params = SessionParams.from_intent(c, parse_query("хочу смешное аниме", ix))
    top = rec.select(empty, params, "refine", 1)[0].index
    assert c.features[top][c.feature_names.index("comedy")] > 0.5


def test_simulated_user_converges(sample) -> None:
    """Пользователь со скрытым вкусом («как Тетрадь смерти») за ≤ 12 шагов получает подходящую рекомендацию."""
    c, rec, ix = sample
    ref = ix.best("Тетрадь смерти")
    hidden = c.features[ref.index].astype(float)
    sim = lambda i: np.minimum(hidden, rec.T[i]).sum() / np.maximum(hidden, rec.T[i]).sum()  # noqa: E731
    s = SelectionSession(rec, TasteProfile(len(c.feature_names)), SessionParams.build(c, types=["anime"]))
    s.rejected.add(ref.uid)
    for _ in range(12):
        pace = simple_pace(s.profile.n_informative, s.best_score(), s.both_missed_streak, s.after_rejection)
        cards = s.next_cards(pace.stage, pace.k)
        if pace.stage == "recommend":
            if sim(cards[0].index) >= 0.4:
                return
            s.reject_recommendation(cards[0].uid)
        else:
            s.choose(max(cards, key=lambda x: sim(x.index)).uid)
    pytest.fail("подбор не сошёлся за 12 шагов")
