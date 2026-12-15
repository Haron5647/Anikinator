"""Таблицы соответствия, очистка текстов и сборка каталога."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.catalog import load_catalog
from core.config import load_config
from data import build_catalog as bc
from data.load_tmdb_dumps import filter_movies, filter_tv
from data.mappings import load_mappings
from data.text import clean_description, short_description

CFG = load_config()
M = load_mappings()


# ------------------------------------------------------------------ таблицы
def test_feature_space_size() -> None:
    assert 30 <= len(M.features) <= 40


def test_every_feature_has_label_and_mood() -> None:
    assert set(M.labels) == set(M.features)
    assert M.moods.shape == (len(M.features), 2)
    assert ((M.moods >= 0) & (M.moods <= 1)).all()


def test_mapping_weights_in_unit_interval() -> None:
    for table in (M.anilist_genres, M.anilist_tags, M.tmdb_genres, M.tmdb_keywords):
        for weights in table.values():
            assert all(0 < w <= 1 for w in weights.values())


def test_every_feature_reachable_from_some_source() -> None:
    reachable = set()
    for table in (M.anilist_genres, M.anilist_tags, M.tmdb_genres, M.tmdb_keywords):
        for weights in table.values():
            reachable |= set(weights)
    assert reachable == set(M.features)


# ------------------------------------------------------------------ тексты
def test_clean_shikimori_markup() -> None:
    raw = "Изнывающий от скуки [[Синигами]] [character=1]Рюк[/character] [リューク] бросает [[Тетрадь|тетрадь]].\n[spoiler]x[/spoiler]"
    assert clean_description(raw) == "Изнывающий от скуки Синигами Рюк бросает тетрадь.\nx"


def test_clean_anilist_html_and_source() -> None:
    raw = "The story of <i>Edward</i>.<br><br>\n(Source: Crunchyroll)"
    assert clean_description(raw) == "The story of Edward."


def test_short_description() -> None:
    text = "Первое предложение. Второе предложение! Третье предложение."
    assert short_description(text, 2) == "Первое предложение. Второе предложение!"
    long = "Слово " * 100
    s = short_description(long, 2, 50)
    assert len(s) <= 51 and s.endswith("…")


# ------------------------------------------------------------------ признаки
def test_anime_features_spoilers_skipped_and_rank_used() -> None:
    a = {
        "genres": ["Comedy", "Ecchi"],
        "tags": [
            {"name": "Space", "rank": 80, "isGeneralSpoiler": False, "isMediaSpoiler": False},
            {"name": "Time Loop", "rank": 90, "isGeneralSpoiler": True, "isMediaSpoiler": False},
        ],
    }
    mu = bc.anime_features(a, M)
    assert mu[M.index("comedy")] == 1.0
    assert mu[M.index("space")] == pytest.approx(0.8)
    assert mu[M.index("time_travel")] == 0.0      # спойлер
    assert mu.sum() == pytest.approx(1.8)          # Ecchi не отображается


def test_tmdb_features_first_genre_and_keywords() -> None:
    mu = bc.tmdb_features("Animation, Comedy, Family", "talking animal, friendship", M, CFG["catalog"]["tmdb_genre_mu"])
    assert mu[M.index("comedy")] == 1.0            # Animation не признак, первый отображённый — Comedy
    assert mu[M.index("family")] == pytest.approx(0.7)
    assert mu[M.index("talking_animals")] == pytest.approx(0.6)


def test_mood_is_weighted_mean() -> None:
    mu = np.zeros(len(M.features))
    mu[M.index("comedy")] = 1.0
    mu[M.index("horror")] = 1.0
    light, tense = bc.mood_of(mu, M)
    assert light == pytest.approx((M.moods[M.index("comedy"), 0] + M.moods[M.index("horror"), 0]) / 2)
    assert bc.mood_of(np.zeros(len(M.features)), M) == tuple(M.default_mood)


def test_episode_minutes_default_when_zero() -> None:
    defaults = CFG["catalog"]["default_episode_minutes"]
    assert bc._episode_minutes(pd.Series({"episode_run_time": 0, "genres": "Animation, Comedy"}), defaults) == defaults["animation"]
    assert bc._episode_minutes(pd.Series({"episode_run_time": "50", "genres": "Drama"}), defaults) == 50


# ------------------------------------------------------------------ фильтры TMDB
def _movie(**kw):
    base = dict(id=1, title="T", original_title="T", original_language="en", vote_average=7.0, vote_count=1000,
                status="Released", release_date="2000-01-01", runtime=90, adult=False, overview="x" * 40,
                tagline="", popularity=1.0, poster_path="/p.jpg", genres="Drama", keywords="", imdb_id="tt1")
    base.update(kw)
    return base


def test_filter_movies_rules() -> None:
    mv = CFG["catalog"]["min_popularity"]
    df = pd.DataFrame([
        _movie(id=1),                                                  # ок, movie
        _movie(id=2, genres="Animation, Family", vote_count=mv["cartoon"]),  # ок, cartoon
        _movie(id=3, genres="Animation", original_language="ja"),      # японская анимация — в AniList
        _movie(id=4, adult=True),
        _movie(id=5, poster_path=None),
        _movie(id=6, vote_count=mv["movie"] - 1),
        _movie(id=7, runtime=0),
    ])
    out = filter_movies(df, mv)
    assert out.set_index("id")["kind"].to_dict() == {1: "movie", 2: "cartoon"}


def test_filter_tv_excludes_reality() -> None:
    mv = CFG["catalog"]["min_popularity"]
    row = dict(id=1, name="S", original_name="S", original_language="en", vote_average=8, vote_count=10_000,
               first_air_date="2010-01-01", last_air_date="2012-01-01", number_of_seasons=1, number_of_episodes=10,
               episode_run_time=0, adult=False, overview="x" * 40, tagline="", popularity=1, poster_path="/p.jpg",
               genres="Drama", type="Scripted", status="Ended", origin_country="US")
    df = pd.DataFrame([row, {**row, "id": 2, "type": "Reality"}])
    assert filter_tv(df, mv)["id"].tolist() == [1]


# ------------------------------------------------------------------ сборка маленького каталога
@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    anime, shiki, movies, tv, ru, wikidata_ru = bc.load_sources(sample=True)
    items = bc.anime_items(anime, shiki, M, CFG) + bc.tmdb_items(movies, tv, ru, M, CFG, wikidata_ru)
    df, feats = bc.assemble(items, M, CFG)
    out = tmp_path_factory.mktemp("catalog")
    bc.save(df, feats, out, M, "sample")
    return out


def test_built_sample_catalog(built: Path) -> None:
    cat = load_catalog(built)
    df, f = cat.df, cat.features
    assert 290 <= len(df) <= 300 and f.shape == (len(df), len(M.features))
    assert set(df["type"]) == {"anime", "cartoon", "movie", "series"}
    assert df["uid"].is_unique
    assert ((f >= 0) & (f <= 1)).all()
    assert (f.sum(axis=1) > 0).all(), "тайтлы без признаков отброшены"
    assert df["duration_min"].gt(0).all()
    assert df["score"].between(0, 1).all()
    assert df[["lightness", "tension"]].stack().between(0, 1).all()
    assert df["desc_short"].str.len().between(1, CFG["catalog"]["short_description_max_chars"] + 1).all()
    assert df["poster_url"].str.startswith("https://").all()


def test_anime_has_russian_titles(built: Path) -> None:
    df = load_catalog(built).df
    anime = df[df["type"] == "anime"]
    assert (anime["desc_lang"] == "ru").mean() > 0.95
    assert anime["title"].str.contains("[А-Яа-яЁё]").mean() > 0.9
    assert "Унесённые призраками" in set(anime["title"])


def test_moods_make_sense(built: Path) -> None:
    df = load_catalog(built).df.set_index("title")
    assert df.loc["Тетрадь смерти", "tension"] > df.loc["Шрек", "tension"]
    assert df.loc["Шрек", "lightness"] > df.loc["Тетрадь смерти", "lightness"]


def test_tmdb_titles_russian_from_wikidata(built: Path) -> None:
    df = load_catalog(built).df
    tmdb = df[df["source"] == "tmdb"]
    assert tmdb["title"].str.contains("[А-Яа-яЁё]").mean() > 0.8
    shrek = df[df["title"] == "Шрек"].iloc[0]
    assert shrek["title_en"] == "Shrek"


def test_trailers_from_anilist(built: Path) -> None:
    df = load_catalog(built).df
    assert df.loc[df["type"] == "anime", "trailer_youtube"].notna().mean() > 0.5


# ------------------------------------------------------------------ окна AniList (без сети)
def test_anilist_windows_past_page_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """AniList отдаёт максимум 100 страниц на запрос — загрузчик переходит к следующему окну."""
    from data import fetch_anilist as fa

    pops = list(range(10_000, 10_000 - 250, -1))           # 250 тайтлов, популярность убывает
    per_page = 2
    monkeypatch.setattr(fa, "ANILIST_MAX_PAGES", 50)        # окно = 100 тайтлов
    monkeypatch.setattr(fa, "anilist_client", lambda: None)

    def fake_page(_client, page, min_popularity=0, max_popularity=None):
        pool = [p for p in pops if p > min_popularity and (max_popularity is None or p < max_popularity)]
        if page > 50:
            raise AssertionError("запрошена страница за пределом окна")
        chunk = pool[(page - 1) * per_page : page * per_page]
        media = [{"id": p, "popularity": p, "genres": [], "isAdult": False} for p in chunk]
        return media, page * per_page < len(pool)

    monkeypatch.setattr(fa, "anilist_page", fake_page)
    got = fa.fetch_from_anilist(min_popularity=0)
    assert [m["id"] for m in got] == pops
