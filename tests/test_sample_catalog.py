"""Проверки маленького каталога в репозитории."""
import json

import pandas as pd
import pytest

from core.config import load_config
from data import tmdb_common as tm

CFG = load_config()
SAMPLE = CFG.path("sample_dir")


@pytest.fixture(scope="module")
def anime() -> list[dict]:
    return json.loads((SAMPLE / "anilist.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def shiki() -> list[dict]:
    return json.loads((SAMPLE / "shikimori.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def movies() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "tmdb_movies.csv")


@pytest.fixture(scope="module")
def tv() -> pd.DataFrame:
    return pd.read_csv(SAMPLE / "tmdb_tv.csv")


def test_total_is_about_300(anime, movies, tv) -> None:
    assert 250 <= len(anime) + len(movies) + len(tv) <= 350


def test_all_types_present(anime, movies, tv) -> None:
    counts = CFG["sample_catalog"]
    assert len(anime) == counts["anime"]
    assert tm.has_genre(movies, tm.ANIMATION).sum() == counts["cartoon_movies"]
    assert (~tm.has_genre(movies, tm.ANIMATION)).sum() == counts["movies"]
    assert tm.has_genre(tv, tm.ANIMATION).sum() == counts["cartoon_series"]
    assert (~tm.has_genre(tv, tm.ANIMATION)).sum() == counts["series"]


def test_no_adult_content(anime, movies, tv) -> None:
    assert not any(a["isAdult"] for a in anime)
    assert not any("Hentai" in a["genres"] for a in anime)
    for df in (movies, tv):
        assert not df["adult"].astype(str).str.lower().eq("true").any()


def test_no_japanese_animation_from_tmdb(movies, tv) -> None:
    for df in (movies, tv):
        assert not (tm.has_genre(df, tm.ANIMATION) & (df["original_language"] == "ja")).any()


def test_everything_has_poster_and_description(anime, movies, tv) -> None:
    assert all(a["coverImage"]["large"] and a["description"] for a in anime)
    for df in (movies, tv):
        assert df["poster_path"].notna().all()
        assert df["overview"].notna().all()


def test_russian_texts_for_anime(anime, shiki) -> None:
    by_mal = {int(s["malId"]) for s in shiki if s.get("russian")}
    with_mal = [a for a in anime if a.get("idMal")]
    covered = sum(1 for a in with_mal if a["idMal"] in by_mal)
    assert covered / len(with_mal) > 0.95


def test_no_duplicate_ids(anime, movies, tv) -> None:
    assert len({a["id"] for a in anime}) == len(anime)
    assert movies["id"].is_unique and tv["id"].is_unique


@pytest.mark.network
def test_anilist_reachable() -> None:
    """Запуск: pytest -m network"""
    from data.sources import anilist_client, anilist_page

    media, _ = anilist_page(anilist_client(), 1)
    assert media
