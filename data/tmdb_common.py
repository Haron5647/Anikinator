"""Чтение дампов TMDB (Kaggle) и общие фильтры для фильмов и сериалов."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MOVIE_COLUMNS = [
    "id", "title", "original_title", "original_language", "vote_average", "vote_count",
    "status", "release_date", "runtime", "adult", "overview", "tagline", "popularity",
    "poster_path", "genres", "keywords", "imdb_id",
]

TV_COLUMNS = [
    "id", "name", "original_name", "original_language", "vote_average", "vote_count",
    "first_air_date", "last_air_date", "number_of_seasons", "number_of_episodes",
    "episode_run_time", "adult", "overview", "tagline", "popularity", "poster_path",
    "genres", "type", "status", "origin_country",
]

ANIMATION = "Animation"


def read_movies(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=MOVIE_COLUMNS, dtype={"imdb_id": "string"}, low_memory=False)


def read_tv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, usecols=TV_COLUMNS, low_memory=False)


def _truthy(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1"})


def has_genre(df: pd.DataFrame, genre: str) -> pd.Series:
    return df["genres"].fillna("").str.split(r",\s*").apply(lambda gs: genre in gs)


def base_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Без взрослого контента, с постером и описанием, без японской анимации."""
    ok = ~_truthy(df["adult"])
    ok &= df["poster_path"].fillna("").str.len() > 0
    ok &= df["overview"].fillna("").str.strip().str.len() > 20
    # японскую анимацию берём только из AniList — источник правды по аниме
    ok &= ~(has_genre(df, ANIMATION) & (df["original_language"] == "ja"))
    return df[ok]
