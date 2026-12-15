"""Сборка каталога: catalog.parquet + features.npy + catalog_meta.json.

Склеивает аниме (AniList + русские тексты Shikimori) и тайтлы TMDB,
переводит жанры и теги в общее пространство признаков (нечёткие множества),
считает настроение по двум осям, длительность, нормированную оценку.

Источники:
  полные   — data/snapshots/*.gz (после fetch_anilist, fetch_shikimori, load_tmdb_dumps) → data/catalog/
  --sample — data/sample_catalog/*                                                         → data/sample_catalog/built/

Запуск:
  python -m data.build_catalog
  python -m data.build_catalog --sample
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from core.config import load_config
from data.mappings import FeatureWeights, Mappings, load_mappings
from data.snapshots_io import read_json_gz
from data.text import clean_description, short_description

log = logging.getLogger("build_catalog")

TYPES = ("anime", "cartoon", "movie", "series")


@dataclass
class Item:
    """Один тайтл до записи в parquet."""

    row: dict[str, Any]
    features: np.ndarray


# ------------------------------------------------------------------ признаки и настроение
def _add(mu: np.ndarray, m: Mappings, weights: FeatureWeights, degree: float) -> None:
    """μ(признак) = max(μ, degree · вес) — объединение нечётких множеств."""
    for feat, w in weights.items():
        i = m.index(feat)
        mu[i] = max(mu[i], degree * w)


def anime_features(a: dict[str, Any], m: Mappings) -> np.ndarray:
    mu = np.zeros(len(m.features))
    for g in a.get("genres") or []:
        if g in m.anilist_genres:
            _add(mu, m, m.anilist_genres[g], 1.0)
    for t in a.get("tags") or []:
        if t.get("isGeneralSpoiler") or t.get("isMediaSpoiler"):
            continue  # спойлерные теги не используем
        if t["name"] in m.anilist_tags:
            _add(mu, m, m.anilist_tags[t["name"]], (t.get("rank") or 0) / 100.0)
    return mu


def _split(value: Any) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    return [s.strip() for s in value.split(",") if s.strip()]


def tmdb_features(genres: str, keywords: str | None, m: Mappings, mu_cfg: dict[str, float]) -> np.ndarray:
    mu = np.zeros(len(m.features))
    mapped = [g for g in _split(genres) if g in m.tmdb_genres]
    for n, g in enumerate(mapped):
        _add(mu, m, m.tmdb_genres[g], mu_cfg["first"] if n == 0 else mu_cfg["other"])
    for k in _split(keywords):
        if k in m.tmdb_keywords:
            _add(mu, m, m.tmdb_keywords[k], mu_cfg["keyword_theme"])
    return mu


def mood_of(mu: np.ndarray, m: Mappings) -> tuple[float, float]:
    """Настроение = среднее mood признаков, взвешенное степенями принадлежности."""
    total = mu.sum()
    if total <= 0:
        return m.default_mood
    light, tense = (mu @ m.moods) / total
    return float(light), float(tense)


def top_features(mu: np.ndarray, m: Mappings, k: int = 3) -> list[str]:
    order = np.argsort(-mu, kind="stable")
    return [m.features[i] for i in order[:k] if mu[i] > 0]


# ------------------------------------------------------------------ аниме
def _year(date: dict[str, Any] | None) -> int | None:
    return (date or {}).get("year")


def anime_items(anime: Iterable[dict[str, Any]], shiki: Iterable[dict[str, Any]], m: Mappings, cfg: dict[str, Any]) -> list[Item]:
    ru = {int(s["malId"]): s for s in shiki if s.get("malId")}
    c = cfg["catalog"]
    min_pop = c["min_popularity"]["anime"]
    out: list[Item] = []
    excluded = set(c.get("exclude_anilist_genres", ["Hentai"]))
    excluded_formats = set(c.get("exclude_anime_formats", []))
    for a in anime:
        if a.get("isAdult") or excluded & set(a.get("genres") or []):
            continue
        if a.get("format") in excluded_formats:
            continue
        pop = a.get("popularity")
        if pop is not None and pop < min_pop:
            continue
        poster = (a.get("coverImage") or {}).get("large")
        s = ru.get(a.get("idMal") or -1, {})
        desc_ru = clean_description(s.get("description"))
        desc_en = clean_description(a.get("description"))
        desc, lang = (desc_ru, "ru") if desc_ru else (desc_en, "en")
        if not poster or not desc:
            continue

        titles = a.get("title") or {}
        title = s.get("russian") or titles.get("english") or titles.get("romaji")
        fmt = a.get("format") or "TV"
        if fmt == "MOVIE":
            episodes = 1
            ep_min = a.get("duration") or c["default_movie_minutes"]
        else:
            episodes = a.get("episodes") or c["default_anime_episodes"]
            ep_min = a.get("duration") or c["default_anime_episode_minutes"]
        trailer = a.get("trailer") or {}
        mu = anime_features(a, m)
        light, tense = mood_of(mu, m)
        out.append(Item(
            row={
                "uid": f"al:{a['id']}",
                "type": "anime",
                "source": a.get("source", "anilist"),
                "title": title,
                "title_orig": titles.get("romaji") or titles.get("english") or title,
                "title_en": titles.get("english"),
                "year": _year(a.get("startDate")),
                "format": fmt,
                "episodes": int(episodes),
                "episode_minutes": float(ep_min),
                "duration_min": float(episodes * ep_min),
                "score": (a.get("averageScore") or 0) / 100.0,
                "votes": int(pop or 0),
                "poster_url": poster,
                "trailer_youtube": trailer.get("id") if trailer.get("site") == "youtube" else None,
                "desc_full": desc,
                "desc_lang": lang,
                "lightness": light,
                "tension": tense,
                "mal_id": a.get("idMal"),
            },
            features=mu,
        ))
    return out


# ------------------------------------------------------------------ TMDB
def _poster_url(path: str, cfg: dict[str, Any]) -> str:
    img = cfg["sources"]["tmdb_images"]
    return f"{img['base_url']}/{img['poster_size']}{path}"


def _episode_minutes(row: pd.Series, defaults: dict[str, int]) -> float:
    raw = row.get("episode_run_time")
    try:
        value = float(str(raw).split(",")[0])
    except (TypeError, ValueError):
        value = 0.0
    if value > 0:
        return value
    genres = _split(row.get("genres"))
    if "Animation" in genres:
        return defaults["animation"]
    if "Comedy" in genres:
        return defaults["comedy"]
    if "Drama" in genres:
        return defaults["drama"]
    return defaults["other"]


def tmdb_items(
    movies: pd.DataFrame,
    tv: pd.DataFrame,
    ru: dict[str, dict[str, Any]],
    m: Mappings,
    cfg: dict[str, Any],
    wikidata_ru: dict[str, str] | None = None,
) -> list[Item]:
    """ru — русские тексты из TMDB API, wikidata_ru — русские названия из Wikidata."""
    wikidata_ru = wikidata_ru or {}
    c = cfg["catalog"]
    mu_cfg = c["tmdb_genre_mu"]
    min_votes = c["min_popularity"]
    out: list[Item] = []

    def make(row: pd.Series, media: str) -> Item | None:
        is_anim = "Animation" in _split(row["genres"])
        kind = "cartoon" if is_anim else ("movie" if media == "movie" else "series")
        if row["vote_count"] < min_votes[kind]:
            return None
        key = f"{media}:{row['id']}"
        tr = ru.get(key, {})
        overview_ru = clean_description(tr.get("overview"))
        desc, lang = (overview_ru, "ru") if overview_ru else (clean_description(row["overview"]), "en")
        if not desc or not isinstance(row.get("poster_path"), str):
            return None
        if media == "movie":
            title_orig = row["original_title"] if row["original_language"] == "en" else row["title"]
            title_en = row["title"]
            date, episodes, ep_min = row.get("release_date"), 1, float(row["runtime"])
            fmt = "MOVIE"
        else:
            title_orig = row["original_name"] if row["original_language"] == "en" else row["name"]
            title_en = row["name"]
            date = row.get("first_air_date")
            episodes = int(row["number_of_episodes"]) if row["number_of_episodes"] > 0 else 10
            ep_min = _episode_minutes(row, c["default_episode_minutes"])
            fmt = "TV"
        title = tr.get("title") or wikidata_ru.get(key) or title_en
        year = int(str(date)[:4]) if isinstance(date, str) and str(date)[:4].isdigit() else None
        mu = tmdb_features(row["genres"], row.get("keywords"), m, mu_cfg)
        light, tense = mood_of(mu, m)
        return Item(
            row={
                "uid": f"{'tm' if media == 'movie' else 'tv'}:{row['id']}",
                "type": kind,
                "source": "tmdb",
                "title": title,
                "title_orig": title_orig,
                "title_en": title_en,
                "year": year,
                "format": fmt,
                "episodes": episodes,
                "episode_minutes": ep_min,
                "duration_min": float(episodes * ep_min),
                "score": float(row["vote_average"]) / 10.0,
                "votes": int(row["vote_count"]),
                "poster_url": _poster_url(row["poster_path"], cfg),
                "trailer_youtube": None,
                "desc_full": desc,
                "desc_lang": lang,
                "lightness": light,
                "tension": tense,
                "mal_id": None,
            },
            features=mu,
        )

    for media, df in (("movie", movies), ("tv", tv)):
        if "keywords" not in df.columns:
            df = df.assign(keywords=None)
        for _, row in df.iterrows():
            if (item := make(row, media)) is not None:
                out.append(item)
    return out


# ------------------------------------------------------------------ сборка
def assemble(items: list[Item], m: Mappings, cfg: dict[str, Any]) -> tuple[pd.DataFrame, np.ndarray]:
    c = cfg["catalog"]
    seen: set[str] = set()
    unique = [it for it in items if not (it.row["uid"] in seen or seen.add(it.row["uid"]))]  # type: ignore[func-returns-value]
    unique = [it for it in unique if it.row["score"] >= c["min_score"]]
    min_dur = c.get("min_duration_min", {})
    unique = [it for it in unique if it.row["duration_min"] >= min_dur.get(it.row["type"], 0)]
    if c.get("drop_featureless", True):
        unique = [it for it in unique if it.features.sum() > 0]

    df = pd.DataFrame([it.row for it in unique])
    feats = np.vstack([it.features for it in unique]).astype(np.float32) if unique else np.zeros((0, len(m.features)), np.float32)
    df["desc_short"] = df["desc_full"].map(
        lambda t: short_description(t, c["short_description_sentences"], c["short_description_max_chars"])
    )
    df["top_features"] = [top_features(f, m) for f in feats]
    df["main_feature"] = [tf[0] if tf else None for tf in df["top_features"]]
    # популярность внутри типа, 0..1 — для разведки и предзагрузки постеров
    df["pop_rank"] = df.groupby("type")["votes"].rank(pct=True)
    df["year"] = df["year"].astype("Int64")
    df["mal_id"] = df["mal_id"].astype("Int64")
    df = df.reset_index(drop=True)
    return df, feats


def save(df: pd.DataFrame, feats: np.ndarray, out_dir: Path, m: Mappings, origin: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "catalog.parquet", index=False)
    np.save(out_dir / "features.npy", feats)
    meta = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "origin": origin,
        "count": int(len(df)),
        "by_type": {k: int(v) for k, v in df["type"].value_counts().items()},
        "features": m.features,
        "feature_labels": m.labels,
    }
    (out_dir / "catalog_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def load_sources(sample: bool) -> tuple[list[dict], list[dict], pd.DataFrame, pd.DataFrame, dict, dict]:
    cfg = load_config()
    if sample:
        d = cfg.path("sample_dir")
        anime = json.loads((d / "anilist.json").read_text(encoding="utf-8"))
        shiki = json.loads((d / "shikimori.json").read_text(encoding="utf-8"))
        movies = pd.read_csv(d / "tmdb_movies.csv")
        tv = pd.read_csv(d / "tmdb_tv.csv")
        ru: dict = {}
    else:
        d = cfg.path("snapshots_dir")
        missing = [n for n in ("anilist.json.gz", "tmdb_movies.csv.gz", "tmdb_tv.csv.gz") if not (d / n).exists()]
        if missing:
            raise SystemExit(f"Нет выгрузок {missing} в {d}: запусти fetch_anilist, fetch_shikimori, load_tmdb_dumps")
        anime = read_json_gz(d / "anilist.json.gz")
        shiki = read_json_gz(d / "shikimori.json.gz") if (d / "shikimori.json.gz").exists() else []
        movies = pd.read_csv(d / "tmdb_movies.csv.gz")
        tv = pd.read_csv(d / "tmdb_tv.csv.gz")
        ru = read_json_gz(d / "tmdb_ru.json.gz") if (d / "tmdb_ru.json.gz").exists() else {}
    # русские названия из Wikidata покрывают и маленький каталог (он — срез полного)
    wd = cfg.path("snapshots_dir") / "tmdb_wikidata_ru.json.gz"
    wikidata_ru = read_json_gz(wd) if wd.exists() else {}
    return anime, shiki, movies, tv, ru, wikidata_ru


def build(sample: bool) -> tuple[pd.DataFrame, np.ndarray, Path]:
    cfg = load_config()
    m = load_mappings()
    anime, shiki, movies, tv, ru, wikidata_ru = load_sources(sample)
    items = anime_items(anime, shiki, m, cfg) + tmdb_items(movies, tv, ru, m, cfg, wikidata_ru)
    df, feats = assemble(items, m, cfg)
    out_dir = cfg.path("sample_built_dir") if sample else cfg.path("catalog_dir")
    save(df, feats, out_dir, m, "sample" if sample else "full")
    return df, feats, out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="собрать из data/sample_catalog")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    df, feats, out_dir = build(args.sample)
    log.info("Каталог: %d тайтлов %s, признаков %d → %s", len(df), df["type"].value_counts().to_dict(), feats.shape[1], out_dir)
    log.info("Русские описания: %.0f%%, русские названия: %.0f%%", 100 * (df["desc_lang"] == "ru").mean(),
             100 * df["title"].str.contains("[А-Яа-яЁё]").mean())
    no_feat = int((feats.sum(axis=1) == 0).sum())
    if no_feat:
        log.warning("Тайтлов без единого признака: %d", no_feat)


if __name__ == "__main__":
    main()
