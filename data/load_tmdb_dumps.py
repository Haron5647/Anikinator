"""Мультфильмы, фильмы и сериалы из дампов TMDB (Kaggle).

Фильтрует полные дампы (без взрослого контента, с постером и описанием,
без японской анимации, выше порога числа голосов) и пишет компактные
выгрузки в data/snapshots/ (они лежат в git):
  tmdb_movies.csv.gz, tmdb_tv.csv.gz

С токеном TMDB в .env (TMDB_TOKEN) и флагом --ru дополнительно запрашивает
русские названия и описания для --ru-top самых популярных тайтлов
(мультфильмы в приоритете) → tmdb_ru.json.gz.

Запуск:
  python -m data.load_tmdb_dumps
  python -m data.load_tmdb_dumps --movies путь.csv --tv путь.csv
  python -m data.load_tmdb_dumps --ru --ru-top 3000
"""
from __future__ import annotations

import argparse
import logging
from typing import Any

import pandas as pd

from core.config import load_config, tmdb_token
from data import tmdb_common as tm
from data.net import CachedClient
from data.snapshots_io import read_json_gz, snapshot_path, write_json_gz

log = logging.getLogger("load_tmdb_dumps")


def classify(df: pd.DataFrame) -> pd.Series:
    """cartoon — анимация (не японская: её уже отбросил base_filter), иначе movie/series."""
    return tm.has_genre(df, tm.ANIMATION)


def filter_movies(df: pd.DataFrame, min_votes: dict[str, int]) -> pd.DataFrame:
    df = tm.base_filter(df)
    df = df[(df["status"] == "Released") & (df["runtime"].fillna(0) > 0)]
    anim = classify(df)
    keep = (anim & (df["vote_count"] >= min_votes["cartoon"])) | (~anim & (df["vote_count"] >= min_votes["movie"]))
    out = df[keep].copy()
    out["kind"] = anim[keep].map({True: "cartoon", False: "movie"})
    return out


def filter_tv(df: pd.DataFrame, min_votes: dict[str, int]) -> pd.DataFrame:
    df = tm.base_filter(df)
    anim = classify(df)
    scripted = df["type"].isin(["Scripted", "Miniseries", "Animation"]) | anim
    df, anim = df[scripted], anim[scripted]
    keep = (anim & (df["vote_count"] >= min_votes["cartoon"])) | (~anim & (df["vote_count"] >= min_votes["series"]))
    out = df[keep].copy()
    out["kind"] = anim[keep].map({True: "cartoon", False: "series"})
    return out


# ------------------------------------------------------------------ русские тексты через API
def _tmdb_client(token: str) -> tuple[CachedClient, dict[str, str]]:
    cfg = load_config()
    # v4 Read Access Token (длинный JWT) — в заголовке; v3 API key (32 символа) — параметром
    if len(token) > 40:
        client = CachedClient("tmdb_ru", cfg.get_path("sources.tmdb_api.min_interval_s", 0.05),
                              headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
        return client, {}
    return CachedClient("tmdb_ru", cfg.get_path("sources.tmdb_api.min_interval_s", 0.05)), {"api_key": token}


def fetch_russian(movies: pd.DataFrame, tv: pd.DataFrame, top_n: int, token: str) -> dict[str, dict[str, Any]]:
    cfg = load_config()
    base = cfg.get_path("sources.tmdb_api.url")
    lang = cfg.get_path("sources.tmdb_api.language", "ru-RU")
    client, auth = _tmdb_client(token)

    items = pd.concat([
        movies.assign(media="movie")[["id", "vote_count", "kind", "media"]],
        tv.assign(media="tv")[["id", "vote_count", "kind", "media"]],
    ])
    # мультфильмы в приоритете, дальше по числу голосов
    items = items.assign(prio=(items["kind"] == "cartoon").astype(int)).sort_values(["prio", "vote_count"], ascending=False)
    items = items.head(top_n)

    path = snapshot_path("tmdb_ru.json.gz")
    result: dict[str, dict[str, Any]] = read_json_gz(path) if path.exists() else {}
    for n, row in enumerate(items.itertuples(index=False), start=1):
        key = f"{row.media}:{row.id}"
        if key in result:
            continue
        try:
            data = client.request("GET", f"{base}/{row.media}/{row.id}", {"language": lang, **auth})
        except Exception as exc:  # noqa: BLE001 — один тайтл не должен останавливать загрузку
            log.warning("TMDB %s: %s", key, exc)
            continue
        title = data.get("title") or data.get("name")
        result[key] = {"title": title, "overview": data.get("overview") or ""}
        if n % 200 == 0:
            log.info("TMDB ru: %d/%d", n, len(items))
            write_json_gz(path, result)
    write_json_gz(path, result)
    log.info("Русские тексты: %d в %s", len(result), path)
    return result


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--movies", default=str(cfg.path("raw_tmdb_movies")))
    parser.add_argument("--tv", default=str(cfg.path("raw_tmdb_tv")))
    parser.add_argument("--ru", action="store_true", help="запросить русские тексты через TMDB API (нужен TMDB_TOKEN)")
    parser.add_argument("--ru-top", type=int, default=cfg.get_path("tmdb_ru.top_n", 3000))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    min_votes = cfg["catalog"]["min_popularity"]
    movies = filter_movies(tm.read_movies(args.movies), min_votes)
    tv = filter_tv(tm.read_tv(args.tv), min_votes)
    log.info("Фильмы: %s", movies["kind"].value_counts().to_dict())
    log.info("Сериалы: %s", tv["kind"].value_counts().to_dict())

    for df, name in [(movies, "tmdb_movies.csv.gz"), (tv, "tmdb_tv.csv.gz")]:
        path = snapshot_path(name)
        df.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
        log.info("Сохранено %d строк в %s (%.1f МБ)", len(df), path, path.stat().st_size / 2**20)

    if args.ru:
        token = tmdb_token()
        if not token:
            log.warning("TMDB_TOKEN не задан в .env — русские тексты пропущены")
        else:
            fetch_russian(movies, tv, args.ru_top, token)


if __name__ == "__main__":
    main()
