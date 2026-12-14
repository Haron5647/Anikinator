"""Собирает маленький каталог (~300 тайтлов) в data/sample_catalog/.

Формат — те же сырые данные, что у полных источников, только срез:
  anilist.json         — топ аниме по популярности (AniList)
  shikimori.json       — русские названия и описания для них (Shikimori)
  tmdb_movies.csv      — мультфильмы и фильмы из дампа TMDB
  tmdb_tv.csv          — мультсериалы и сериалы из дампа TMDB

build_catalog.py (этап 3) умеет собирать каталог и из этого среза, и из
полных данных, поэтому проект работает без многогигабайтных загрузок.

Запуск: python -m data.make_sample_catalog
"""
from __future__ import annotations

import argparse
import json
import logging

import pandas as pd

from core.config import load_config
from data import tmdb_common as tm
from data.sources import anilist_client, anilist_page, shikimori_by_mal, shikimori_client

log = logging.getLogger("make_sample_catalog")


def fetch_anime(n: int) -> list[dict]:
    client = anilist_client()
    out: list[dict] = []
    page = 1
    while len(out) < n:
        media, has_next = anilist_page(client, page)
        for m in media:
            if m.get("isAdult") or "Hentai" in (m.get("genres") or []):
                continue
            if not (m.get("coverImage") or {}).get("large") or not m.get("description"):
                continue
            out.append(m)
        log.info("AniList: страница %d, набрано %d/%d", page, len(out), n)
        if not has_next:
            break
        page += 1
    return out[:n]


def top_by_votes(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.sort_values("vote_count", ascending=False).head(n)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--movies", help="путь к TMDB_movie_dataset_*.csv (по умолчанию из config.yaml)")
    parser.add_argument("--tv", help="путь к TMDB_tv_dataset_*.csv (по умолчанию из config.yaml)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    counts = cfg["sample_catalog"]
    out_dir = cfg.path("sample_dir")
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- аниме
    anime = fetch_anime(counts["anime"])
    (out_dir / "anilist.json").write_text(json.dumps(anime, ensure_ascii=False, indent=1), encoding="utf-8")
    shiki = shikimori_by_mal(shikimori_client(), (m.get("idMal") for m in anime))
    (out_dir / "shikimori.json").write_text(json.dumps(shiki, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("Аниме: %d, русских записей: %d", len(anime), len(shiki))

    # --- TMDB: фильмы и мультфильмы
    movies = tm.base_filter(tm.read_movies(args.movies or cfg.path("raw_tmdb_movies")))
    movies = movies[(movies["status"] == "Released") & (movies["runtime"] > 0)]
    anim = tm.has_genre(movies, tm.ANIMATION)
    movie_sample = pd.concat(
        [top_by_votes(movies[anim], counts["cartoon_movies"]), top_by_votes(movies[~anim], counts["movies"])]
    )
    movie_sample.to_csv(out_dir / "tmdb_movies.csv", index=False)

    # --- TMDB: сериалы и мультсериалы
    tv = tm.base_filter(tm.read_tv(args.tv or cfg.path("raw_tmdb_tv")))
    tv = tv[tv["type"].isin(["Scripted", "Miniseries", "Animation"]) | tm.has_genre(tv, tm.ANIMATION)]
    anim_tv = tm.has_genre(tv, tm.ANIMATION)
    tv_sample = pd.concat(
        [top_by_votes(tv[anim_tv], counts["cartoon_series"]), top_by_votes(tv[~anim_tv], counts["series"])]
    )
    tv_sample.to_csv(out_dir / "tmdb_tv.csv", index=False)

    total = len(anime) + len(movie_sample) + len(tv_sample)
    log.info("Готово: %d тайтлов в %s", total, out_dir)


if __name__ == "__main__":
    main()
