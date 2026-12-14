"""Загрузка всего аниме выше порога популярности из AniList.

Ответы кэшируются по страницам в data/cache/anilist/, поэтому прерванный
запуск продолжается с места остановки. Результат: data/snapshots/anilist.json.gz.

Если AniList недоступен — запасной источник manami-project
(anime-offline-database): --source manami. В нём нет описаний и популярности,
поэтому описания берутся из Shikimori, а вместо популярности — оценка и число
сайтов, где тайтл есть.

Запуск:
  python -m data.fetch_anilist
  python -m data.fetch_anilist --min-popularity 2000
  python -m data.fetch_anilist --source manami
"""
from __future__ import annotations

import argparse
import logging
import re
from typing import Any

from core.config import load_config
from data.net import CachedClient
from data.snapshots_io import snapshot_path, write_json_gz
from data.sources import ANILIST_MAX_PAGES, anilist_client, anilist_page

log = logging.getLogger("fetch_anilist")

ADULT_GENRES = {"Hentai"}


def fetch_from_anilist(min_popularity: int) -> list[dict[str, Any]]:
    """Все страницы по убыванию популярности, окнами по ANILIST_MAX_PAGES страниц."""
    client = anilist_client()
    by_id: dict[int, dict[str, Any]] = {}
    max_pop: int | None = None
    while True:
        page, lowest, has_next = 1, None, False
        while page <= ANILIST_MAX_PAGES:
            media, has_next = anilist_page(client, page, min_popularity=min_popularity, max_popularity=max_pop)
            for m in media:
                if not m.get("isAdult") and not ADULT_GENRES & set(m.get("genres") or []):
                    by_id[m["id"]] = m
                if m.get("popularity") is not None:
                    lowest = m["popularity"] if lowest is None else min(lowest, m["popularity"])
            if page % 10 == 0 or not has_next:
                log.info("AniList: окно до %s, страница %d, тайтлов %d", max_pop or "∞", page, len(by_id))
            if not has_next:
                break
            page += 1
        if not has_next or lowest is None:
            break
        # следующее окно: популярность ≤ самой низкой увиденной (+1, т.к. lesser — строго меньше)
        next_max = lowest + 1
        if max_pop is not None and next_max >= max_pop:
            raise RuntimeError("AniList: окно не сдвигается — слишком много тайтлов с одинаковой популярностью")
        max_pop = next_max
    return sorted(by_id.values(), key=lambda m: -(m.get("popularity") or 0))


# ------------------------------------------------------------------ manami (запасной путь)
_ANILIST_ID = re.compile(r"anilist\.co/anime/(\d+)")
_MAL_ID = re.compile(r"myanimelist\.net/anime/(\d+)")
_FORMAT = {"TV": "TV", "MOVIE": "MOVIE", "OVA": "OVA", "ONA": "ONA", "SPECIAL": "SPECIAL"}
_ADULT_TAGS = {"hentai", "erotica", "explicit sex"}


def _manami_to_anilist(entry: dict[str, Any], genre_names: set[str], min_score: float, min_sources: int) -> dict[str, Any] | None:
    """Приводит запись manami к формату AniList (только нужные поля)."""
    tags_lower = [t.lower() for t in entry.get("tags", [])]
    if _ADULT_TAGS & set(tags_lower):
        return None
    score = (entry.get("score") or {}).get("arithmeticMean")
    sources = entry.get("sources", [])
    if score is None or score < min_score or len(sources) < min_sources:
        return None
    joined = " ".join(sources)
    al, mal = _ANILIST_ID.search(joined), _MAL_ID.search(joined)
    if not mal:            # без MAL id не получить русское описание
        return None
    by_lower = {g.lower(): g for g in genre_names}
    genres = [by_lower[t] for t in tags_lower if t in by_lower]
    tags = [{"name": t.title(), "rank": 60, "isGeneralSpoiler": False, "isMediaSpoiler": False}
            for t in tags_lower if t not in by_lower]
    duration = entry.get("duration") or {}
    minutes = round(duration.get("value", 0) / 60) if duration.get("unit") == "SECONDS" else None
    return {
        "id": int(al.group(1)) if al else 10_000_000 + int(mal.group(1)),
        "idMal": int(mal.group(1)),
        "title": {"romaji": entry["title"], "english": None, "native": None},
        "format": _FORMAT.get(entry.get("type", ""), None),
        "episodes": entry.get("episodes") or None,
        "duration": minutes or None,
        "genres": genres,
        "tags": tags,
        "averageScore": round(score * 10),
        "popularity": None,                       # в manami нет — порог по популярности не применяется
        "isAdult": False,
        "coverImage": {"large": entry.get("picture")},
        "description": None,                      # возьмём из Shikimori
        "trailer": None,
        "startDate": {"year": (entry.get("animeSeason") or {}).get("year"), "month": None, "day": None},
        "countryOfOrigin": "JP",
        "source": "manami",
    }


def fetch_from_manami(min_score: float, min_sources: int) -> list[dict[str, Any]]:
    cfg = load_config()
    client = CachedClient("manami", min_interval=1.0)
    data = client.request("GET", cfg.get_path("sources.manami.url"))
    genre_names = {"Action", "Adventure", "Comedy", "Drama", "Fantasy", "Horror", "Mahou Shoujo", "Mecha", "Music",
                   "Mystery", "Psychological", "Romance", "Sci-Fi", "Slice of Life", "Sports", "Supernatural", "Thriller"}
    out = [m for e in data["data"] if (m := _manami_to_anilist(e, genre_names, min_score, min_sources))]
    log.info("manami: %d записей из %d", len(out), len(data["data"]))
    return out


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", choices=["anilist", "manami"], default="anilist")
    parser.add_argument("--min-popularity", type=int, default=cfg.get_path("catalog.min_popularity.anime"))
    parser.add_argument("--manami-min-score", type=float, default=7.0, help="оценка 0–10 для manami")
    parser.add_argument("--manami-min-sources", type=int, default=6, help="минимум сайтов с тайтлом для manami")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.source == "anilist":
        anime = fetch_from_anilist(args.min_popularity)
    else:
        anime = fetch_from_manami(args.manami_min_score, args.manami_min_sources)

    path = snapshot_path("anilist.json.gz")
    write_json_gz(path, anime)
    log.info("Сохранено %d тайтлов в %s", len(anime), path)


if __name__ == "__main__":
    main()
