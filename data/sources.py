"""Запросы к AniList и Shikimori (общие для sample_catalog и полной загрузки)."""
from __future__ import annotations

import logging
from typing import Any, Iterable

from core.config import load_config
from data.net import CachedClient

log = logging.getLogger(__name__)

ANILIST_MEDIA_FIELDS = """
  id idMal
  title { romaji english native }
  format episodes duration genres
  tags { name rank isGeneralSpoiler isMediaSpoiler }
  averageScore popularity isAdult
  coverImage { large }
  description(asHtml: false)
  trailer { id site }
  startDate { year month day }
  countryOfOrigin
"""

ANILIST_PAGE_QUERY = (
    """
query ($page: Int, $perPage: Int, $minPop: Int) {
  Page(page: $page, perPage: $perPage) {
    pageInfo { hasNextPage currentPage }
    media(type: ANIME, isAdult: false, sort: POPULARITY_DESC,
          popularity_greater: $minPop,
          format_in: [TV, TV_SHORT, MOVIE, OVA, ONA, SPECIAL]) {
"""
    + ANILIST_MEDIA_FIELDS
    + """
    }
  }
}
"""
)

# То же, но с верхней границей популярности: AniList отдаёт не больше 5000 записей
# (100 страниц) на один запрос, дальше — следующее «окно» ниже по популярности.
ANILIST_WINDOW_QUERY = ANILIST_PAGE_QUERY.replace(
    "$minPop: Int)", "$minPop: Int, $maxPop: Int)"
).replace("popularity_greater: $minPop,", "popularity_greater: $minPop, popularity_lesser: $maxPop,")
ANILIST_MAX_PAGES = 100

SHIKIMORI_QUERY = """
query ($ids: String!, $limit: PositiveInt) {
  animes(ids: $ids, limit: $limit) { id malId name russian description }
}
"""


def anilist_client() -> CachedClient:
    cfg = load_config()
    rpm = cfg.get_path("sources.anilist.max_requests_per_minute", 30)
    return CachedClient(
        "anilist",
        min_interval=60.0 / rpm,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )


def shikimori_client() -> CachedClient:
    cfg = load_config()
    return CachedClient(
        "shikimori",
        min_interval=cfg.get_path("sources.shikimori.min_interval_s", 0.25),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )


def anilist_page(
    client: CachedClient, page: int, min_popularity: int = 0, max_popularity: int | None = None
) -> tuple[list[dict[str, Any]], bool]:
    """Одна страница аниме по убыванию популярности: (записи, есть ли следующая)."""
    cfg = load_config()
    variables: dict[str, Any] = {
        "page": page,
        "perPage": cfg.get_path("sources.anilist.per_page", 50),
        "minPop": min_popularity,
    }
    query = ANILIST_PAGE_QUERY
    if max_popularity is not None:
        query = ANILIST_WINDOW_QUERY
        variables["maxPop"] = max_popularity
    payload = {"query": query, "variables": variables}
    data = client.request("POST", cfg.get_path("sources.anilist.url"), payload)
    if "errors" in data:
        raise RuntimeError(f"AniList: {data['errors']}")
    page_data = data["data"]["Page"]
    return page_data["media"], bool(page_data["pageInfo"]["hasNextPage"])


def shikimori_by_mal(client: CachedClient, mal_ids: Iterable[int]) -> list[dict[str, Any]]:
    """Русские названия и описания пачками по MAL id (id Shikimori = id MAL)."""
    cfg = load_config()
    url = cfg.get_path("sources.shikimori.url")
    batch = cfg.get_path("sources.shikimori.batch_size", 50)
    ids = sorted({int(i) for i in mal_ids if i})
    out: list[dict[str, Any]] = []
    for start in range(0, len(ids), batch):
        chunk = ids[start : start + batch]
        payload = {
            "query": SHIKIMORI_QUERY,
            "variables": {"ids": ",".join(map(str, chunk)), "limit": len(chunk)},
        }
        data = client.request("POST", url, payload)
        if "errors" in data:
            raise RuntimeError(f"Shikimori: {data['errors']}")
        out.extend(data["data"]["animes"])
        log.info("Shikimori: %d/%d", min(start + batch, len(ids)), len(ids))
    return out
