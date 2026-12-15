"""Русские названия фильмов и сериалов TMDB из Wikidata (без ключа).

В дампах TMDB названия только оригинальные, а голосовой и текстовый поиск
идёт по-русски («Шрек», «Ходячие мертвецы»). Wikidata хранит id TMDB
(P4947 — фильм, P4983 — сериал) и русские подписи.

Читает data/snapshots/tmdb_*.csv.gz, пишет data/snapshots/tmdb_wikidata_ru.json.gz
вида {"movie:808": "Шрек", "tv:1399": "Игра престолов"}. Пачки кэшируются.

Запуск: python -m data.fetch_wikidata_ru
"""
from __future__ import annotations

import logging

import pandas as pd

from core.config import load_config
from data.net import CachedClient
from data.snapshots_io import snapshot_path, write_json_gz

log = logging.getLogger("fetch_wikidata_ru")

PROPERTY = {"movie": "P4947", "tv": "P4983"}
QUERY = """SELECT ?tmdb ?label WHERE {{
  VALUES ?tmdb {{ {values} }}
  ?item wdt:{prop} ?tmdb .
  ?item rdfs:label ?label FILTER(LANG(?label) = "ru")
}}"""


def fetch(media: str, ids: list[int], client: CachedClient, url: str, batch: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for start in range(0, len(ids), batch):
        chunk = ids[start : start + batch]
        query = QUERY.format(values=" ".join(f'"{i}"' for i in chunk), prop=PROPERTY[media])
        data = client.request("GET", url, {"query": query, "format": "json"})
        for b in data["results"]["bindings"]:
            out.setdefault(f"{media}:{b['tmdb']['value']}", b["label"]["value"])
        log.info("Wikidata %s: %d/%d, найдено %d", media, min(start + batch, len(ids)), len(ids), len(out))
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config()
    wd = cfg["sources"]["wikidata"]
    client = CachedClient("wikidata", min_interval=wd["min_interval_s"],
                          headers={"User-Agent": wd["user_agent"], "Accept": "application/sparql-results+json"})
    result: dict[str, str] = {}
    for media, name in (("movie", "tmdb_movies.csv.gz"), ("tv", "tmdb_tv.csv.gz")):
        path = snapshot_path(name)
        if not path.exists():
            raise SystemExit(f"Нет {path}: сначала python -m data.load_tmdb_dumps")
        ids = pd.read_csv(path, usecols=["id"])["id"].astype(int).tolist()
        result.update(fetch(media, ids, client, wd["url"], wd["batch_size"]))
    out = snapshot_path("tmdb_wikidata_ru.json.gz")
    write_json_gz(out, result)
    log.info("Сохранено %d русских названий в %s", len(result), out)


if __name__ == "__main__":
    main()
