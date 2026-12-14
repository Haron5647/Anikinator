"""Русские названия и описания аниме из Shikimori по MAL id.

Читает data/snapshots/anilist.json.gz (после fetch_anilist), запрашивает
Shikimori GraphQL пачками и пишет data/snapshots/shikimori.json.gz.
Пачки кэшируются, повторный запуск продолжает с места остановки.

Запуск: python -m data.fetch_shikimori
"""
from __future__ import annotations

import logging

from data.snapshots_io import read_json_gz, snapshot_path, write_json_gz
from data.sources import shikimori_by_mal, shikimori_client

log = logging.getLogger("fetch_shikimori")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    src = snapshot_path("anilist.json.gz")
    if not src.exists():
        raise SystemExit(f"Нет {src}: сначала запусти python -m data.fetch_anilist")
    anime = read_json_gz(src)
    mal_ids = [a["idMal"] for a in anime if a.get("idMal")]
    log.info("Аниме: %d, с MAL id: %d", len(anime), len(mal_ids))

    records = shikimori_by_mal(shikimori_client(), mal_ids)
    slim = [
        {"malId": int(r["malId"]), "russian": r.get("russian"), "description": r.get("description")}
        for r in records
        if r.get("malId")
    ]
    path = snapshot_path("shikimori.json.gz")
    write_json_gz(path, slim)
    with_ru = sum(1 for r in slim if r["russian"])
    with_desc = sum(1 for r in slim if r["description"])
    log.info("Сохранено %d записей (русское название: %d, описание: %d) в %s", len(slim), with_ru, with_desc, path)


if __name__ == "__main__":
    main()
