"""Предзагрузка постеров самых популярных тайтлов — чтобы интерфейс работал без интернета.

Постеры кладутся в data/posters/<uid>.jpg (не в git). Уже скачанные
пропускаются. API отдаёт постер из кэша, а если его нет — скачивает
при первом показе той же функцией cache_poster.

Запуск:
  python -m data.prefetch_posters            # топ-N из config.yaml (posters.prefetch_top_n)
  python -m data.prefetch_posters --top 100
"""
from __future__ import annotations

import argparse
import logging
import re
import time
from pathlib import Path

import requests

from core.catalog import load_catalog
from core.config import load_config

log = logging.getLogger("prefetch_posters")

_SAFE = re.compile(r"[^A-Za-z0-9_-]")


def poster_path(uid: str) -> Path:
    """Файл постера для тайтла (имя без «:», чтобы работало на Windows)."""
    return load_config().path("posters_dir") / (_SAFE.sub("_", uid) + ".jpg")


def cache_poster(uid: str, url: str, session: requests.Session | None = None) -> Path | None:
    """Скачивает постер, если его ещё нет. Возвращает путь или None при ошибке."""
    path = poster_path(uid)
    if path.exists() and path.stat().st_size > 0:
        return path
    cfg = load_config()
    s = session or requests.Session()
    try:
        resp = s.get(url, timeout=cfg.get_path("sources.http.timeout_s", 30),
                     headers={"User-Agent": cfg.get_path("sources.user_agent", "Anikinator")})
        resp.raise_for_status()
    except requests.RequestException as exc:
        log.warning("Постер %s: %s", uid, exc)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(resp.content)
    tmp.replace(path)          # атомарно: недокачанный файл не останется под именем .jpg
    return path


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top", type=int, default=cfg.get_path("posters.prefetch_top_n", 500))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cat = load_catalog()
    # поровну популярных каждого типа: сортировка по процентилю популярности внутри типа
    df = cat.df.sort_values(["pop_rank", "votes"], ascending=False).head(args.top)
    interval = cfg.get_path("posters.min_interval_s", 0.05)
    session = requests.Session()
    done = failed = 0
    for n, row in enumerate(df.itertuples(index=False), start=1):
        existed = poster_path(row.uid).exists()
        if cache_poster(row.uid, row.poster_url, session):
            done += 1
        else:
            failed += 1
        if not existed:
            time.sleep(interval)
        if n % 100 == 0:
            log.info("Постеры: %d/%d", n, len(df))
    log.info("Готово: %d в кэше, ошибок %d (каталог: %s)", done, failed, cat.origin)


if __name__ == "__main__":
    main()
