"""HTTP с кэшем на диск, ограничением частоты и повторами.

Сырые ответы кэшируются по хэшу запроса, поэтому повторный запуск
любого скрипта загрузки продолжает с места остановки.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import requests

from core.config import load_config

log = logging.getLogger(__name__)


class RateLimiter:
    """Не чаще одного запроса в min_interval секунд."""

    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        delta = time.monotonic() - self._last
        if delta < self.min_interval:
            time.sleep(self.min_interval - delta)
        self._last = time.monotonic()


class CachedClient:
    """POST/GET JSON с кэшем в cache_dir/<namespace>/<sha1>.json."""

    def __init__(self, namespace: str, min_interval: float, headers: dict[str, str] | None = None) -> None:
        cfg = load_config()
        self.cache_dir: Path = cfg.path("cache_dir") / namespace
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.limiter = RateLimiter(min_interval)
        self.timeout = cfg.get_path("sources.http.timeout_s", 30)
        self.max_retries = cfg.get_path("sources.http.max_retries", 5)
        self.retry_default = cfg.get_path("sources.anilist.retry_after_default_s", 60)
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": cfg.get_path("sources.user_agent", "Anikinator")})
        if headers:
            self.session.headers.update(headers)

    def _key(self, method: str, url: str, payload: Any) -> Path:
        raw = json.dumps([method, url, payload], sort_keys=True, ensure_ascii=False)
        return self.cache_dir / (hashlib.sha1(raw.encode("utf-8")).hexdigest() + ".json")

    def request(self, method: str, url: str, payload: Any = None) -> Any:
        """Возвращает разобранный JSON; при наличии в кэше — без запроса."""
        path = self._key(method, url, payload)
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

        for attempt in range(1, self.max_retries + 1):
            self.limiter.wait()
            try:
                if method == "POST":
                    resp = self.session.post(url, json=payload, timeout=self.timeout)
                else:
                    resp = self.session.get(url, params=payload, timeout=self.timeout)
            except requests.RequestException as exc:
                log.warning("Сеть: %s (попытка %d/%d)", exc, attempt, self.max_retries)
                time.sleep(min(2**attempt, 30))
                continue

            if resp.status_code == 429:
                wait = float(resp.headers.get("Retry-After", self.retry_default))
                log.warning("429 от %s, ждём %.0f с", url, wait)
                time.sleep(wait + 1)
                continue
            if resp.status_code >= 500:
                log.warning("%d от %s (попытка %d/%d)", resp.status_code, url, attempt, self.max_retries)
                time.sleep(min(2**attempt, 30))
                continue
            resp.raise_for_status()

            remaining = resp.headers.get("X-RateLimit-Remaining")
            if remaining is not None and int(remaining) <= 1:
                log.info("Лимит почти исчерпан, пауза %d с", self.retry_default)
                time.sleep(self.retry_default)

            data = resp.json()
            path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            return data

        raise RuntimeError(f"Не удалось получить {url} за {self.max_retries} попыток")
