"""Хранилище сессий в памяти: без логинов и без базы данных.

Сессия живёт, пока ею пользуются. После idle_ttl_minutes без запросов она
удаляется (фоновая чистка и проверка при каждом обращении). При перезапуске
сервера все сессии пропадают — так и задумано: данные пользователя не
сохраняются на диск.

Единственное, что может попасть на диск, — анонимный лог шагов для
эксперимента (session.anonymous_log, по умолчанию выключен): случайный id
сессии, тип события и числа, без текстов запросов.
"""
from __future__ import annotations

import json
import secrets
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Any, Callable, Generic, TypeVar

from core.config import ROOT, load_config

T = TypeVar("T")


class SessionNotFound(KeyError):
    pass


class _Entry(Generic[T]):
    __slots__ = ("value", "last_seen", "lock")

    def __init__(self, value: T, now: float) -> None:
        self.value = value
        self.last_seen = now
        self.lock = threading.RLock()        # один запрос к сессии за раз


class SessionStore(Generic[T]):
    """id → объект сессии. Потокобезопасно; часы подменяются в тестах."""

    def __init__(self, ttl_s: float | None = None, max_sessions: int | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        cfg = load_config()["session"]
        self.ttl_s = ttl_s if ttl_s is not None else cfg["idle_ttl_minutes"] * 60
        self.max_sessions = max_sessions or cfg["max_sessions"]
        self.clock = clock
        self._items: OrderedDict[str, _Entry[T]] = OrderedDict()   # порядок — по последней активности
        self._lock = threading.Lock()
        self.on_expire: Callable[[str, T], None] | None = None

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def create(self, value: T) -> str:
        sid = secrets.token_urlsafe(16)
        with self._lock:
            self._purge_locked()
            while len(self._items) >= self.max_sessions:
                old_id, old = self._items.popitem(last=False)
                self._expired(old_id, old.value)
            self._items[sid] = _Entry(value, self.clock())
        return sid

    def _entry(self, sid: str) -> _Entry[T]:
        now = self.clock()
        with self._lock:
            e = self._items.get(sid)
            if e is None:
                raise SessionNotFound(sid)
            if now - e.last_seen > self.ttl_s:
                del self._items[sid]
                self._expired(sid, e.value)
                raise SessionNotFound(sid)
            e.last_seen = now
            self._items.move_to_end(sid)
            return e

    def get(self, sid: str) -> T:
        return self._entry(sid).value

    def locked(self, sid: str) -> tuple[T, threading.RLock]:
        """Сессия и её замок: with lock: … — чтобы два запроса не меняли её одновременно."""
        e = self._entry(sid)
        return e.value, e.lock

    def delete(self, sid: str) -> bool:
        with self._lock:
            return self._items.pop(sid, None) is not None

    def purge(self) -> int:
        with self._lock:
            return self._purge_locked()

    def _purge_locked(self) -> int:
        now, n = self.clock(), 0
        while self._items:
            sid, e = next(iter(self._items.items()))
            if now - e.last_seen <= self.ttl_s:
                break                         # дальше только более свежие
            del self._items[sid]
            self._expired(sid, e.value)
            n += 1
        return n

    def _expired(self, sid: str, value: T) -> None:
        if self.on_expire:
            try:
                self.on_expire(sid, value)
            except Exception:                 # чистка не должна падать из-за лога
                pass


class AnonymousLog:
    """Анонимный журнал событий для эксперимента (JSON Lines). Выключен по умолчанию."""

    def __init__(self, enabled: bool | None = None, path: str | None = None) -> None:
        cfg = load_config()["session"]
        self.enabled = cfg["anonymous_log"] if enabled is None else enabled
        self.path = ROOT / (path or cfg["log_file"])
        self._lock = threading.Lock()
        self._ids: dict[str, str] = {}       # id сессии → короткий случайный id для лога

    def write(self, sid: str, event: str, **data: Any) -> None:
        if not self.enabled:
            return
        anon = self._ids.setdefault(sid, secrets.token_hex(4))
        rec = {"t": datetime.now(timezone.utc).isoformat(timespec="seconds"), "s": anon, "e": event, **data}
        line = json.dumps(rec, ensure_ascii=False, default=float)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

    def forget(self, sid: str) -> None:
        self._ids.pop(sid, None)
