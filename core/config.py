"""Загрузка config.yaml и путей проекта.

Все пороги, веса и лимиты читаются отсюда — в коде чисел нет.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parent.parent
CONFIG_PATH: Path = ROOT / "config.yaml"


class Config(dict):
    """Словарь с доступом по точечному пути: cfg.get_path("sources.anilist.url")."""

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for key in dotted.split("."):
            if not isinstance(node, dict) or key not in node:
                return default
            node = node[key]
        return node

    def path(self, name: str) -> Path:
        """Абсолютный путь из секции paths (относительные — от корня проекта)."""
        p = Path(self["paths"][name])
        return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=None)
def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    """Читает config.yaml один раз за процесс."""
    cfg_path = Path(path) if path else CONFIG_PATH
    with cfg_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return Config(data)


def tmdb_token() -> str | None:
    """Токен TMDB из .env или окружения; None, если не задан."""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:  # python-dotenv необязателен
        pass
    token = os.environ.get("TMDB_TOKEN", "").strip()
    return token or None
