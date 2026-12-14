"""Чтение и запись сжатых выгрузок в data/snapshots/ (они лежат в git)."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from core.config import load_config


def snapshot_path(name: str) -> Path:
    d = load_config().path("snapshots_dir")
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def write_json_gz(path: Path, data: Any) -> None:
    # mtime=0 — одинаковые данные дают одинаковый файл, git не видит лишних изменений
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def read_json_gz(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)
