"""Загрузка таблиц соответствия data/mappings/*.yaml."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import yaml

from core.config import load_config

FeatureWeights = dict[str, float]


def _normalize(value: Any) -> FeatureWeights:
    """«признак» | [признаки] | {признак: вес} → {признак: вес}."""
    if isinstance(value, str):
        return {value: 1.0}
    if isinstance(value, list):
        return {v: 1.0 for v in value}
    if isinstance(value, dict):
        return {k: float(v) for k, v in value.items()}
    raise ValueError(f"Непонятная запись соответствия: {value!r}")


@dataclass(frozen=True)
class Mappings:
    features: list[str]                      # порядок столбцов features.npy
    labels: dict[str, str]                   # признак → русская подпись
    moods: np.ndarray                        # [F, 2] — лёгкость, напряжённость
    default_mood: tuple[float, float]
    anilist_genres: dict[str, FeatureWeights]
    anilist_tags: dict[str, FeatureWeights]
    tmdb_genres: dict[str, FeatureWeights]
    tmdb_keywords: dict[str, FeatureWeights]

    def index(self, feature: str) -> int:
        return self.features.index(feature)


@lru_cache(maxsize=1)
def load_mappings() -> Mappings:
    d = load_config().path("mappings_dir")
    read = lambda name: yaml.safe_load((d / name).read_text(encoding="utf-8"))  # noqa: E731
    feats, anilist, tmdb = read("features.yaml"), read("anilist.yaml"), read("tmdb.yaml")

    names = list(feats["features"])
    known = set(names)

    def table(raw: dict[str, Any], where: str) -> dict[str, FeatureWeights]:
        out = {k: _normalize(v) for k, v in (raw or {}).items()}
        for src, weights in out.items():
            unknown = set(weights) - known
            if unknown:
                raise ValueError(f"{where}: «{src}» ссылается на неизвестные признаки {sorted(unknown)}")
        return out

    return Mappings(
        features=names,
        labels={k: v["label"] for k, v in feats["features"].items()},
        moods=np.array([feats["features"][k]["mood"] for k in names], dtype=float),
        default_mood=tuple(feats.get("default_mood", [0.5, 0.5])),  # type: ignore[arg-type]
        anilist_genres=table(anilist["genres"], "anilist.yaml/genres"),
        anilist_tags=table(anilist["tags"], "anilist.yaml/tags"),
        tmdb_genres=table(tmdb["genres"], "tmdb.yaml/genres"),
        tmdb_keywords=table(tmdb["keywords"], "tmdb.yaml/keywords"),
    )
