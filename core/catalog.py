"""Загрузка собранного каталога для подбора и API."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from core.config import load_config


@dataclass
class Catalog:
    df: pd.DataFrame              # строки тайтлов
    features: np.ndarray          # [N, F] степени принадлежности признакам
    feature_names: list[str]
    feature_labels: dict[str, str]
    origin: str                   # full | sample

    def __len__(self) -> int:
        return len(self.df)

    def index_of(self, uid: str) -> int:
        idx = np.flatnonzero(self.df["uid"].to_numpy() == uid)
        if idx.size == 0:
            raise KeyError(uid)
        return int(idx[0])


def catalog_dir(prefer_full: bool = True) -> Path:
    """Полный каталог, если он собран, иначе маленький из репозитория."""
    cfg = load_config()
    full, sample = cfg.path("catalog_dir"), cfg.path("sample_built_dir")
    if prefer_full and (full / "catalog.parquet").exists():
        return full
    if (sample / "catalog.parquet").exists():
        return sample
    raise FileNotFoundError("Каталог не собран: python -m data.build_catalog --sample")


def load_catalog(directory: Path | None = None) -> Catalog:
    d = directory or catalog_dir()
    meta = json.loads((d / "catalog_meta.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(d / "catalog.parquet")
    feats = np.load(d / "features.npy")
    if len(df) != feats.shape[0] or feats.shape[1] != len(meta["features"]):
        raise ValueError(f"{d}: catalog.parquet и features.npy не согласованы")
    return Catalog(df, feats, meta["features"], meta["feature_labels"], meta["origin"])
