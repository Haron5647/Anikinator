"""Нечёткий профиль вкусов: Like(g), Dislike(g), число наблюдений n(g).

Все обновления имеют вид μ ← μ + w·(1 − μ), поэтому значения не выходят
за [0, 1]: это нечёткое «ИЛИ» (вероятностная сумма) старого значения и
нового свидетельства силы w.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from core.config import load_config

Vector = np.ndarray


def _soft_or(mu: Vector, w: Vector) -> Vector:
    """μ + w·(1 − μ), w ∈ [0, 1]."""
    return mu + np.clip(w, 0.0, 1.0) * (1.0 - mu)


@dataclass
class TasteProfile:
    """Профиль одного зрителя на время сессии."""

    n_features: int
    like: Vector = field(default=None)  # type: ignore[assignment]
    dislike: Vector = field(default=None)  # type: ignore[assignment]
    n_obs: Vector = field(default=None)  # type: ignore[assignment]
    n_informative: int = 0
    watched: dict[str, bool] = field(default_factory=dict)       # uid → понравилось ли
    like_deltas: deque[float] = field(default_factory=lambda: deque(maxlen=50))

    def __post_init__(self) -> None:
        zeros = lambda: np.zeros(self.n_features)  # noqa: E731
        self.like = zeros() if self.like is None else np.asarray(self.like, dtype=float)
        self.dislike = zeros() if self.dislike is None else np.asarray(self.dislike, dtype=float)
        self.n_obs = zeros() if self.n_obs is None else np.asarray(self.n_obs, dtype=float)

    # ------------------------------------------------------------ скорость обучения
    @property
    def eta(self) -> float:
        """η = max(η_min, η₀ · decayⁿ), n — число информативных реакций."""
        r = load_config()["recommender"]
        return max(r["eta_min"], r["eta_start"] * r["eta_decay"] ** self.n_informative)

    @property
    def volatility(self) -> float:
        """Изменчивость профиля: средний |ΔLike| за последние шаги (вход блока «Темп»)."""
        window = load_config()["recommender"]["volatility_window"]
        recent = list(self.like_deltas)[-window:]
        return float(np.mean(recent)) if recent else 0.0

    def _commit(self, old_like: Vector) -> None:
        self.like_deltas.append(float(np.abs(self.like - old_like).mean()))
        self.n_informative += 1

    # ------------------------------------------------------------ анкета
    def init_questionnaire(
        self,
        liked: Iterable[int] = (),
        disliked: Iterable[int] = (),
        favorites: Iterable[Vector] = (),
    ) -> None:
        """Холодный старт: любимые и нелюбимые признаки, признаки любимых тайтлов."""
        r = load_config()["recommender"]
        for i in liked:
            self.like[i] = max(self.like[i], r["questionnaire_like"])
        for i in disliked:
            self.dislike[i] = max(self.dislike[i], r["questionnaire_dislike"])
        for t in favorites:
            self.like = np.maximum(self.like, r["favorite_like"] * np.asarray(t))
            self.n_obs += t

    # ------------------------------------------------------------ реакции
    def chose(self, a: Vector, rejected: Iterable[Vector] = ()) -> None:
        """Выбрал A среди показанных; остальные — отвергнуты."""
        eta, old = self.eta, self.like.copy()
        half = eta * load_config()["recommender"]["reject_eta_mult"]
        self.like = _soft_or(self.like, eta * a)
        self.n_obs += a
        for b in rejected:
            # общие с A признаки не штрафуем: b·(1 − a)
            self.dislike = _soft_or(self.dislike, half * b * (1.0 - a))
            self.n_obs += b
        self._commit(old)

    def both_missed(self, shown: Iterable[Vector]) -> None:
        """«Оба мимо»: ни одна карточка не подошла."""
        eta, old = self.eta, self.like.copy()
        for t in shown:
            self.dislike = _soft_or(self.dislike, eta * t)
            self.n_obs += t
        self._commit(old)

    def watched_title(self, uid: str, t: Vector, liked: bool) -> None:
        """«Смотрел, понравилось / не понравилось» — сильнее обычного выбора (1.5η)."""
        eta, old = self.eta * load_config()["recommender"]["watched_eta_mult"], self.like.copy()
        if liked:
            self.like = _soft_or(self.like, eta * t)
        else:
            self.dislike = _soft_or(self.dislike, eta * t)
        self.n_obs += t
        self.watched[uid] = liked
        self._commit(old)

    def rejected_recommendation(self, t: Vector) -> None:
        """Отказ от итоговой рекомендации («Не то»)."""
        eta, old = self.eta, self.like.copy()
        self.dislike = _soft_or(self.dislike, eta * t)
        self.n_obs += t
        self._commit(old)

    # ------------------------------------------------------------ разведка
    def uncertainty(self) -> Vector:
        """u(g) = 1 / (1 + n(g)): чем меньше знаем о признаке, тем больше."""
        return 1.0 / (1.0 + self.n_obs)

    # ------------------------------------------------------------ совместный просмотр (бонус)
    def intersect(self, other: TasteProfile) -> TasteProfile:
        """«Смотрим вдвоём»: нечёткое пересечение (min) симпатий, объединение (max) антипатий."""
        return TasteProfile(
            self.n_features,
            like=np.minimum(self.like, other.like),
            dislike=np.maximum(self.dislike, other.dislike),
            n_obs=np.minimum(self.n_obs, other.n_obs),
            watched={**self.watched, **other.watched},
        )

    # ------------------------------------------------------------ сериализация
    def to_dict(self) -> dict[str, Any]:
        return {
            "like": self.like.round(5).tolist(),
            "dislike": self.dislike.round(5).tolist(),
            "n_obs": self.n_obs.round(5).tolist(),
            "n_informative": self.n_informative,
            "watched": self.watched,
            "like_deltas": list(self.like_deltas),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> TasteProfile:
        p = cls(len(d["like"]), like=d["like"], dislike=d["dislike"], n_obs=d["n_obs"],
                n_informative=d["n_informative"], watched=dict(d["watched"]))
        p.like_deltas.extend(d.get("like_deltas", []))
        return p
