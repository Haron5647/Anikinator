"""Функции принадлежности.

Все функции векторные: принимают число или numpy-массив и возвращают массив
степеней принадлежности в [0, 1].
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


class MembershipFunction(ABC):
    """Базовый класс функции принадлежности μ(x)."""

    kind: str = "base"

    @abstractmethod
    def __call__(self, x: ArrayLike) -> FloatArray: ...

    @abstractmethod
    def params(self) -> list[float]: ...

    def to_dict(self) -> dict[str, Any]:
        """Описание для панели «Почему так?» и для отчёта."""
        return {"kind": self.kind, "params": self.params()}

    def __repr__(self) -> str:
        return f"{type(self).__name__}({', '.join(f'{p:g}' for p in self.params())})"


class Trapezoidal(MembershipFunction):
    """Трапеция a ≤ b ≤ c ≤ d. При a == b (или c == d) — «плечо»: μ = 1 до края."""

    kind = "trap"

    def __init__(self, a: float, b: float, c: float, d: float) -> None:
        if not a <= b <= c <= d:
            raise ValueError(f"Трапеция требует a ≤ b ≤ c ≤ d, получено {a}, {b}, {c}, {d}")
        self.a, self.b, self.c, self.d = float(a), float(b), float(c), float(d)

    def __call__(self, x: ArrayLike) -> FloatArray:
        x = np.asarray(x, dtype=float)
        mu = np.zeros_like(x)
        # левый склон
        if self.b > self.a:
            rising = (x > self.a) & (x < self.b)
            mu[rising] = (x[rising] - self.a) / (self.b - self.a)
        # плато (включая вырожденные склоны)
        mu[(x >= self.b) & (x <= self.c)] = 1.0
        # правый склон
        if self.d > self.c:
            falling = (x > self.c) & (x < self.d)
            mu[falling] = (self.d - x[falling]) / (self.d - self.c)
        return mu

    def params(self) -> list[float]:
        return [self.a, self.b, self.c, self.d]


class Triangular(Trapezoidal):
    """Треугольник a ≤ b ≤ c — частный случай трапеции с b == c."""

    kind = "tri"

    def __init__(self, a: float, b: float, c: float) -> None:
        super().__init__(a, b, b, c)

    def params(self) -> list[float]:
        return [self.a, self.b, self.d]


class Gaussian(MembershipFunction):
    """Гауссова функция exp(−(x − m)² / (2σ²))."""

    kind = "gauss"

    def __init__(self, mean: float, sigma: float) -> None:
        if sigma <= 0:
            raise ValueError("σ должна быть положительной")
        self.mean, self.sigma = float(mean), float(sigma)

    def __call__(self, x: ArrayLike) -> FloatArray:
        x = np.asarray(x, dtype=float)
        return np.exp(-((x - self.mean) ** 2) / (2.0 * self.sigma**2))

    def params(self) -> list[float]:
        return [self.mean, self.sigma]


class Cyclic(MembershipFunction):
    """Функция на циклической шкале (время суток 0–24 ч).

    μ(x) = max(f(x − P), f(x), f(x + P)), поэтому терм «ночь» можно задать
    одной трапецией, переходящей через полночь, например (21, 23, 29, 31).
    """

    def __init__(self, base: MembershipFunction, period: float) -> None:
        if period <= 0:
            raise ValueError("Период должен быть положительным")
        self.base, self.period = base, float(period)
        self.kind = f"cyclic-{base.kind}"

    def __call__(self, x: ArrayLike) -> FloatArray:
        x = np.mod(np.asarray(x, dtype=float), self.period)
        return np.maximum.reduce([self.base(x - self.period), self.base(x), self.base(x + self.period)])

    def params(self) -> list[float]:
        return self.base.params()

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "params": self.params(), "period": self.period}


_CONSTRUCTORS: dict[str, type[MembershipFunction]] = {
    "trap": Trapezoidal,
    "tri": Triangular,
    "gauss": Gaussian,
}


def make_mf(spec: list[Any] | tuple[Any, ...], period: float | None = None) -> MembershipFunction:
    """Создаёт функцию из компактной записи вида ["trap", 0, 0, 0.2, 0.4] (удобно для YAML)."""
    kind, *params = spec
    if kind not in _CONSTRUCTORS:
        raise ValueError(f"Неизвестный тип функции принадлежности: {kind!r}")
    mf = _CONSTRUCTORS[kind](*map(float, params))
    return Cyclic(mf, period) if period else mf
