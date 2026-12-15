"""Статистика поведения пользователя со сглаживанием s ← (1 − α)·s + α·x.

Экспоненциальное сглаживание (α = 0.2) делает так, что интерфейс реагирует
на недавнее поведение, а не на всю историю: вклад события k шагов назад
весит α·(1 − α)^k.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

from core.config import load_config


def _smooth(old: float, x: float) -> float:
    a = load_config()["behavior"]["smoothing"]
    return (1 - a) * old + a * x


@dataclass
class ButtonStats:
    rate: float = 0.0            # сглаженная частота нажатий за шаг
    last_used_step: int = 0      # шаг последнего нажатия (0 — с начала сессии не нажимали)


@dataclass
class BehaviorStats:
    voice_share: float = 0.3     # доля действий голосом
    text_share: float = 0.3      # доля текстовых запросов
    asr_success: float = 0.8     # доля успешно распознанных голосовых команд
    asr_available: bool = True   # есть ли в браузере SpeechRecognition
    noise_db: float = 40.0       # уровень шума, дБ
    details_rate: float = 0.0    # как часто открывают «подробнее»
    trailer_rate: float = 0.0    # как часто смотрят трейлеры
    dwell_s: float = 8.0         # среднее время на карточку, с
    decision_s: float = 10.0     # среднее время на решение (шаг), с
    step: int = 0
    buttons: dict[str, ButtonStats] = field(default_factory=dict)

    # ------------------------------------------------------------ старт
    @classmethod
    def initial(cls, preference: str = "unknown", asr_available: bool = True) -> BehaviorStats:
        """Стартовая статистика из анкеты: «как удобнее общаться — голосом, текстом, кнопками?»."""
        b = load_config()["behavior"]
        init = b["initial"].get(preference, b["initial"]["unknown"])
        stats = cls(
            voice_share=init["voice_share"] if asr_available else 0.0,
            text_share=init["text_share"],
            asr_success=b["initial_asr_success"] if asr_available else 0.0,
            asr_available=asr_available,
            noise_db=b["initial_noise_db"],
            dwell_s=b["initial_dwell_s"],
            decision_s=b["initial_decision_s"],
        )
        stats.buttons = {name: ButtonStats() for name in load_config()["buttons"]}
        return stats

    # ------------------------------------------------------------ события
    def record_action(self, modality: str) -> None:
        """Любое действие пользователя: voice | text | button."""
        self.voice_share = _smooth(self.voice_share, 1.0 if modality == "voice" else 0.0)
        self.text_share = _smooth(self.text_share, 1.0 if modality == "text" else 0.0)

    def record_asr(self, success: bool) -> None:
        """Результат распознавания голосовой команды (понятая команда или нет)."""
        self.asr_success = _smooth(self.asr_success, 1.0 if success else 0.0)

    def record_noise(self, db: float) -> None:
        self.noise_db = _smooth(self.noise_db, db)

    def record_noise_dbfs(self, dbfs: float) -> None:
        """RMS из Web Audio (dBFS ≤ 0) → приблизительные дБ."""
        self.record_noise(dbfs + load_config()["behavior"]["noise_dbfs_offset"])

    def end_step(
        self,
        decision_s: float,
        n_cards: int,
        details_opened: bool = False,
        trailer_opened: bool = False,
        buttons_used: Iterable[str] = (),
    ) -> None:
        """Конец шага подбора (пользователь отреагировал на карточки)."""
        self.step += 1
        self.details_rate = _smooth(self.details_rate, 1.0 if details_opened else 0.0)
        self.trailer_rate = _smooth(self.trailer_rate, 1.0 if trailer_opened else 0.0)
        self.decision_s = _smooth(self.decision_s, max(0.0, decision_s))
        self.dwell_s = _smooth(self.dwell_s, max(0.0, decision_s) / max(1, n_cards))
        used = set(buttons_used)
        for name, b in self.buttons.items():
            b.rate = _smooth(b.rate, 1.0 if name in used else 0.0)
            if name in used:
                b.last_used_step = self.step

    def steps_since(self, button: str) -> int:
        return self.step - self.buttons[button].last_used_step

    # ------------------------------------------------------------ сериализация
    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["buttons"] = {k: asdict(v) for k, v in self.buttons.items()}
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> BehaviorStats:
        d = dict(d)
        buttons = {k: ButtonStats(**v) for k, v in d.pop("buttons", {}).items()}
        return cls(**d, buttons=buttons)
