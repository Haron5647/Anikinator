"""Нечёткое управление интерфейсом: четыре системы Мамдани.

  «Ввод»      — голосовой режим и место строки поиска        (старт сессии и каждые 5 шагов)
  «Вывод»     — подробность описания, озвучка, автотрейлер   (каждая карточка)
  «Темп»      — стадия подбора, число карточек, «Удиви меня» (каждый шаг)
  «Раскладка» — какие кнопки на экране, какие в меню         (каждая кнопка на каждом шаге)

Переменные — rules/<блок>.yaml, правила — rules/<блок>.txt. Каждое решение
возвращает и чёткое значение, и полный InferenceResult для панели «Почему так?».
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from typing import Any

import yaml

from core.behavior import BehaviorStats
from core.config import load_config
from fuzzy.mamdani import InferenceResult, MamdaniSystem, system_from_spec

VOICE_MODES = ("no_voice", "cards_mic", "voice_main")
VOICE_MODE_LABELS = {"no_voice": "карточки без голоса", "cards_mic": "карточки с микрофоном",
                     "voice_main": "голос главный"}
DETAIL_LEVELS = ("short", "medium", "full")
DETAIL_LINES = {"short": 1, "medium": 3, "full": None}


@lru_cache(maxsize=None)
def load_block(name: str) -> MamdaniSystem:
    """Система Мамдани блока из rules/<name>.yaml и rules/<name>.txt."""
    d = load_config().path("rules_dir")
    spec = yaml.safe_load((d / f"{name}.yaml").read_text(encoding="utf-8"))
    return system_from_spec(spec, rules_path=d / f"{name}.txt")


def _level(value: float, thresholds: list[float], labels: tuple[str, ...]) -> str:
    lo, hi = thresholds
    return labels[0] if value < lo else labels[1] if value < hi else labels[2]


# ------------------------------------------------------------------ решения
@dataclass
class InputDecision:
    voice: float
    search: float
    mode: str                     # no_voice | cards_mic | voice_main
    search_on_top: bool
    result: InferenceResult | None
    forced: str | None = None     # почему решение принято без нечёткого вывода

    def to_dict(self) -> dict[str, Any]:
        return {"voice": round(self.voice, 4), "search": round(self.search, 4), "mode": self.mode,
                "mode_label": VOICE_MODE_LABELS[self.mode], "search_on_top": self.search_on_top,
                "forced": self.forced, "inference": self.result.to_dict() if self.result else None}


@dataclass
class OutputDecision:
    detail: float
    speak: float
    autotrailer: float
    detail_level: str             # short | medium | full
    lines: int | None             # 1, 3 или None (полностью)
    speak_on: bool
    autotrailer_on: bool
    result: InferenceResult

    def to_dict(self) -> dict[str, Any]:
        return {"detail": round(self.detail, 4), "speak": round(self.speak, 4),
                "autotrailer": round(self.autotrailer, 4), "detail_level": self.detail_level,
                "lines": self.lines, "speak_on": self.speak_on, "autotrailer_on": self.autotrailer_on,
                "inference": self.result.to_dict()}


@dataclass
class PaceDecision:
    stage_value: float
    cards_value: float
    surprise: float
    stage: str                    # explore | refine | recommend
    k: int
    show_surprise: bool
    result: InferenceResult
    forced: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"stage_value": round(self.stage_value, 4), "cards_value": round(self.cards_value, 4),
                "surprise": round(self.surprise, 4), "stage": self.stage, "k": self.k,
                "show_surprise": self.show_surprise, "forced": self.forced, "inference": self.result.to_dict()}


@dataclass
class LayoutDecision:
    visible: dict[str, bool] = field(default_factory=dict)
    values: dict[str, float] = field(default_factory=dict)
    results: dict[str, InferenceResult] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"visible": self.visible, "values": {k: round(v, 4) for k, v in self.values.items()},
                "inference": {k: r.to_dict() for k, r in self.results.items()}}


# ------------------------------------------------------------------ контроллер
class UIController:
    """Четыре нечётких блока интерфейса."""

    def __init__(self) -> None:
        cfg = load_config()
        self.ui = cfg["ui"]
        self.pace_cfg = cfg["pace"]
        self.buttons = cfg["buttons"]
        self.input_block = load_block("input")
        self.output_block = load_block("output")
        self.pace_block = load_block("pace")
        self.layout_block = load_block("layout")

    @property
    def blocks(self) -> dict[str, MamdaniSystem]:
        return {"input": self.input_block, "output": self.output_block,
                "pace": self.pace_block, "layout": self.layout_block}

    # --- «Ввод»
    def input_inputs(self, stats: BehaviorStats, hour: float | None = None) -> dict[str, float]:
        if hour is None:
            now = datetime.now()
            hour = now.hour + now.minute / 60
        return {"voice_share": stats.voice_share, "text_share": stats.text_share, "noise": stats.noise_db,
                "hour": hour, "asr": stats.asr_success if stats.asr_available else 0.0}

    def decide_input(self, stats: BehaviorStats, hour: float | None = None) -> InputDecision:
        result = self.input_block.infer(self.input_inputs(stats, hour))
        voice, search = result.value("voice"), result.value("search")
        if not stats.asr_available:
            # распознавания речи в браузере нет — голос не предлагаем, но вывод считаем для панели
            return InputDecision(0.0, max(search, self.ui["search_bar_threshold"]), "no_voice", True, result,
                                 forced="распознавание речи недоступно в браузере")
        mode = _level(voice, self.ui["voice_mode_thresholds"], VOICE_MODES)
        return InputDecision(voice, search, mode, search >= self.ui["search_bar_threshold"], result)

    # --- «Вывод»
    def output_inputs(self, stats: BehaviorStats, card_fit: float) -> dict[str, float]:
        return {"details_rate": stats.details_rate, "trailer_rate": stats.trailer_rate, "dwell": stats.dwell_s,
                "voice_session": stats.voice_share, "card_fit": card_fit}

    def decide_output(self, stats: BehaviorStats, card_fit: float, has_trailer: bool = True) -> OutputDecision:
        result = self.output_block.infer(self.output_inputs(stats, card_fit))
        detail, speak, auto = result.value("detail"), result.value("speak"), result.value("autotrailer")
        level = _level(detail, self.ui["detail_thresholds"], DETAIL_LEVELS)
        return OutputDecision(
            detail, speak, auto, level, DETAIL_LINES[level],
            speak_on=speak >= self.ui["speak_threshold"],
            autotrailer_on=has_trailer and auto >= self.ui["autotrailer_threshold"],
            result=result,
        )

    # --- «Темп»
    def speed(self, decision_s: float) -> float:
        """Скорость решений ∈ [0, 1] из сглаженного времени на шаг."""
        fast, slow = self.pace_cfg["speed_fast_s"], self.pace_cfg["speed_slow_s"]
        return float(min(1.0, max(0.0, (slow - decision_s) / (slow - fast))))

    def pace_inputs(self, n_informative: int, volatility: float, decision_s: float, misses: int,
                    best: float) -> dict[str, float]:
        return {"reactions": n_informative, "volatility": volatility, "speed": self.speed(decision_s),
                "misses": misses, "best": best}

    def decide_pace(
        self,
        n_informative: int,
        volatility: float,
        decision_s: float,
        misses: int,
        best: float,
        after_rejection: bool = False,
    ) -> PaceDecision:
        result = self.pace_block.infer(self.pace_inputs(n_informative, volatility, decision_s, misses, best))
        stage_v, cards_v, surprise = result.value("stage"), result.value("cards"), result.value("surprise")
        stage = _level(stage_v, self.ui["stage_thresholds"], ("explore", "refine", "recommend"))
        forced = None
        if after_rejection and stage == "recommend":
            stage, forced = "refine", "после отказа от рекомендации — уточнять (правило из ТЗ)"
        k = 1 if stage == "recommend" else int(min(self.ui["cards_max"], max(self.ui["cards_min"], int(cards_v + 0.5))))
        if stage != "recommend":
            k = max(k, 2)         # выбор из одной карточки не даёт информации
        return PaceDecision(stage_v, cards_v, surprise, stage, k,
                            surprise >= self.ui["surprise_threshold"], result, forced)

    # --- «Раскладка»
    def decide_layout(self, stats: BehaviorStats) -> LayoutDecision:
        out = LayoutDecision()
        for name, b in self.buttons.items():
            bs = stats.buttons.get(name)
            usage = bs.rate if bs else 0.0
            since = stats.steps_since(name) if bs else stats.step
            r = self.layout_block.infer({"usage": usage, "since": since, "importance": b["importance"]})
            v = r.value("visibility")
            out.values[name], out.results[name] = v, r
            out.visible[name] = v >= self.ui["layout_hide_threshold"]
        return out

    # --- описание для отчёта и панели
    def describe(self) -> dict[str, Any]:
        return {name: block.describe() for name, block in self.blocks.items()}
