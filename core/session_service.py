"""Сессия пользователя: анкета → «Что сегодня?» → подбор → рекомендация.

Связывает профиль вкусов (core/profile), подбор (core/recommender),
статистику поведения (core/behavior) и нечёткие блоки интерфейса
(core/ui_controller). API — тонкая обёртка над этим модулем.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable

import numpy as np

from core.behavior import BehaviorStats
from core.catalog import Catalog, load_catalog
from core.config import load_config
from core.nlu import QueryIntent, parse_query
from core.profile import TasteProfile
from core.recommender import (
    MOOD_LABELS, STAGE_LABELS, TIME_LABELS, TYPE_LABELS, Card, Recommender, SelectionSession, SessionParams,
    format_duration,
)
from core.search import TitleIndex
from core.ui_controller import (
    VOICE_MODE_LABELS, InputDecision, LayoutDecision, OutputDecision, PaceDecision, UIController,
)

PHASES = ("questionnaire", "params", "selection", "done", "empty")
ACTIONS = ("choose", "both_missed", "watched", "details", "trailer", "surprise", "accept", "reject", "back", "repeat")
ORDINALS = ("первый", "второй", "третий", "четвёртый")


class ActionError(ValueError):
    """Действие невозможно в текущем состоянии (ответ 400/409 в API)."""


class AppCore:
    """Общие для всех сессий данные: каталог, подбор, поиск, нечёткие блоки."""

    def __init__(self, catalog: Catalog | None = None) -> None:
        self.catalog = catalog or load_catalog()
        self.rec = Recommender(self.catalog)
        self.index = TitleIndex(self.catalog)
        self.ui = UIController()
        self.cfg = load_config()

    def card_info(self, i: int) -> dict[str, Any]:
        """Описание тайтла для интерфейса (без полей сессии)."""
        cat = self.catalog
        r = cat.df.iloc[i]
        year = r["year"]
        year = None if year is None or str(year) == "<NA>" or (isinstance(year, float) and np.isnan(year)) else int(year)
        trailer = r["trailer_youtube"] if isinstance(r["trailer_youtube"], str) and r["trailer_youtube"] else None
        return {
            "uid": r["uid"],
            "title": r["title"],
            "title_orig": r["title_orig"] if r["title_orig"] != r["title"] else None,
            "type": r["type"],
            "type_label": TYPE_LABELS[r["type"]],
            "year": year,
            "duration": format_duration(r["duration_min"], int(r["episodes"]), r["episode_minutes"]),
            "duration_min": float(r["duration_min"]),
            "genres": [cat.feature_labels[g] for g in r["top_features"]],
            "rating": round(float(r["score"]) * 10, 1),
            "votes": int(r["votes"]),
            "desc_short": r["desc_short"],
            "desc_full": r["desc_full"],
            "poster": f"/api/poster/{r['uid']}",
            "trailer_youtube": trailer,
        }


@dataclass
class StepState:
    """Что сейчас на экране подбора."""

    stage: str = "explore"                     # explore | refine | recommend | surprise
    cards: list[Card] = field(default_factory=list)
    watched: dict[str, bool] = field(default_factory=dict)   # uid → понравилось
    pace_args: tuple | None = None             # входы блока «Темп» — чтобы пересчитать для панели
    started: float = 0.0                       # time.monotonic() показа шага
    details: bool = False
    trailer: bool = False
    buttons: set[str] = field(default_factory=set)


class UserSession:
    """Одна сессия: всё живёт в памяти и удаляется вместе с ней."""

    def __init__(self, core: AppCore, asr_available: bool = True, preference: str = "unknown",
                 hour: float | None = None) -> None:
        self.core = core
        self.created = time.time()
        self.phase = "questionnaire"
        self.preference = preference
        self.stats = BehaviorStats.initial(preference, asr_available)
        self.hour = hour
        self.profile = TasteProfile(len(core.catalog.feature_names))
        self.selection: SelectionSession | None = None
        self.intent: QueryIntent | None = None
        self.step = StepState()
        self.history: list[dict[str, Any]] = []
        self.accepted: str | None = None
        # последние решения нечётких блоков — для панели «Почему так?»
        self.input: InputDecision = core.ui.decide_input(self.stats, self._hour())
        self.pace: PaceDecision | None = None
        self.outputs: dict[str, OutputDecision] = {}
        self.layout: LayoutDecision = core.ui.decide_layout(self.stats)

    # ---------------------------------------------------------------- служебное
    def _hour(self) -> float:
        if self.hour is not None:
            return self.hour
        now = datetime.now()
        return now.hour + now.minute / 60

    def _feature_ids(self, names: Iterable[str]) -> list[int]:
        fn = self.core.catalog.feature_names
        bad = [n for n in names if n not in fn]
        if bad:
            raise ActionError(f"неизвестные признаки: {', '.join(bad)}")
        return [fn.index(n) for n in names]

    def _uid_row(self, uid: str) -> int:
        try:
            return self.core.catalog.index_of(uid)
        except KeyError:
            raise ActionError(f"нет тайтла {uid}") from None

    def _require(self, *phases: str) -> None:
        if self.phase not in phases:
            raise ActionError(f"действие недоступно на этапе «{self.phase}»")

    def _current(self, uid: str | None) -> Card:
        if uid is None:
            if len(self.step.cards) == 1:
                return self.step.cards[0]
            raise ActionError("не указан тайтл (uid)")
        for c in self.step.cards:
            if c.uid == uid:
                return c
        raise ActionError("этого тайтла нет среди показанных карточек")

    # ---------------------------------------------------------------- анкета и параметры
    def set_preference(self, preference: str) -> None:
        """Ответ «как удобнее общаться?» — стартовая статистика блока «Ввод»."""
        if preference not in load_config()["behavior"]["initial"]:
            raise ActionError(f"неизвестный способ: {preference}")
        self.preference = preference
        fresh = BehaviorStats.initial(preference, self.stats.asr_available)
        self.stats.voice_share, self.stats.text_share = fresh.voice_share, fresh.text_share
        self.input = self.core.ui.decide_input(self.stats, self._hour())

    def questionnaire(self, liked: Iterable[str] = (), disliked: Iterable[str] = (),
                      favorites: Iterable[str] = (), preference: str | None = None) -> None:
        self._require("questionnaire", "params")
        if preference:
            self.set_preference(preference)
        fav_rows = [self._uid_row(u) for u in list(favorites)[:3]]
        self.profile.init_questionnaire(
            self._feature_ids(liked), self._feature_ids(disliked),
            [self.core.catalog.features[i] for i in fav_rows],
        )
        self.phase = "params"

    def skip_questionnaire(self) -> None:
        self._require("questionnaire", "params")
        self.phase = "params"

    def set_params(
        self,
        query: str | None = None,
        types: Iterable[str] = (),
        time_budget: str | None = None,
        mood: str | None = None,
        features: Iterable[str] = (),
        reference_uid: str | None = None,
        comparative: str | None = None,
    ) -> None:
        """«Что сегодня?»: свободный запрос и/или параметры кнопками. Запускает (новый) подбор."""
        self._require("questionnaire", "params", "selection", "done", "empty")
        cat = self.core.catalog
        intent = parse_query(query, self.core.index) if query and query.strip() else QueryIntent()
        # кнопки уточняют запрос: явный выбор важнее слов
        types = set(types) | intent.types
        bad = types - set(TYPE_LABELS) - {"any"}
        if bad:
            raise ActionError(f"неизвестный тип: {', '.join(bad)}")
        if time_budget and time_budget not in TIME_LABELS:
            raise ActionError(f"неизвестный бюджет времени: {time_budget}")
        if mood and mood not in MOOD_LABELS:
            raise ActionError(f"неизвестное настроение: {mood}")
        feats = list(dict.fromkeys([*intent.features, *features]))
        self._feature_ids(feats)
        ref = reference_uid or (intent.reference.uid if intent.reference else None)
        if ref:
            self._uid_row(ref)
        params = SessionParams.build(
            cat, types=types, time_budget=time_budget or intent.time_budget, mood=mood or intent.mood,
            features=feats, reference_uid=ref, comparative=comparative or intent.comparative,
        )
        self.intent = intent
        if ref and not intent.reference:
            intent.understood.append(f"как «{params.reference_title}»")
        self.selection = SelectionSession(self.core.rec, self.profile, params)
        if ref:
            self.selection.rejected.add(ref)          # сам эталон не советуем
        self.history.clear()
        self.accepted = None
        self.phase = "selection"
        self._next_view()

    # ---------------------------------------------------------------- шаги
    def _next_view(self, surprise: bool = False) -> None:
        sel, ui, st = self.selection, self.core.ui, self.stats
        assert sel is not None
        every = load_config()["ui"]["input_block_every_n_steps"]
        if sel.steps % every == 0:
            self.input = ui.decide_input(st, self._hour())       # блок «Ввод»: старт и каждые N шагов
        args = (sel.profile.n_informative, sel.profile.volatility, st.decision_s,
                sel.both_missed_streak, sel.best_score(), sel.after_rejection)
        self.pace = ui.decide_pace(*args)
        if surprise:
            cards, stage = sel.surprise(), "surprise"
        else:
            cards, stage = sel.next_cards(self.pace.stage, self.pace.k), self.pace.stage
        self.step = StepState(stage=stage, cards=cards, pace_args=args, started=time.monotonic())
        self._decide_cards()
        self.phase = "selection" if cards else "empty"
        self._push_history()

    def _decide_cards(self) -> None:
        ui = self.core.ui
        self.outputs = {
            c.uid: ui.decide_output(self.stats, c.factors["score"],
                                    has_trailer=self.core.card_info(c.index)["trailer_youtube"] is not None)
            for c in self.step.cards
        }
        self.layout = ui.decide_layout(self.stats)

    def _push_history(self) -> None:
        sel = self.selection
        assert sel is not None
        snap = {
            "profile": copy.deepcopy(self.profile),
            "stats": copy.deepcopy(self.stats),
            "params": copy.deepcopy(sel.params),
            "sel": {k: copy.deepcopy(getattr(sel, k)) for k in
                    ("shown", "rejected", "current", "both_missed_streak", "steps", "accepted", "after_rejection")},
            "step": copy.deepcopy(self.step),
            "phase": self.phase,
        }
        self.history.append(snap)
        del self.history[:-load_config()["session"]["undo_depth"] - 1]

    def _restore(self, snap: dict[str, Any]) -> None:
        self.profile = copy.deepcopy(snap["profile"])
        self.stats = copy.deepcopy(snap["stats"])
        sel = SelectionSession(self.core.rec, self.profile, copy.deepcopy(snap["params"]))
        for k, v in snap["sel"].items():
            setattr(sel, k, copy.deepcopy(v))
        self.selection = sel
        self.step = copy.deepcopy(snap["step"])
        self.step.started = time.monotonic()
        self.phase = snap["phase"]
        self.pace = self.core.ui.decide_pace(*self.step.pace_args)
        self._decide_cards()

    def _finish_step(self, decision_s: float | None) -> None:
        if decision_s is None or decision_s <= 0:
            decision_s = time.monotonic() - self.step.started
        st = self.step
        self.stats.end_step(decision_s, max(1, len(st.cards)), st.details, st.trailer, st.buttons)

    def act(self, action: str, uid: str | None = None, liked: bool | None = None,
            decision_s: float | None = None, modality: str = "button") -> dict[str, Any]:
        """Реакция пользователя. Возвращает событие для лога."""
        if action not in ACTIONS:
            raise ActionError(f"неизвестное действие: {action}")
        if modality not in ("voice", "text", "button"):
            raise ActionError(f"неизвестный способ ввода: {modality}")
        self._require("selection", "empty", "done") if action == "back" else self._require("selection")
        sel = self.selection
        assert sel is not None
        self.stats.record_action(modality)
        st = self.step
        event: dict[str, Any] = {"action": action, "stage": st.stage, "k": len(st.cards), "step": sel.steps}

        if action == "choose":
            if st.stage == "recommend":
                raise ActionError("на рекомендации — «Беру» или «Не то»")
            card = self._current(uid)
            sel.choose(card.uid)
            event["score"] = round(card.factors["score"], 4)
            self._finish_step(decision_s)
            self._next_view()
        elif action == "both_missed":
            if st.stage == "recommend":
                raise ActionError("на рекомендации — «Не то»")
            st.buttons.add("both_missed")
            sel.both_missed()
            self._finish_step(decision_s)
            self._next_view()
        elif action == "watched":
            if liked is None:
                raise ActionError("укажите, понравилось ли (liked)")
            card = self._current(uid)
            sel.watched(card.uid, liked)
            st.watched[card.uid] = liked
            st.buttons.add("watched")
        elif action == "details":
            self._current(uid)
            st.details = True
            st.buttons.add("details")
        elif action == "trailer":
            self._current(uid)
            st.trailer = True
            st.buttons.add("trailer")
        elif action == "surprise":
            self._finish_step(decision_s)
            self._next_view(surprise=True)
        elif action == "accept":
            card = self._current(uid)
            sel.accept(card.uid)
            self.accepted = card.uid
            event["score"] = round(card.factors["score"], 4)
            self._finish_step(decision_s)
            self.phase = "done"
        elif action == "reject":
            if st.stage not in ("recommend", "surprise"):
                raise ActionError("«Не то» — только для рекомендации")
            card = self._current(uid)
            sel.reject_recommendation(card.uid)
            self._finish_step(decision_s)
            self._next_view()
        elif action == "back":
            if len(self.history) < 2:
                raise ActionError("отменять нечего")
            self.history.pop()                       # текущий экран
            self._restore(self.history[-1])          # предыдущий — остаётся в истории
            self.stats.buttons["back"].rate = max(self.stats.buttons["back"].rate, 0.2)
            self.stats.buttons["back"].last_used_step = self.stats.step
        elif action == "repeat":
            st.buttons.add("repeat")
        event["steps_total"] = sel.steps
        return event

    # ---------------------------------------------------------------- телеметрия
    def telemetry(self, noise_dbfs: float | None = None, noise_db: float | None = None,
                  asr_success: bool | None = None, asr_available: bool | None = None,
                  hour: float | None = None) -> None:
        if noise_dbfs is not None:
            self.stats.record_noise_dbfs(noise_dbfs)
        if noise_db is not None:
            self.stats.record_noise(noise_db)
        if asr_success is not None:
            self.stats.record_asr(asr_success)
        if asr_available is not None and asr_available != self.stats.asr_available:
            self.stats.asr_available = asr_available
            if not asr_available:
                self.stats.voice_share, self.stats.asr_success = 0.0, 0.0
            self.input = self.core.ui.decide_input(self.stats, self._hour())
        if hour is not None:
            self.hour = hour % 24

    # ---------------------------------------------------------------- вид
    def _say(self, cards: list[dict[str, Any]]) -> str:
        """Фраза для озвучки текущего экрана."""
        if self.phase == "questionnaire":
            return "Привет! Пара вопросов о вкусах — или можно пропустить."
        if self.phase == "params":
            return "Что сегодня? Тип, настроение, сколько времени — или назови похожий тайтл."
        if self.phase == "empty":
            return "Подходящих тайтлов не осталось. Попробуй другие параметры."
        if self.phase == "done":
            title = self.core.catalog.df.at[self.core.catalog.index_of(self.accepted), "title"] if self.accepted else ""
            return f"Отличный выбор: «{title}». Приятного просмотра!"
        if self.step.stage in ("recommend", "surprise") and cards:
            c = cards[0]
            word = "Советую" if self.step.stage == "recommend" else "Сюрприз"
            return f"{word}: «{c['title']}». {c.get('why') or ''}".strip()
        names = "; ".join(f"{ORDINALS[n]} — «{c['title']}»" for n, c in enumerate(cards[:4]))
        return f"Что ближе? {names}. Или скажи «оба мимо»."

    def view(self) -> dict[str, Any]:
        """Состояние экрана для веб-интерфейса (компактно: без хода нечёткого вывода)."""
        core = self.core
        cards: list[dict[str, Any]] = []
        for n, c in enumerate(self.step.cards if self.phase == "selection" else []):
            info = core.card_info(c.index)
            out = self.outputs.get(c.uid)
            info.update({
                "n": n + 1,
                "role": c.role,
                "factors": {k: round(v, 4) for k, v in c.factors.items()},
                "watched": self.step.watched.get(c.uid),
            })
            if out:
                info.update({"detail_level": out.detail_level, "lines": out.lines,
                             "speak": out.speak_on, "autotrailer": out.autotrailer_on})
            if self.step.stage in ("recommend", "surprise"):
                info["why"] = self.selection.explain(c.uid).text if self.selection else None
            cards.append(info)
        accepted = core.card_info(core.catalog.index_of(self.accepted)) if self.accepted else None
        sel = self.selection
        pace = self.pace
        cat = core.catalog
        top_like = [cat.feature_labels[cat.feature_names[i]] for i in np.argsort(-self.profile.like)[:3]
                    if self.profile.like[i] > 0.05]
        return {
            "phase": self.phase,
            "step": sel.steps if sel else 0,
            "stage": self.step.stage if sel else None,
            "stage_label": STAGE_LABELS.get(self.step.stage, "сюрприз") if sel else None,
            "cards": cards,
            "accepted": accepted,
            "can_undo": len(self.history) >= 2,
            "understood": self.intent.understood if self.intent else [],
            "params": sel.params.to_dict() | {"target_features": None, "word_features": None} if sel else None,
            "profile": {"top_like": top_like, "reactions": self.profile.n_informative,
                        "eta": round(self.profile.eta, 4)},
            "ui": {
                "voice_mode": self.input.mode,
                "voice_mode_label": VOICE_MODE_LABELS[self.input.mode],
                "search_on_top": self.input.search_on_top,
                "asr_available": self.stats.asr_available,
                "show_surprise": bool(pace and pace.show_surprise),
                "buttons": self.layout.visible,
            },
            "say": self._say(cards),
        }

    def why(self) -> dict[str, Any]:
        """Полный ход нечёткого вывода всех блоков — панель «Почему так?»."""
        cards = {}
        for c in self.step.cards:
            out = self.outputs.get(c.uid)
            cards[c.uid] = {
                "title": self.core.catalog.df.at[c.index, "title"],
                "factors": {k: round(v, 4) for k, v in c.factors.items()},
                "explanation": self.selection.explain(c.uid).parts if self.selection else None,
                "output": out.to_dict() if out else None,
            }
        return {
            "input": self.input.to_dict(),
            "pace": self.pace.to_dict() if self.pace else None,
            "layout": self.layout.to_dict(),
            "cards": cards,
            "behavior": self.stats.to_dict(),
            "profile": {"like": self.profile.like.round(4).tolist(), "dislike": self.profile.dislike.round(4).tolist(),
                        "features": self.core.catalog.feature_names},
        }
