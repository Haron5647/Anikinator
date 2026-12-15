"""Подбор: подходящесть тайтлов, разведка, выбор карточек, объяснения.

Подходящесть (векторно по всему каталогу):
    like  = floor + (1 − floor) · Σ min(Like'(g), t(g)) / Σ t(g),  Like' = max(Like, цель сессии)
    dis   = Σ min(Dislike(g), t(g)) / Σ t(g)
    mood  = 1 − max(|Δ лёгкость|, |Δ напряжённость|)
    time  = μ_бюджет(длительность)
    score = like · (1 − dis) · mood · time · (base + (1 − base) · оценка)
Произведение — t-норма (нечёткое «И»).

Разведка: u(g) = 1/(1 + n(g)), explore(t) = Σ t(g)·u(g) / Σ t(g).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from core.catalog import Catalog
from core.config import load_config
from core.nlu import QueryIntent
from core.profile import TasteProfile
from fuzzy.mf import Trapezoidal

STAGES = ("explore", "refine", "recommend")
STAGE_LABELS = {"explore": "исследовать", "refine": "уточнять", "recommend": "рекомендовать"}
MOOD_LABELS = {"laugh": "посмеяться", "thrill": "понервничать", "think": "подумать", "relax": "расслабиться"}
TIME_LABELS = {"evening": "на вечер", "few_evenings": "на пару вечеров", "long": "надолго"}
TYPE_LABELS = {"anime": "аниме", "cartoon": "мультфильм", "movie": "фильм", "series": "сериал"}


# ------------------------------------------------------------------ параметры сессии
@dataclass
class SessionParams:
    """Что задал пользователь на экране «Что сегодня?» (и что уточнилось по ходу)."""

    types: set[str] = field(default_factory=set)           # пусто — любые
    time_budget: str | None = None                          # evening | few_evenings | long
    budget_trapezoid: tuple[float, float, float, float] | None = None
    mood: str | None = None                                 # laugh | thrill | think | relax
    mood_target: np.ndarray | None = None                   # (лёгкость, напряжённость), уточняется
    target_features: np.ndarray | None = None               # max(признаки «как X», слова запроса) — для объяснений
    word_features: np.ndarray | None = None                 # признаки из слов запроса («про космос»)
    reference_uid: str | None = None
    reference_title: str | None = None

    @classmethod
    def build(
        cls,
        catalog: Catalog,
        types: Iterable[str] = (),
        time_budget: str | None = None,
        mood: str | None = None,
        features: Iterable[str] = (),
        reference_uid: str | None = None,
        comparative: str | None = None,
    ) -> SessionParams:
        cfg = load_config()
        p = cls(types=set(types) - {"any"}, mood=mood)
        if mood:
            p.mood_target = np.array(cfg["moods"][mood], dtype=float)
        if time_budget:
            p.time_budget = time_budget
            p.budget_trapezoid = tuple(cfg["time_budget"][time_budget])  # type: ignore[assignment]
        target = np.zeros(len(catalog.feature_names))
        for f in features:
            target[catalog.feature_names.index(f)] = 1.0
        if target.any():
            p.word_features = target.copy()
        if reference_uid:
            i = catalog.index_of(reference_uid)
            target = np.maximum(target, catalog.features[i])
            p.reference_uid, p.reference_title = reference_uid, catalog.df.at[i, "title"]
            if comparative:
                d = float(catalog.df.at[i, "duration_min"])
                r = cfg["recommender"]
                if comparative == "shorter":
                    p.budget_trapezoid = (0.0, 0.0, r["shorter_factor"] * d, d)
                elif comparative == "longer":
                    p.budget_trapezoid = (d, r["longer_factor"] * d, 1e9, 1e9)
        if target.any():
            p.target_features = target
        return p

    @classmethod
    def from_intent(cls, catalog: Catalog, intent: QueryIntent) -> SessionParams:
        return cls.build(
            catalog,
            types=intent.types,
            time_budget=intent.time_budget,
            mood=intent.mood,
            features=intent.features,
            reference_uid=intent.reference.uid if intent.reference else None,
            comparative=intent.comparative,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "types": sorted(self.types),
            "time_budget": self.time_budget,
            "budget_trapezoid": list(self.budget_trapezoid) if self.budget_trapezoid else None,
            "mood": self.mood,
            "mood_target": None if self.mood_target is None else self.mood_target.round(4).tolist(),
            "target_features": None if self.target_features is None else self.target_features.round(4).tolist(),
            "word_features": None if self.word_features is None else self.word_features.round(4).tolist(),
            "reference_uid": self.reference_uid,
            "reference_title": self.reference_title,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SessionParams:
        arr = lambda v: None if v is None else np.array(v, dtype=float)  # noqa: E731
        return cls(
            types=set(d["types"]), time_budget=d["time_budget"],
            budget_trapezoid=tuple(d["budget_trapezoid"]) if d["budget_trapezoid"] else None,  # type: ignore[arg-type]
            mood=d["mood"], mood_target=arr(d["mood_target"]), target_features=arr(d["target_features"]),
            word_features=arr(d.get("word_features")),
            reference_uid=d["reference_uid"], reference_title=d["reference_title"],
        )


# ------------------------------------------------------------------ карточки
@dataclass
class Card:
    index: int
    uid: str
    role: str                     # best | explore | surprise | recommend
    factors: dict[str, float]     # like, dis, mood, time, quality, score (+ explore)

    def to_dict(self) -> dict[str, Any]:
        return {"uid": self.uid, "role": self.role, "factors": {k: round(v, 4) for k, v in self.factors.items()}}


@dataclass
class Explanation:
    text: str
    parts: dict[str, Any]


_FRANCHISE_CUT = re.compile(r"[:(—–-].*$|\s+(\d+|ii|iii|iv|сезон.*|season.*|часть.*|part.*|фильм.*|movie.*)$")


def franchise_key(title: str) -> str:
    """Грубый ключ франшизы: «Атака титанов 3: часть 2» → «атака титанов»."""
    t = title.lower().replace("ё", "е")
    prev = None
    while prev != t:
        prev, t = t, _FRANCHISE_CUT.sub("", t).strip()
    return t or title.lower()


def format_duration(minutes: float, episodes: int | None = None, episode_minutes: float | None = None) -> str:
    def hm(m: float) -> str:
        m = int(round(m))
        if m < 60:
            return f"{m} мин"
        h, mm = divmod(m, 60)
        return f"{h} ч {mm} мин" if mm else f"{h} ч"

    if episodes and episodes > 1 and episode_minutes:
        total = minutes / 60
        total_s = f"около {round(total)} ч" if total >= 3 else hm(minutes)
        return f"{episodes} {_plural(episodes, 'серия', 'серии', 'серий')} по {int(round(episode_minutes))} мин, всего {total_s}"
    return hm(minutes)


def _plural(n: int, one: str, few: str, many: str) -> str:
    n = abs(n) % 100
    if 11 <= n <= 19:
        return many
    n %= 10
    return one if n == 1 else few if 2 <= n <= 4 else many


# ------------------------------------------------------------------ рекомендатель
class Recommender:
    """Векторный расчёт подходящести по всему каталогу."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog
        df = catalog.df
        self.T = catalog.features.astype(float)
        self.sumT = np.maximum(self.T.sum(axis=1), 1e-9)
        self.duration = df["duration_min"].to_numpy(dtype=float)
        self.types = df["type"].to_numpy()
        self.rating = self._adjusted_rating(df["score"].to_numpy(dtype=float), df["votes"].to_numpy(dtype=float))
        self.mood = df[["lightness", "tension"]].to_numpy(dtype=float)
        self.uids = df["uid"].to_numpy()
        self.main = df["main_feature"].to_numpy()
        self.franchise = np.array([franchise_key(t) for t in df["title"]])
        self._row_by_uid = {u: i for i, u in enumerate(self.uids)}
        self.cfg = load_config()["recommender"]

    def _adjusted_rating(self, score: np.ndarray, votes: np.ndarray) -> np.ndarray:
        """Байесовская оценка внутри типа: мало голосов — ближе к средней по типу."""
        q = load_config()["recommender"]["prior_votes_quantile"]
        out = score.copy()
        for t in np.unique(self.types):
            sel = self.types == t
            m = float(np.quantile(votes[sel], q))
            c = float(score[sel].mean())
            out[sel] = (votes[sel] * score[sel] + m * c) / (votes[sel] + m)
        return out

    def row(self, uid: str) -> int:
        return self._row_by_uid[uid]

    # --- множители подходящести
    def factors(self, profile: TasteProfile, params: SessionParams) -> dict[str, np.ndarray]:
        r = self.cfg
        floor = r["like_floor"]
        like = floor + (1 - floor) * np.minimum(profile.like, self.T).sum(1) / self.sumT
        target = self.target_match(params)
        if target is not None:
            # нечёткое ИЛИ: «нравится по профилю» ИЛИ «похоже на то, что просили»
            like = np.maximum(like, floor + (1 - floor) * target)
        dis = np.minimum(profile.dislike, self.T).sum(1) / self.sumT
        if params.mood_target is not None:
            delta = np.abs(self.mood - params.mood_target)
            mood = 1.0 - delta.max(axis=1)
        else:
            mood = np.ones(len(self.T))
        if params.budget_trapezoid is not None:
            time = Trapezoidal(*params.budget_trapezoid)(self.duration)
        else:
            time = np.ones(len(self.T))
        quality = r["score_quality_base"] + (1 - r["score_quality_base"]) * self.rating
        # «как X» без явного типа: тот же тип, что у X, предпочтительнее (мягко, не фильтром)
        kind = np.ones(len(self.T))
        if params.reference_uid and not params.types:
            kind = np.where(self.types == self.types[self.row(params.reference_uid)], 1.0, r["reference_other_type"])
        score = like * (1 - dis) * mood * time * kind * quality
        return {"like": like, "dis": dis, "mood": mood, "time": time, "kind": kind, "quality": quality,
                "score": score}

    def target_match(self, params: SessionParams) -> np.ndarray | None:
        """Совпадение с целью сессии.

        «Как X» — нечёткий коэффициент Жаккара Σmin(X, t) / Σmax(X, t): у узко
        размеченного тайтла с одним общим признаком он низкий.
        Слова запроса («про космос») — доля запрошенного, которую покрывает тайтл:
        Σmin(W, t) / ΣW. Если есть и то и другое — среднее.
        """
        parts = []
        if params.reference_uid is not None:
            ref = self.T[self.row(params.reference_uid)]
            parts.append(np.minimum(ref, self.T).sum(1) / np.maximum(np.maximum(ref, self.T).sum(1), 1e-9))
        if params.word_features is not None and params.word_features.any():
            w = params.word_features
            parts.append(np.minimum(w, self.T).sum(1) / w.sum())
        return np.mean(parts, axis=0) if parts else None

    def explore_scores(self, profile: TasteProfile, f: dict[str, np.ndarray]) -> np.ndarray:
        explore = (self.T * profile.uncertainty()).sum(1) / self.sumT
        result = explore * (1 - f["dis"]) * f["time"] * f["kind"] * self.rating
        if self.cfg.get("explore_use_mood", False):
            result = result * f["mood"]
        return result

    def candidates(self, profile: TasteProfile, params: SessionParams, exclude: Iterable[str] = ()) -> np.ndarray:
        """Жёсткий фильтр: тип, уже просмотренное, недавно показанное, сам эталонный тайтл."""
        mask = np.ones(len(self.T), dtype=bool)
        if params.types:
            mask &= np.isin(self.types, list(params.types))
        skip = set(exclude) | set(profile.watched)
        if params.reference_uid:
            skip.add(params.reference_uid)
        for uid in skip:
            if (i := self._row_by_uid.get(uid)) is not None:
                mask[i] = False
        return mask

    # --- выбор карточек
    def _pick(self, order: np.ndarray, mask: np.ndarray, n: int, taken: list[int], diverse: bool) -> list[int]:
        picked: list[int] = []
        mains = {self.main[i] for i in taken}
        franchises = {self.franchise[i] for i in taken}
        for i in order:
            if len(picked) >= n:
                break
            if not mask[i] or i in taken or i in picked:
                continue
            if self.franchise[i] in franchises:
                continue                       # две карточки одной франшизы — бесполезный выбор
            if diverse and self.main[i] in mains:
                continue
            picked.append(int(i))
            mains.add(self.main[i])
            franchises.add(self.franchise[i])
        return picked

    def select(
        self,
        profile: TasteProfile,
        params: SessionParams,
        stage: str,
        k: int,
        exclude: Iterable[str] = (),
    ) -> list[Card]:
        """Карточки для показа: стадию и k выбирает блок «Темп»."""
        if stage not in STAGES:
            raise ValueError(f"неизвестная стадия {stage!r}")
        f = self.factors(profile, params)
        mask = self.candidates(profile, params, exclude)
        best_order = np.argsort(-f["score"], kind="stable")
        if stage == "recommend":
            chosen = self._pick(best_order, mask, 1, [], diverse=False)
            return [self._card(i, "recommend", f) for i in chosen]
        if stage == "refine":
            chosen = self._pick(best_order, mask, k, [], diverse=True)
            if len(chosen) < k:   # не хватило разнообразных — добираем лучшими
                chosen += self._pick(best_order, mask, k - len(chosen), chosen, diverse=False)
            return [self._card(i, "best", f) for i in chosen]
        # explore: 1 лучшая + (k − 1) разведки
        best = self._pick(best_order, mask, 1, [], diverse=False)
        ex = self.explore_scores(profile, f)
        ex_order = np.argsort(-ex, kind="stable")
        scouts = self._pick(ex_order, mask, k - 1, best, diverse=True)
        cards = [self._card(i, "best", f, ex) for i in best] + [self._card(i, "explore", f, ex) for i in scouts]
        return cards

    def surprise(self, profile: TasteProfile, params: SessionParams, exclude: Iterable[str] = (),
                 rng: np.random.Generator | None = None) -> Card | None:
        """«Удиви меня»: случайный тайтл из лучших по разведке — то, о чём мы ещё мало знаем."""
        rng = rng or np.random.default_rng()
        f = self.factors(profile, params)
        mask = self.candidates(profile, params, exclude)
        ex = np.where(mask, self.explore_scores(profile, f), -1.0)
        pool = np.argsort(-ex, kind="stable")[: self.cfg["surprise_pool"]]
        pool = pool[ex[pool] > 0]
        if pool.size == 0:
            return None
        return self._card(int(rng.choice(pool)), "surprise", f, ex)

    def _card(self, i: int, role: str, f: dict[str, np.ndarray], ex: np.ndarray | None = None) -> Card:
        factors = {k: float(v[i]) for k, v in f.items()}
        if ex is not None:
            factors["explore"] = float(ex[i])
        return Card(i, str(self.uids[i]), role, factors)

    def best_score(self, profile: TasteProfile, params: SessionParams, exclude: Iterable[str] = ()) -> float:
        """Подходящесть лучшего кандидата — вход блока «Темп»."""
        f = self.factors(profile, params)
        mask = self.candidates(profile, params, exclude)
        return float(f["score"][mask].max()) if mask.any() else 0.0

    # --- объяснение
    def explain(self, i: int, profile: TasteProfile, params: SessionParams) -> Explanation:
        """Текст «почему это» из вкладов в score."""
        cat, r = self.catalog, self.cfg
        row = cat.df.iloc[i]
        f = self.factors(profile, params)
        t = self.T[i]
        like_eff = profile.like if params.target_features is None else np.maximum(profile.like, params.target_features)
        contrib = np.minimum(like_eff, t)       # вклад признака: и нравится (или просили), и есть в тайтле
        top = [j for j in np.argsort(-contrib) if contrib[j] >= r["explanation_min_contribution"]][:2]
        labels = [cat.feature_labels[cat.feature_names[j]] for j in top]

        pieces: list[str] = []
        # откуда признак: из профиля, из слов запроса или из эталонного тайтла — что сильнее
        words = params.word_features if params.word_features is not None else np.zeros_like(t)
        ref = self.T[self.row(params.reference_uid)] if params.reference_uid else np.zeros_like(t)
        groups: dict[str, list[str]] = {"profile": [], "words": [], "reference": []}
        for j, label in zip(top, labels):
            src = max((("profile", profile.like[j]), ("words", words[j]), ("reference", ref[j])), key=lambda kv: kv[1])[0]
            groups[src].append(label)
        if groups["reference"]:
            pieces.append(f"похоже на «{params.reference_title}»: {', '.join(groups['reference'])}")
        if groups["words"]:
            pieces.append(f"как и просили — {', '.join(groups['words'])}")
        if groups["profile"]:
            pieces.append(f"тебе по вкусу {', '.join(groups['profile'])}")

        mood_ok = params.mood and f["mood"][i] >= 0.7
        if mood_ok:
            pieces.append({
                "laugh": "хочется посмеяться — а это лёгкое и смешное",
                "thrill": "хочется понервничать — тут напряжённо",
                "think": "хочется подумать — тут есть над чем",
                "relax": "хочется расслабиться — смотрится спокойно",
            }[params.mood])

        duration = format_duration(row["duration_min"], int(row["episodes"]), row["episode_minutes"])
        time_ok = params.time_budget and f["time"][i] >= 0.9
        time_piece = f"идёт {duration}" + (f" — как раз {TIME_LABELS[params.time_budget]}" if time_ok else "")
        rating_piece = f"рейтинг {row['score'] * 10:.1f}" if row["score"] >= 0.8 else None

        tail = [p for p in (time_piece, rating_piece) if p]
        if pieces:
            text = ", ".join(pieces) + ", и " + ", ".join(tail) + "."
        else:
            # без родовых форм глаголов: пол пользователя неизвестен
            text = "О твоих вкусах пока мало известно, но " + ", ".join(tail) + "."
        text = text[0].upper() + text[1:]
        return Explanation(text, {
            "features": [cat.feature_names[j] for j in top],
            "feature_labels": labels,
            "contributions": {cat.feature_names[j]: round(float(contrib[j]), 4) for j in top},
            "mood_match": bool(mood_ok),
            "time_match": bool(time_ok),
            "duration": duration,
            "factors": {k: round(float(v[i]), 4) for k, v in f.items()},
        })


# ------------------------------------------------------------------ сессия подбора
@dataclass
class PaceDecision:
    stage: str
    k: int
    surprise: bool = False


def simple_pace(n_informative: int, best_score: float, both_missed_streak: int,
                after_rejection: bool = False) -> PaceDecision:
    """Временное чёткое правило темпа для консольного демо и как базовая линия в
    экспериментах. В интерфейсе стадию и k выбирает нечёткий блок «Темп» (этап 5)."""
    if after_rejection:
        return PaceDecision("refine", 3)      # по ТЗ: отказ от рекомендации → «уточнять»
    if both_missed_streak >= 2:
        return PaceDecision("explore", 4, surprise=True)
    if n_informative < 3:
        return PaceDecision("explore", 3)
    if n_informative < 6 and best_score < 0.55:
        return PaceDecision("refine", 3)
    return PaceDecision("recommend", 1)


class SelectionSession:
    """Состояние одного подбора: профиль, параметры, показанное, реакции."""

    def __init__(self, recommender: Recommender, profile: TasteProfile, params: SessionParams) -> None:
        self.rec = recommender
        self.profile = profile
        self.params = params
        self.shown: list[str] = []            # все показанные uid по порядку
        self.rejected: set[str] = set()       # отвергнутые рекомендации — больше не показывать
        self.current: list[Card] = []
        self.both_missed_streak = 0
        self.steps = 0
        self.accepted: str | None = None
        self.after_rejection = False          # последний шаг — отказ от рекомендации

    @property
    def catalog(self) -> Catalog:
        return self.rec.catalog

    def _exclude(self) -> set[str]:
        window = load_config()["recommender"]["recent_shown_window"]
        return set(self.shown[-window:]) | self.rejected

    def best_score(self) -> float:
        return self.rec.best_score(self.profile, self.params, self._exclude())

    def next_cards(self, stage: str, k: int) -> list[Card]:
        self.after_rejection = False
        self.current = self.rec.select(self.profile, self.params, stage, k, self._exclude())
        self.shown.extend(c.uid for c in self.current)
        self.steps += 1
        return self.current

    def surprise(self, rng: np.random.Generator | None = None) -> list[Card]:
        card = self.rec.surprise(self.profile, self.params, self._exclude(), rng)
        self.current = [card] if card else []
        self.shown.extend(c.uid for c in self.current)
        self.steps += 1
        return self.current

    def _vec(self, uid: str) -> np.ndarray:
        return self.rec.T[self.rec.row(uid)]

    def choose(self, uid: str) -> None:
        a = self._vec(uid)
        others = [self._vec(c.uid) for c in self.current if c.uid != uid]
        eta = self.profile.eta
        self.profile.chose(a, others)
        if self.params.mood_target is not None:
            # цель настроения смещается к настроению выбранного: цель += η·(настроение(A) − цель)
            self.params.mood_target = self.params.mood_target + eta * (self.rec.mood[self.rec.row(uid)] - self.params.mood_target)
        self.both_missed_streak = 0

    def both_missed(self) -> None:
        self.profile.both_missed([self._vec(c.uid) for c in self.current])
        self.both_missed_streak += 1

    def watched(self, uid: str, liked: bool) -> None:
        self.profile.watched_title(uid, self._vec(uid), liked)

    def reject_recommendation(self, uid: str) -> None:
        self.profile.rejected_recommendation(self._vec(uid))
        self.rejected.add(uid)
        self.after_rejection = True

    def accept(self, uid: str) -> None:
        self.accepted = uid

    def explain(self, uid: str) -> Explanation:
        return self.rec.explain(self.rec.row(uid), self.profile, self.params)
