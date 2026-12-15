"""Консольное демо подбора.

Интерактивно:
  python -m core.demo
  python -m core.demo --sample            # на маленьком каталоге

Автоматически, со «скрытым вкусом» (показывает, как подбор сходится):
  python -m core.demo --auto "Тетрадь смерти" --query "хочу аниме понервничать"

Стадию и число карточек выбирает нечёткий блок «Темп» (rules/pace.txt);
с --simple-pace — чёткое правило simple_pace для сравнения.
"""
from __future__ import annotations

import argparse
import sys
import textwrap
import time

import numpy as np

from core.catalog import Catalog, catalog_dir, load_catalog
from core.nlu import parse_query
from core.profile import TasteProfile
from core.recommender import (
    MOOD_LABELS, STAGE_LABELS, TIME_LABELS, TYPE_LABELS, Card, Recommender, SelectionSession, SessionParams,
    format_duration, simple_pace,
)
from core.search import TitleIndex
from core.behavior import BehaviorStats
from core.ui_controller import UIController

HELP = ("Команды: номер карточки — выбрать; 0 — оба мимо; с2+ / с2- — смотрел(а) №2, понравилось / нет;\n"
        "         п2 — подробнее о №2; у — удиви меня; выход")


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


def ask(prompt: str = "") -> str:
    """input(), но конец ввода (Ctrl+Z / Ctrl+D, закончился pipe) = «выход»."""
    try:
        return input(prompt)
    except EOFError:
        print()
        raise SystemExit(0)


def next_pace(session: SelectionSession, stats: BehaviorStats, ui: UIController | None, verbose: bool = False):
    """Стадия и k: нечёткий блок «Темп» (или чёткое simple_pace, если ui = None)."""
    if ui is None:
        return simple_pace(session.profile.n_informative, session.best_score(), session.both_missed_streak,
                           session.after_rejection)
    d = ui.decide_pace(session.profile.n_informative, session.profile.volatility, stats.decision_s,
                       session.both_missed_streak, session.best_score(), session.after_rejection)
    if verbose:
        fired = ", ".join(f"{a.rule.id} {a.strength:.2f}" for a in d.result.fired()[:3])
        print(f"  «Темп»: стадия {d.stage_value:.2f}, карточек {d.cards_value:.2f}, удиви {d.surprise:.2f}"
              f" ← {fired}" + (f" [{d.forced}]" if d.forced else ""))
    return d


def show_card(cat: Catalog, card: Card, n: int | None = None, full: bool = False) -> None:
    r = cat.df.iloc[card.index]
    head = f"[{n}] " if n is not None else ""
    year = f", {r['year']}" if r["year"] is not None and str(r["year"]) != "<NA>" else ""
    genres = ", ".join(cat.feature_labels[g] for g in r["top_features"])
    role = {"explore": "  (разведка)", "surprise": "  (сюрприз)"}.get(card.role, "")
    print(f"{head}{r['title']} — {TYPE_LABELS[r['type']]}{year}{role}")
    print(f"    {format_duration(r['duration_min'], int(r['episodes']), r['episode_minutes'])} · {genres} · ★ {r['score'] * 10:.1f}")
    text = r["desc_full"] if full else r["desc_short"]
    print(textwrap.indent(textwrap.fill(text, 96), "    "))
    f = card.factors
    print(f"    score {f['score']:.3f} = like {f['like']:.2f} · (1−dis {f['dis']:.2f}) · mood {f['mood']:.2f}"
          f" · time {f['time']:.2f} · kind {f['kind']:.2f} · quality {f['quality']:.2f}")


def show_profile(cat: Catalog, p: TasteProfile, k: int = 4) -> None:
    def top(v: np.ndarray) -> str:
        idx = [i for i in np.argsort(-v)[:k] if v[i] > 0.01]
        return ", ".join(f"{cat.feature_labels[cat.feature_names[i]]} {v[i]:.2f}" for i in idx) or "—"
    print(f"  Like: {top(p.like)}\n  Dislike: {top(p.dislike)}\n  η = {p.eta:.3f}, реакций {p.n_informative}, "
          f"изменчивость {p.volatility:.4f}")


def ask_params(cat: Catalog, index: TitleIndex, query: str | None) -> SessionParams:
    if query is None:
        print("Что сегодня? Например: «смешное аниме на вечер», «как Унесённые призраками, но короче».")
        query = ask("> ").strip()
    intent = parse_query(query, index)
    print("Понял:", ", ".join(intent.understood) or "ничего конкретного — подберу из всего")
    return SessionParams.from_intent(cat, intent)


def questionnaire(cat: Catalog, index: TitleIndex, profile: TasteProfile) -> None:
    print("Короткая анкета (Enter — пропустить).")
    liked = parse_query(ask("Любимые жанры и темы: ")).features
    disliked = parse_query(ask("Что точно не нравится: ")).features
    favorites = []
    for name in ask("До трёх любимых тайтлов через «;»: ").split(";")[:3]:
        if name.strip() and (m := index.best(name)):
            print(f"  нашёл: {m.title}")
            favorites.append(cat.features[m.index])
    profile.init_questionnaire(
        [cat.feature_names.index(f) for f in liked],
        [cat.feature_names.index(f) for f in disliked],
        favorites,
    )


def interactive(cat: Catalog, rec: Recommender, query: str | None, ui: UIController | None) -> None:
    index = TitleIndex(cat)
    profile = TasteProfile(len(cat.feature_names))
    stats = BehaviorStats.initial("text", asr_available=False)
    questionnaire(cat, index, profile)
    session = SelectionSession(rec, profile, ask_params(cat, index, query))
    print(HELP)
    while True:
        pace = next_pace(session, stats, ui, verbose=True)
        print(f"\n— шаг {session.steps + 1}: стадия «{STAGE_LABELS[pace.stage]}», карточек {pace.k}")
        cards = session.next_cards(pace.stage, pace.k)
        if not cards:
            print("Подходящих тайтлов не осталось. Попробуй другие параметры.")
            return
        if pace.stage == "recommend":
            show_card(cat, cards[0], full=True)
            print("Почему:", session.explain(cards[0].uid).text)
            if ask("Беру? (да/нет) > ").strip().lower().startswith("д"):
                session.accept(cards[0].uid)
                print("Приятного просмотра!")
                return
            session.reject_recommendation(cards[0].uid)
            show_profile(cat, profile)
            continue
        for n, c in enumerate(cards, 1):
            show_card(cat, c, n)
        started, details = time.monotonic(), False
        while True:
            cmd = ask("> ").strip().lower()
            if cmd in {"выход", "q", "exit"}:
                return
            if cmd.isdigit() and 1 <= int(cmd) <= len(cards):
                session.choose(cards[int(cmd) - 1].uid)
                break
            if cmd in {"0", "мимо", "оба мимо"}:
                session.both_missed()
                break
            if cmd.startswith("с") and cmd[1:-1].isdigit() and cmd[-1] in "+-":
                n = int(cmd[1:-1])
                if 1 <= n <= len(cards):
                    session.watched(cards[n - 1].uid, liked=cmd[-1] == "+")
                    print("  отмечено, этот тайтл больше не покажу")
                    continue
            if cmd.startswith("п") and cmd[1:].isdigit() and 1 <= int(cmd[1:]) <= len(cards):
                details = True
                show_card(cat, cards[int(cmd[1:]) - 1], int(cmd[1:]), full=True)
                continue
            if cmd in {"у", "удиви", "удиви меня"}:
                for c in session.surprise():
                    show_card(cat, c, 1)
                    cards = [c]
                continue
            print(HELP)
        stats.end_step(time.monotonic() - started, len(cards), details_opened=details)
        show_profile(cat, profile)


def auto(cat: Catalog, rec: Recommender, taste_title: str, query: str, seed: int, max_steps: int,
         ui: UIController | None) -> None:
    """Скрытый вкус = признаки тайтла taste_title; выбирает карточку с наибольшим сходством."""
    index = TitleIndex(cat)
    m = index.best(taste_title)
    if not m:
        raise SystemExit(f"Не нашёл «{taste_title}»")
    hidden = cat.features[m.index].astype(float)
    rng = np.random.default_rng(seed)
    sim = lambda i: float(np.minimum(hidden, rec.T[i]).sum() / max(np.maximum(hidden, rec.T[i]).sum(), 1e-9))  # noqa: E731

    profile = TasteProfile(len(cat.feature_names))
    params = SessionParams.from_intent(cat, parse_query(query, index))
    session = SelectionSession(rec, profile, params)
    session.rejected.add(m.uid)       # сам эталон не рекомендуем
    stats = BehaviorStats.initial("buttons")
    print(f"Скрытый вкус: «{m.title}»; запрос: «{query}»; темп: {'нечёткий' if ui else 'чёткий'}\n")
    for step in range(1, max_steps + 1):
        pace = next_pace(session, stats, ui)
        cards = session.next_cards(pace.stage, pace.k)
        if not cards:
            print("Кандидаты закончились.")
            return
        if pace.stage == "recommend":
            c = cards[0]
            s = sim(c.index)
            print(f"{step:2}. РЕКОМЕНДАЦИЯ: {cat.df.at[c.index, 'title']} (сходство со вкусом {s:.2f})")
            print("    ", session.explain(c.uid).text)
            if s >= 0.5:
                print(f"\nПринято за {step} шаг(ов).")
                return
            session.reject_recommendation(c.uid)
            continue
        sims = [sim(c.index) + rng.normal(0, 0.05) for c in cards]
        stats.end_step(float(rng.uniform(3, 6)) * len(cards), len(cards))   # ~3–6 с на карточку
        names = ", ".join(f"{cat.df.at[c.index, 'title']} ({s:.2f})" for c, s in zip(cards, sims))
        if max(sims) < 0.15:
            session.both_missed()
            print(f"{step:2}. [{STAGE_LABELS[pace.stage]}] оба мимо: {names}")
        else:
            best = cards[int(np.argmax(sims))]
            session.choose(best.uid)
            print(f"{step:2}. [{STAGE_LABELS[pace.stage]}] выбран «{cat.df.at[best.index, 'title']}» из: {names}")
    print("\nЛимит шагов исчерпан.")


def main() -> None:
    _setup_console()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="маленький каталог из репозитория")
    parser.add_argument("--query", help="запрос «Что сегодня?» (иначе спросит)")
    parser.add_argument("--auto", metavar="ТАЙТЛ", help="симуляция: скрытый вкус как у этого тайтла")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=15)
    parser.add_argument("--simple-pace", action="store_true", help="чёткое правило темпа вместо блока «Темп»")
    args = parser.parse_args()

    cat = load_catalog(catalog_dir(prefer_full=not args.sample))
    rec = Recommender(cat)
    print(f"Каталог: {len(cat)} тайтлов ({cat.origin}). Настроения: {', '.join(MOOD_LABELS.values())}; "
          f"время: {', '.join(TIME_LABELS.values())}.")
    ui = None if args.simple_pace else UIController()
    if args.auto:
        auto(cat, rec, args.auto, args.query or "", args.seed, args.steps, ui)
    else:
        interactive(cat, rec, args.query, ui)


if __name__ == "__main__":
    main()
