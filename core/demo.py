"""Консольное демо подбора.

Интерактивно:
  python -m core.demo
  python -m core.demo --sample            # на маленьком каталоге

Автоматически, со «скрытым вкусом» (показывает, как подбор сходится):
  python -m core.demo --auto "Тетрадь смерти" --query "хочу аниме понервничать"

Стадию и число карточек здесь выбирает временное чёткое правило simple_pace;
в веб-интерфейсе это делает нечёткий блок «Темп».
"""
from __future__ import annotations

import argparse
import sys
import textwrap

import numpy as np

from core.catalog import Catalog, catalog_dir, load_catalog
from core.nlu import parse_query
from core.profile import TasteProfile
from core.recommender import (
    MOOD_LABELS, STAGE_LABELS, TIME_LABELS, TYPE_LABELS, Card, Recommender, SelectionSession, SessionParams,
    format_duration, simple_pace,
)
from core.search import TitleIndex

HELP = ("Команды: номер карточки — выбрать; 0 — оба мимо; с2+ / с2- — смотрел(а) №2, понравилось / нет;\n"
        "         п2 — подробнее о №2; у — удиви меня; выход")


def _setup_console() -> None:
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):
            pass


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
          f" · time {f['time']:.2f} · quality {f['quality']:.2f}")


def show_profile(cat: Catalog, p: TasteProfile, k: int = 4) -> None:
    def top(v: np.ndarray) -> str:
        idx = [i for i in np.argsort(-v)[:k] if v[i] > 0.01]
        return ", ".join(f"{cat.feature_labels[cat.feature_names[i]]} {v[i]:.2f}" for i in idx) or "—"
    print(f"  Like: {top(p.like)}\n  Dislike: {top(p.dislike)}\n  η = {p.eta:.3f}, реакций {p.n_informative}, "
          f"изменчивость {p.volatility:.4f}")


def ask_params(cat: Catalog, index: TitleIndex, query: str | None) -> SessionParams:
    if query is None:
        print("Что сегодня? Например: «смешное аниме на вечер», «как Унесённые призраками, но короче».")
        query = input("> ").strip()
    intent = parse_query(query, index)
    print("Понял:", ", ".join(intent.understood) or "ничего конкретного — подберу из всего")
    return SessionParams.from_intent(cat, intent)


def questionnaire(cat: Catalog, index: TitleIndex, profile: TasteProfile) -> None:
    print("Короткая анкета (Enter — пропустить).")
    liked = parse_query(input("Любимые жанры и темы: ")).features
    disliked = parse_query(input("Что точно не нравится: ")).features
    favorites = []
    for name in input("До трёх любимых тайтлов через «;»: ").split(";")[:3]:
        if name.strip() and (m := index.best(name)):
            print(f"  нашёл: {m.title}")
            favorites.append(cat.features[m.index])
    profile.init_questionnaire(
        [cat.feature_names.index(f) for f in liked],
        [cat.feature_names.index(f) for f in disliked],
        favorites,
    )


def interactive(cat: Catalog, rec: Recommender, query: str | None) -> None:
    index = TitleIndex(cat)
    profile = TasteProfile(len(cat.feature_names))
    questionnaire(cat, index, profile)
    session = SelectionSession(rec, profile, ask_params(cat, index, query))
    print(HELP)
    while True:
        pace = simple_pace(profile.n_informative, session.best_score(), session.both_missed_streak,
                           session.after_rejection)
        print(f"\n— шаг {session.steps + 1}: стадия «{STAGE_LABELS[pace.stage]}», карточек {pace.k}")
        cards = session.next_cards(pace.stage, pace.k)
        if not cards:
            print("Подходящих тайтлов не осталось. Попробуй другие параметры.")
            return
        if pace.stage == "recommend":
            show_card(cat, cards[0], full=True)
            print("Почему:", session.explain(cards[0].uid).text)
            if input("Беру? (да/нет) > ").strip().lower().startswith("д"):
                session.accept(cards[0].uid)
                print("Приятного просмотра!")
                return
            session.reject_recommendation(cards[0].uid)
            show_profile(cat, profile)
            continue
        for n, c in enumerate(cards, 1):
            show_card(cat, c, n)
        while True:
            cmd = input("> ").strip().lower()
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
                show_card(cat, cards[int(cmd[1:]) - 1], int(cmd[1:]), full=True)
                continue
            if cmd in {"у", "удиви", "удиви меня"}:
                for c in session.surprise():
                    show_card(cat, c, 1)
                    cards = [c]
                continue
            print(HELP)
        show_profile(cat, profile)


def auto(cat: Catalog, rec: Recommender, taste_title: str, query: str, seed: int, max_steps: int) -> None:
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
    print(f"Скрытый вкус: «{m.title}»; запрос: «{query}»\n")
    for step in range(1, max_steps + 1):
        pace = simple_pace(profile.n_informative, session.best_score(), session.both_missed_streak,
                           session.after_rejection)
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
    args = parser.parse_args()

    cat = load_catalog(catalog_dir(prefer_full=not args.sample))
    rec = Recommender(cat)
    print(f"Каталог: {len(cat)} тайтлов ({cat.origin}). Настроения: {', '.join(MOOD_LABELS.values())}; "
          f"время: {', '.join(TIME_LABELS.values())}.")
    if args.auto:
        auto(cat, rec, args.auto, args.query or "", args.seed, args.steps)
    else:
        interactive(cat, rec, args.query)


if __name__ == "__main__":
    main()
