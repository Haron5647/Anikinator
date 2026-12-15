"""Поиск по названию и разбор свободных запросов."""
import pytest

from core.catalog import catalog_dir, load_catalog
from core.nlu import parse_query
from core.search import TitleIndex, normalize_title, transliterate


@pytest.fixture(scope="module")
def index() -> TitleIndex:
    return TitleIndex(load_catalog(catalog_dir(prefer_full=False)))


def test_normalize_title() -> None:
    assert normalize_title("«Унесённые  призраками»!") == "унесенные призраками"
    assert transliterate("шрек") == "shrek"


@pytest.mark.parametrize("query, expected", [
    ("Унесенные призраками", "Унесённые призраками"),
    ("унесённые призраки", "Унесённые призраками"),          # неточная форма
    ("spirited away", "Унесённые призраками"),              # английское название
    ("тетрадь смерти", "Тетрадь смерти"),
    ("шрек", "Шрек"),                                       # русское из Wikidata
    ("Гравити фолз", "Гравити Фолз"),
    ("Rick and Morty", "Рик и Морти"),
    ("интерстелар", "Интерстеллар"),                         # опечатка
])
def test_title_search(index: TitleIndex, query: str, expected: str) -> None:
    m = index.best(query)
    assert m is not None and m.title == expected


def test_no_false_short_matches(index: TitleIndex) -> None:
    titles = [m.title for m in index.search("spirited away", limit=3)]
    assert "It" not in titles and "Ted" not in titles


def test_garbage_query_finds_nothing(index: TitleIndex) -> None:
    assert index.best("ыфвапролдж") is None


def test_parse_full_query(index: TitleIndex) -> None:
    q = parse_query("хочу смешное аниме на вечер", index)
    assert q.types == {"anime"} and q.mood == "laugh" and q.time_budget == "evening"
    assert "comedy" in q.features


def test_parse_reference_shorter(index: TitleIndex) -> None:
    q = parse_query("что-то как «Унесённые призраками», но короче", index)
    assert q.reference is not None and q.reference.title == "Унесённые призраками"
    assert q.comparative == "shorter"


def test_parse_reference_without_quotes(index: TitleIndex) -> None:
    q = parse_query("что-нибудь похожее на Гравити Фолз только длиннее", index)
    assert q.reference is not None and q.reference.title == "Гравити Фолз"
    assert q.comparative == "longer"


@pytest.mark.parametrize("text, types, mood, feats", [
    ("страшный фильм про зомби", {"movie"}, "thrill", {"horror", "monsters"}),
    ("мультик для детей про животных, расслабиться", {"cartoon"}, "relax", {"kids", "talking_animals"}),
    ("сериал надолго, фантастика про космос", {"series"}, None, {"space", "scifi"}),
    ("что угодно", set(), None, set()),
])
def test_parse_slots(text, types, mood, feats) -> None:
    q = parse_query(text)
    assert q.types == types and q.mood == mood and set(q.features) == feats
