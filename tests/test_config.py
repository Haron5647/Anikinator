"""Проверки config.yaml: всё на месте и числа согласованы."""
from core.config import ROOT, load_config


def test_config_loads_main_sections() -> None:
    cfg = load_config()
    for section in ["paths", "sources", "catalog", "recommender", "time_budget", "moods", "ui", "session"]:
        assert section in cfg, f"нет секции {section}"


def test_get_path_and_default() -> None:
    cfg = load_config()
    assert cfg.get_path("sources.shikimori.url").startswith("https://shikimori.io")
    assert cfg.get_path("нет.такого.ключа", 42) == 42


def test_paths_are_inside_project() -> None:
    cfg = load_config()
    assert cfg.path("sample_dir").is_relative_to(ROOT)


def test_time_budget_trapezoids_are_ordered() -> None:
    for name, (a, b, c, d) in load_config()["time_budget"].items():
        assert a <= b <= c <= d, f"трапеция {name} не упорядочена"


def test_moods_in_unit_square() -> None:
    for name, point in load_config()["moods"].items():
        assert len(point) == 2 and all(0.0 <= v <= 1.0 for v in point), name


def test_thresholds_increase() -> None:
    ui = load_config()["ui"]
    for key in ["stage_thresholds", "voice_mode_thresholds"]:
        lo, hi = ui[key]
        assert 0.0 < lo < hi < 1.0, key
    assert ui["cards_min"] <= ui["cards_max"]


def test_session_storage_is_ephemeral_by_default() -> None:
    """По решению заказчика данные живут только пока идёт сессия."""
    session = load_config()["session"]
    assert session["storage"] == "memory"
    assert session["anonymous_log"] is False
