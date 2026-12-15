"""Нечёткие блоки интерфейса: полнота баз правил, граничные случаи, сглаживание."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from core.behavior import BehaviorStats
from core.config import load_config
from core.ui_controller import VOICE_MODES, UIController, load_block

BLOCKS = ("input", "output", "pace", "layout")


@pytest.fixture(scope="module")
def ui() -> UIController:
    return UIController()


def stats(pref: str = "unknown", asr: bool = True, **kw) -> BehaviorStats:
    s = BehaviorStats.initial(pref, asr)
    for k, v in kw.items():
        setattr(s, k, v)
    return s


# ------------------------------------------------------------------ структура
@pytest.mark.parametrize("name", BLOCKS)
def test_block_shape(name):
    b = load_block(name)
    assert 3 <= len(b.inputs) <= 5
    lo, hi = (12, 20) if name != "layout" else (8, 20)
    assert lo <= len(b.rules) <= hi, f"{name}: {len(b.rules)} правил"
    for v in b.inputs.values():
        assert len(v.terms) == (4 if v.period else 3), v.name
    ids = [r.id for r in b.rules]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize("name", BLOCKS)
def test_every_term_used(name):
    """Каждый терм каждой переменной хоть раз встречается в правилах."""
    b = load_block(name)
    used = {(c.var, c.term) for r in b.rules for c in r.consequents}

    def walk(node):
        if hasattr(node, "term"):
            used.add((node.var, node.term))
        for attr in ("child", "children"):
            sub = getattr(node, attr, None)
            for n in (sub if isinstance(sub, (list, tuple)) else [sub] if sub is not None else []):
                walk(n)

    for r in b.rules:
        walk(r.antecedent)
    for vars_ in (b.inputs, b.outputs):
        for v in vars_.values():
            for t in v.terms:
                assert (v.name, t) in used, f"{name}: терм {v.name}.{t} не используется"


@pytest.mark.parametrize("name", BLOCKS)
def test_rule_base_complete(name):
    """Полнота: при любых входах (сетка 5 точек на вход) для каждого выхода срабатывает правило силой ≥ 0.2."""
    for out, (worst, point) in load_block(name).coverage_by_output(5).items():
        assert worst >= 0.2, f"{name}.{out}: дыра в {point} (сила {worst:.2f})"


@pytest.mark.parametrize("name", BLOCKS)
def test_outputs_in_range_on_corners(name):
    """На всех углах пространства входов выходы в пределах шкалы и без значений по умолчанию."""
    b = load_block(name)
    corners = {n: v.universe for n, v in b.inputs.items()}
    for combo in itertools.product(*corners.values()):
        r = b.infer(dict(zip(corners, combo)))
        for o, res in r.outputs.items():
            lo, hi = b.outputs[o].universe
            assert lo <= res.value <= hi
            assert not res.fallback, f"{name}.{o}: нет сработавших правил в {combo}"


def test_inputs_out_of_scale_are_clipped(ui):
    r = load_block("input").infer({"voice_share": 5, "text_share": -1, "noise": 200, "hour": 49, "asr": 2})
    assert r.inputs["noise"] == 90 and r.inputs["hour"] == pytest.approx(1)


# ------------------------------------------------------------------ «Ввод»
def test_input_voice_user_quiet_evening(ui):
    d = ui.decide_input(stats("voice", noise_db=35), hour=20)
    assert d.mode == "voice_main" and not d.search_on_top


def test_input_noise_kills_voice(ui):
    d = ui.decide_input(stats("voice", noise_db=80), hour=14)
    assert d.mode == "no_voice" and d.search_on_top


def test_input_bad_asr_lowers_voice(ui):
    good = ui.decide_input(stats("voice", asr_success=0.95), hour=20).voice
    bad = ui.decide_input(stats("voice", asr_success=0.2), hour=20).voice
    assert bad < good


def test_input_text_user_gets_search_bar(ui):
    d = ui.decide_input(stats("text"), hour=14)
    assert d.mode == "no_voice" and d.search_on_top and d.search > 0.7


def test_input_no_speech_api(ui):
    d = ui.decide_input(stats("voice", asr=False), hour=20)
    assert d.mode == "no_voice" and d.forced and d.result is not None


def test_input_monotone_in_voice_share(ui):
    vals = [ui.decide_input(stats(voice_share=v, text_share=1 - v, noise_db=40), hour=14).voice
            for v in np.linspace(0, 1, 11)]
    assert vals[-1] > vals[0] + 0.4
    assert all(b >= a - 0.08 for a, b in zip(vals, vals[1:])), vals


def test_input_night_is_cyclic(ui):
    """Полночь и 23:30 — одна «ночь»: решения рядом."""
    s = stats(voice_share=0.1, text_share=0.3)
    a, b = ui.decide_input(s, hour=23.5), ui.decide_input(s, hour=0.5)
    assert a.voice == pytest.approx(b.voice, abs=0.05)
    assert a.result.memberships["hour"]["night"] == 1.0


def test_input_modes_cover_thresholds(ui):
    assert set(VOICE_MODES) == {"no_voice", "cards_mic", "voice_main"}
    modes = {ui.decide_input(stats(voice_share=v, text_share=1 - v, noise_db=35), hour=20).mode
             for v in np.linspace(0, 1, 21)}
    assert modes == set(VOICE_MODES)


# ------------------------------------------------------------------ «Вывод»
def test_output_reader_gets_full_text(ui):
    d = ui.decide_output(stats(details_rate=0.7, dwell_s=20), 0.5)
    assert d.detail_level == "full" and d.lines is None


def test_output_fast_scroller_gets_one_line(ui):
    d = ui.decide_output(stats(dwell_s=2), 0.5)
    assert d.detail_level == "short" and d.lines == 1


def test_output_voice_session_speaks(ui):
    d = ui.decide_output(stats(voice_share=0.85), 0.5)
    assert d.speak_on and d.detail_level == "short"
    assert not ui.decide_output(stats(voice_share=0.05), 0.5).speak_on


def test_output_autotrailer(ui):
    assert ui.decide_output(stats(trailer_rate=0.7, dwell_s=20), 0.8).autotrailer_on
    assert not ui.decide_output(stats(trailer_rate=0.7, dwell_s=20), 0.8, has_trailer=False).autotrailer_on
    assert not ui.decide_output(stats(), 0.8).autotrailer_on


# ------------------------------------------------------------------ «Темп»
def test_pace_start_explores(ui):
    d = ui.decide_pace(0, 0.0, 10, 0, 0.6)
    assert d.stage == "explore" and 2 <= d.k <= 4


def test_pace_settled_profile_recommends(ui):
    d = ui.decide_pace(10, 0.003, 10, 0, 0.75)
    assert d.stage == "recommend" and d.k == 1


def test_pace_volatile_profile_keeps_exploring(ui):
    assert ui.decide_pace(5, 0.035, 10, 0, 0.6).stage == "explore"


def test_pace_misses_trigger_surprise(ui):
    assert not ui.decide_pace(3, 0.01, 10, 0, 0.5).show_surprise
    assert ui.decide_pace(3, 0.01, 10, 3, 0.5).show_surprise


def test_pace_rejection_forces_refine(ui):
    d = ui.decide_pace(10, 0.003, 10, 0, 0.75, after_rejection=True)
    assert d.stage == "refine" and d.forced and d.k >= 2


def test_pace_slow_user_gets_fewer_cards(ui):
    fast, slow = ui.decide_pace(0, 0, 4, 0, 0.5), ui.decide_pace(0, 0, 30, 0, 0.5)
    assert fast.k > slow.k


def test_pace_speed_scale(ui):
    assert ui.speed(1) == 1 and ui.speed(100) == 0 and 0 < ui.speed(15) < 1


# ------------------------------------------------------------------ «Раскладка»
def test_layout_start_shows_everything(ui):
    assert all(ui.decide_layout(stats()).visible.values())


def test_layout_hides_unused_buttons(ui):
    s = stats()
    for step in range(12):
        s.end_step(8, 3, buttons_used=["details"] if step % 2 == 0 else [])
    vis = ui.decide_layout(s).visible
    assert vis["details"] and vis["both_missed"]       # пользуются / очень важная
    assert not vis["repeat"] and not vis["back"]


def test_layout_button_returns_after_use(ui):
    s = stats()
    for _ in range(12):
        s.end_step(8, 3)
    assert not ui.decide_layout(s).visible["repeat"]
    s.end_step(8, 3, buttons_used=["repeat"])
    assert ui.decide_layout(s).visible["repeat"]


# ------------------------------------------------------------------ поведение
def test_smoothing_formula():
    a = load_config()["behavior"]["smoothing"]
    s = stats("text")
    v0 = s.voice_share
    s.record_action("voice")
    assert s.voice_share == pytest.approx((1 - a) * v0 + a)


def test_smoothing_converges():
    s = stats("text")
    for _ in range(40):
        s.record_action("voice")
    assert s.voice_share > 0.99 and s.text_share < 0.01


def test_noise_dbfs():
    s = stats()
    for _ in range(50):
        s.record_noise_dbfs(-30)
    assert s.noise_db == pytest.approx(70, abs=0.1)


def test_behavior_roundtrip():
    s = stats("voice")
    s.end_step(5, 2, details_opened=True, buttons_used=["details"])
    s2 = BehaviorStats.from_dict(s.to_dict())
    assert s2.to_dict() == s.to_dict()


def test_decisions_serializable(ui):
    import json
    s = stats("voice")
    json.dumps(ui.decide_input(s, 20).to_dict())
    json.dumps(ui.decide_output(s, 0.5).to_dict())
    json.dumps(ui.decide_pace(3, 0.01, 10, 1, 0.5).to_dict())
    json.dumps(ui.decide_layout(s).to_dict())
