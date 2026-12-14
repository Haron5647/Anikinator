"""Парсер правил и вычисление условий."""
import pytest

from fuzzy.rules import And, Condition, Not, Or, RuleSyntaxError, format_rules, parse_rule, parse_rules
from fuzzy.variable import variable_from_dict


def _var(name: str, label: str, terms: dict[str, str], aliases: list[str] | None = None) -> object:
    shapes = [["trap", 0, 0, 0.2, 0.5], ["tri", 0.2, 0.5, 0.8], ["trap", 0.5, 0.8, 1, 1]]
    return variable_from_dict(
        {
            "name": name, "label": label, "range": [0, 1], "aliases": aliases or [],
            "terms": {t: {"label": lab, "mf": shapes[i]} for i, (t, lab) in enumerate(terms.items())},
        }
    )


LMH = {"low": "низкий", "mid": "средний", "high": "высокий"}
NOISE = _var("noise", "шум", LMH)
SHARE = _var("voice_share", "доля голоса", {"low": "низкая", "mid": "средняя", "high": "высокая"})
ASR = _var("asr", "распознавание", {"bad": "плохое", "ok": "среднее", "good": "хорошее"})
VOICE = _var("voice", "голос", LMH)
SEARCH = _var("search", "поиск", LMH)
INS, OUTS = [NOISE, SHARE, ASR], [VOICE, SEARCH]


def parse(text: str):
    return parse_rule(text, INS, OUTS)


def test_simple_rule() -> None:
    r = parse("ЕСЛИ шум высокий ТО голос низкий")
    assert r.antecedent == Condition("noise", "high")
    assert [(c.var, c.term) for c in r.consequents] == [("voice", "low")]
    assert r.weight == 1.0


def test_multiword_variable_and_gender_forms() -> None:
    r = parse("ЕСЛИ доля голоса высокая И шум низкий ТО голос высокий")
    assert r.antecedent == And([Condition("voice_share", "high"), Condition("noise", "low")])


def test_optional_est_keyword() -> None:
    assert parse("ЕСЛИ шум ЕСТЬ высокий ТО голос ЕСТЬ низкий").antecedent == Condition("noise", "high")


def test_precedence_not_and_or() -> None:
    r = parse("ЕСЛИ шум высокий ИЛИ распознавание плохое И НЕ доля голоса низкая ТО голос низкий")
    assert r.antecedent == Or([
        Condition("noise", "high"),
        And([Condition("asr", "bad"), Not(Condition("voice_share", "low"))]),
    ])


def test_parentheses() -> None:
    r = parse("ЕСЛИ (шум высокий ИЛИ распознавание плохое) И доля голоса низкая ТО голос низкий")
    assert isinstance(r.antecedent, And) and isinstance(r.antecedent.children[0], Or)


def test_inline_not_and_hedges() -> None:
    r = parse("ЕСЛИ шум НЕ очень высокий ТО голос слегка высокий")
    assert r.antecedent == Condition("noise", "high", ("очень",), negated=True)
    assert r.consequents[0].hedges == ("слегка",)


def test_several_consequents_weight_and_id() -> None:
    r = parse("П7: ЕСЛИ шум низкий ТО голос высокий И поиск низкий [вес 0,8]")
    assert r.id == "П7" and r.weight == pytest.approx(0.8)
    assert [(c.var, c.term) for c in r.consequents] == [("voice", "high"), ("search", "low")]


def test_evaluation_min_max_not() -> None:
    mu = {
        "noise": {"low": 0.0, "mid": 0.3, "high": 0.7},
        "voice_share": {"low": 0.4, "mid": 0.6, "high": 0.0},
        "asr": {"bad": 0.2, "ok": 0.8, "good": 0.0},
    }
    # max(0.7, min(0.2, 1 − 0.4)) = 0.7
    assert parse("ЕСЛИ шум высокий ИЛИ распознавание плохое И НЕ доля голоса низкая ТО голос низкий").strength(mu) == pytest.approx(0.7)
    # min(0.3, 0.6) = 0.3, вес 0.5 → 0.15
    assert parse("ЕСЛИ шум средний И доля голоса средняя ТО голос средний [вес 0.5]").strength(mu) == pytest.approx(0.15)
    # очень: 0.7² = 0.49
    assert parse("ЕСЛИ шум очень высокий ТО голос низкий").strength(mu) == pytest.approx(0.49)


@pytest.mark.parametrize(
    "bad, fragment",
    [
        ("ЕСЛИ громкость высокая ТО голос низкий", "не понял условие"),
        ("ЕСЛИ шум высокий голос низкий", "не понял условие"),
        ("ЕСЛИ шум высокий", "ожидалось «ТО»"),
        ("ЕСЛИ шум высокий ТО голос НЕ низкий", "не понял"),
        ("ЕСЛИ (шум высокий ТО голос низкий", r"ожидалось «\)»"),
        ("ЕСЛИ шум высокий ТО голос низкий [вес 2]", "вес"),
        ("ЕСЛИ ТО голос низкий", "пустое условие"),
    ],
)
def test_syntax_errors_are_readable(bad: str, fragment: str) -> None:
    with pytest.raises(RuleSyntaxError, match=fragment):
        parse(bad)


def test_rule_base_comments_continuation_and_line_numbers() -> None:
    text = """
    # Блок «Ввод»
    ЕСЛИ шум высокий ТО голос низкий      # шумно — голос неуместен
    ЕСЛИ доля голоса высокая
        И шум низкий
        ТО голос высокий
    X1: ЕСЛИ распознавание хорошее ТО поиск низкий
    """
    rules = parse_rules(text, INS, OUTS)
    assert [r.id for r in rules] == ["R1", "R2", "X1"]
    assert rules[1].antecedent == And([Condition("voice_share", "high"), Condition("noise", "low")])
    assert "R2: ЕСЛИ доля голоса высокая И шум низкий ТО голос высокий" in format_rules(rules)

    with pytest.raises(RuleSyntaxError, match="строка 3"):
        parse_rules("ЕСЛИ шум высокий ТО голос низкий\n\nЕСЛИ шум громкий ТО голос низкий", INS, OUTS)


def test_duplicate_rule_id_rejected() -> None:
    with pytest.raises(RuleSyntaxError, match="повторный id"):
        parse_rules("A: ЕСЛИ шум высокий ТО голос низкий\nA: ЕСЛИ шум низкий ТО голос высокий", INS, OUTS)
