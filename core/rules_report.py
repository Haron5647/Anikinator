"""Отчёт по нечётким блокам интерфейса для пояснительной записки.

Пишет docs/fuzzy_blocks.md: для каждого блока — входы и выходы с термами и
функциями принадлежности, база правил «ЕСЛИ … ТО …», операции вывода,
проверка полноты и примеры расчёта.

Запуск: python -m core.rules_report
"""
from __future__ import annotations

from typing import Any

from core.behavior import BehaviorStats
from core.config import ROOT
from core.ui_controller import UIController
from fuzzy.mamdani import MamdaniSystem
from fuzzy.rules import format_rules

MF_NAMES = {"trap": "трапеция", "tri": "треугольник", "gauss": "гаусс", "cyclic-trap": "трапеция (цикл. шкала)"}
OPS = {"min": "min", "max": "max", "centroid": "центроид"}
PURPOSE = {
    "input": "выбирает способ ввода: голос главный / карточки с микрофоном / без голоса; где строка поиска",
    "output": "для каждой карточки: сколько текста показать, озвучивать ли, запускать ли трейлер",
    "pace": "на каждом шаге: стадия подбора, число карточек, предлагать ли «Удиви меня»",
    "layout": "для каждой кнопки: оставить на экране или убрать в меню «Ещё»",
}


def _var_table(variables: dict[str, Any]) -> list[str]:
    lines = ["| Переменная | Шкала | Терм | Функция | Параметры |", "|---|---|---|---|---|"]
    for v in variables.values():
        unit = f" {v.unit}" if v.unit else ""
        scale = f"[{v.universe[0]:g}; {v.universe[1]:g}]{unit}" + (" цикл." if v.period else "")
        for n, (tname, t) in enumerate(v.terms.items()):
            d = t.mf.to_dict()
            params = ", ".join(f"{p:g}" for p in d["params"])
            lines.append(f"| {v.label if n == 0 else ''} | {scale if n == 0 else ''} | {t.label} | "
                         f"{MF_NAMES.get(d['kind'], d['kind'])} | {params} |")
    return lines


def _block(name: str, s: MamdaniSystem, examples: list[tuple[str, dict[str, float]]]) -> list[str]:
    cov = s.coverage_by_output(5)
    out = [f"## Блок «{s.name}»", "", PURPOSE[name][0].upper() + PURPOSE[name][1:] + ".", "",
           f"Входов: {len(s.inputs)}, выходов: {len(s.outputs)}, правил: {len(s.rules)}. "
           f"Операции: И = {OPS[s.ops['and']]}, ИЛИ = {OPS[s.ops['or']]}, импликация = {OPS[s.ops['implication']]}, "
           f"агрегация = {OPS[s.ops['aggregation']]}, дефаззификация = {OPS[s.ops['defuzzification']]}.", "",
           "### Входы", "", *_var_table(s.inputs), "", "### Выходы", "", *_var_table(s.outputs), "",
           "### База правил", "", "```", format_rules(s.rules), "```", "",
           "### Полнота", "",
           "Минимальная по сетке входов (5 точек на вход) сила срабатывания правил для каждого выхода:", ""]
    out += [f"- {s.outputs[o].label}: {w:.2f}" for o, (w, _) in cov.items()]
    out += ["", "### Примеры", ""]
    for title, inputs in examples:
        r = s.infer(inputs)
        shown = ", ".join(f"{s.inputs[k].label} = {v:.3g}" for k, v in r.inputs.items())
        crisp = ", ".join(f"{s.outputs[k].label} = {v:.2f}" for k, v in r.crisp.items())
        fired = "; ".join(f"{a.rule.id} ({a.strength:.2f})" for a in r.fired()[:5])
        out += [f"**{title}.** {shown} → {crisp}. Сработали: {fired}.", ""]
    return out


def build_report() -> str:
    ui = UIController()
    s = BehaviorStats.initial("voice")
    ex = {
        "input": [
            ("Голосовой пользователь, тихий вечер", ui.input_inputs(s, 20.0)),
            ("Голосовой пользователь в шуме", {**ui.input_inputs(s, 14.0), "noise": 78}),
            ("Пользователь пишет текстом", ui.input_inputs(BehaviorStats.initial("text"), 14.0)),
        ],
        "output": [
            ("Старт сессии, карточка средней подходящести", ui.output_inputs(BehaviorStats.initial(), 0.5)),
            ("Часто открывает «подробнее» и долго читает", {**ui.output_inputs(BehaviorStats.initial(), 0.5),
                                                          "details_rate": 0.7, "dwell": 20}),
            ("Голосовая сессия", {**ui.output_inputs(BehaviorStats.initial(), 0.5), "voice_session": 0.85}),
        ],
        "pace": [
            ("Начало подбора, решения быстрые", ui.pace_inputs(0, 0.0, 5, 0, 0.6)),
            ("10 реакций, профиль устоялся, хороший кандидат", ui.pace_inputs(10, 0.003, 10, 0, 0.75)),
            ("Дважды подряд «оба мимо»", ui.pace_inputs(3, 0.01, 10, 2, 0.4)),
        ],
        "layout": [
            ("Начало сессии, важная кнопка", {"usage": 0, "since": 0, "importance": 0.9}),
            ("Кнопкой не пользовались 12 шагов", {"usage": 0.0, "since": 12, "importance": 0.3}),
            ("Кнопкой пользуются часто", {"usage": 0.5, "since": 1, "importance": 0.3}),
        ],
    }
    lines = ["# Нечёткие блоки интерфейса Anikinator", "",
             "Файл создан командой `python -m core.rules_report` из `rules/*.yaml` и `rules/*.txt`.", "",
             "Все четыре блока — системы Мамдани на собственном ядре (`fuzzy/`): фаззификация входов, "
             "сила правила (И — min, ИЛИ — max, НЕ — 1 − μ, «очень» — μ², «слегка» — √μ), "
             "импликация min, агрегация max, дефаззификация центроидом.", ""]
    total = 0
    for name, block in ui.blocks.items():
        lines += _block(name, block, ex[name])
        total += len(block.rules)
    lines.insert(4, f"Всего правил: {total}.\n")
    return "\n".join(lines)


def main() -> None:
    path = ROOT / "docs" / "fuzzy_blocks.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(), encoding="utf-8")
    print(f"Отчёт: {path}")


if __name__ == "__main__":
    main()
