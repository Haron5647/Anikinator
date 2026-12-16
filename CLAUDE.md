# Anikinator — заметки для Claude Code

Учебный проект по курсу «НМУ и ИИФ»: подбор аниме / мультфильмов / фильмов / сериалов,
где **интерфейс адаптируется нечётким выводом** (Мамдани). Оценка зависит от сложности
нечёткого вывода, управляющего интерфейсом; подбор — вторичная часть.

## Как работаем

- Строго по этапам 0–11 (ниже). После каждого этапа: прогнать тесты → коммит → короткий
  отчёт (что сделано, как проверить руками, что дальше) → **ждать «дальше»** от пользователя.
- Пушит пользователь сам (`git push`), если не попросил иначе.
- Python 3.11+, Windows и Linux, type hints, pytest. Тексты интерфейса и комментарии — на русском.
- Все настраиваемые числа — в `config.yaml`.
- Своё ядро нечёткого вывода в `fuzzy/`; scikit-fuzzy — только в тестах для сверки.
- Нельзя: ML-рекомендации (коллаборативная фильтрация, эмбеддинги, нейросети), логины и
  регистрация, облачный деплой, картинки от нейросетей (только постеры из каталога).
- Тексты без родовых форм про пользователя («отмечено», а не «ты отметил»).

## Принятые решения

- **Без логинов.** Сессии только в памяти (`core/storage.py`), удаляются после 30 мин
  простоя, по `DELETE /api/session/{id}` или при перезапуске. Экрана «Кто смотрит?» нет.
  Вместо первой анкеты профиля — короткая пропускаемая анкета в начале сессии, в ней же
  вопрос «как удобнее общаться: голос / текст / кнопки».
- **`.env` (токен TMDB) не коммитить никогда** — репозиторий публичный. Токен необязателен.
  Пользователь не должен присылать токен в чат.
- В git: собранный каталог `data/catalog/`, отфильтрованные снимки `data/snapshots/*.gz`,
  `data/sample_catalog/`. Не в git: сырые дампы `data/raw/`, кэш, постеры, логи.
- Автор коммитов в этом репозитории: `Haron5647`,
  `147543367+Haron5647@users.noreply.github.com` (задаётся `git config` в каждой копии).
- Сверх ТЗ (согласовано): 4-й блок «Раскладка», модификаторы «очень»/«слегка», тест полноты
  баз правил, анонимный лог для эксперимента (выключен по умолчанию), UML через PlantUML.

## Этапы

| # | Этап | Состояние |
|---|---|---|
| 0 | План | ✅ |
| 1 | Каркас, `config.yaml`, `sample_catalog` | ✅ |
| 2 | `fuzzy/` + сверка со scikit-fuzzy | ✅ |
| 3 | Данные: AniList, Shikimori, дампы TMDB, Wikidata (рус. названия) → 14 086 тайтлов | ✅ |
| 4 | Профиль вкусов, подбор, консольное демо `core/demo.py` | ✅ |
| 5 | Блоки «Ввод», «Вывод», «Темп», «Раскладка» (`rules/*.yaml` + `rules/*.txt`, 67 правил) | ✅ |
| 6 | API FastAPI `api/main.py` + `core/session_service.py` + `core/storage.py` | ✅ |
| 7 | **Веб-интерфейс `web/`** (index.html, app.js, style.css; vanilla JS) | следующий |
| 8 | Голос (Web Speech API), озвучка, замер шума, трейлеры, голосовые команды в `core/nlu.py` | |
| 9 | Панель «Почему так?»: входы, степени принадлежности, сработавшие правила, график выходного множества на canvas, разложение score | |
| 10 | UML (варианты использования, состояния, последовательность) — PlantUML → PNG/PDF; `C:\Users\BorodaMerlina\unik\tools\plantuml.jar`, нужна Java (или kroki.io) | |
| 11 | Симулятор `eval/`: шаги до принятой рекомендации; 1/2/4 карточки, с разведкой и без, адаптивный «Темп» | |
| бонус | «Смотрим вдвоём» — пересечение профилей (`TasteProfile.intersect`) | |

## Для этапа 7 (веб)

- API уже отдаёт всё для экранов: `GET /api/meta`, `POST /api/session`
  (`asr_available`, `preference`, `hour`), `/questionnaire` (или `{"skip": true}`),
  `/params` (`query` и/или `types`, `mood`, `time_budget`, `reference_uid`), `/action`
  (`choose`, `both_missed`, `watched`, `details`, `trailer`, `surprise`, `accept`,
  `reject`, `back`, `repeat`; плюс `decision_s`, `modality`), `/telemetry`, `/why`.
- Ответ сессии (`view()`): `phase` (questionnaire | params | selection | done | empty),
  `stage`, `cards[]` (с `detail_level`, `lines`, `speak`, `autotrailer`, `poster`,
  `factors`, `why` для рекомендации), `ui` (`voice_mode`, `search_on_top`, `show_surprise`,
  `buttons` — видимость по блоку «Раскладка»), `say` — фраза для озвучки.
- Если `web/index.html` существует, `api/main.py` раздаёт `web/` по `/`.
- id сессии хранить в `sessionStorage`; на 404 — начать новую сессию.
- В подвале — атрибуция из `/api/meta` (TMDB, AniList, Shikimori, Wikidata).

## Известные ограничения (вернуться на этапе 11)

- Нечёткий «Темп» сходится на 1–3 шага медленнее чёткого `simple_pace`
  (`python -m core.demo --auto … --simple-pace` для сравнения).
- «Тетрадь смерти» + «аниме, хочу понервничать» не сходится за 15 шагов: слабые кандидаты
  и повторы показанного после окна `recent_shown_window`.
- 61 % описаний TMDB — на английском (лечится токеном и `load_tmdb_dumps --ru`); у TMDB нет
  трейлеров; у сериалов TMDB нет ключевых слов.

## Команды

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pytest -q                        # 202 passed, сетевые тесты: -m network
.venv\Scripts\python -m api.main                         # http://127.0.0.1:8000/docs (--sample — 300 тайтлов)
.venv\Scripts\python -m core.demo --auto "Гравити Фолз" --query "мультик"
.venv\Scripts\python -m core.rules_report                # → docs/fuzzy_blocks.md
```

В консоли Windows для кириллицы: `$env:PYTHONIOENCODING = "utf-8"`.
Задание и ТЗ лежат вне репозитория (у пользователя): `anikinator_claude_code_prompt.md`,
`НМУ и ИИФ.docx`.
