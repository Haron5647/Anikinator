# Anikinator

Интеллектуальная система подбора аниме и мультфильмов (а также фильмов и сериалов)
с адаптивным мультимодальным интерфейсом на основе нечёткого логического вывода (Мамдани).

Учебный проект по курсу «Нечёткие модели управления и интеллектуальные интерфейсы».

## Идея

Не знаешь, что посмотреть? Скажи голосом, напиши или нажми: что хочется, сколько есть
времени и какое настроение. Система показывает карточки, по твоему выбору уточняет
нечёткий профиль вкусов и выдаёт «смотри сегодня это» с объяснением.

Нечёткий вывод управляет **интерфейсом**:

| Блок | Что решает |
|---|---|
| «Ввод» | голос главный / карточки с микрофоном / без голоса; где строка поиска |
| «Вывод» | подробность описания, озвучка карточки, автозапуск трейлера |
| «Темп» | стадия подбора (исследовать / уточнять / рекомендовать), число карточек, «Удиви меня» |
| «Раскладка» | какие кнопки остаются на экране, а какие уходят в меню |

Ядро нечёткого вывода (фаззификация → правила → импликация → агрегация → центроид)
написано с нуля в `fuzzy/`; scikit-fuzzy используется только в тестах для сверки.

**Без логинов.** Данные живут только пока идёт сессия и удаляются после неё.

## Быстрый старт

Нужен Python 3.11+. Голосовой ввод работает в Chrome или Edge (нужен интернет).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
```

На Linux/macOS: `source .venv/bin/activate`.

## Данные

В репозитории лежит маленький каталог `data/sample_catalog/` (~300 тайтлов: 180 аниме,
70 мультфильмов и мультсериалов, 50 фильмов и сериалов) — с ним всё работает без загрузок.

Готовые данные уже лежат в git:
- `data/catalog/` — собранный полный каталог (`catalog.parquet`, `features.npy`, `catalog_meta.json`);
- `data/snapshots/` — отфильтрованные выгрузки источников (`.gz`), из которых каталог пересобирается без интернета;
- `data/sample_catalog/` — маленький каталог для тестов и быстрого старта.

Пересобрать всё с нуля (каждый шаг возобновляемый, сырые ответы кэшируются в `data/cache/`):

```powershell
python -m data.fetch_anilist          # всё аниме выше порога популярности (запасной путь: --source manami)
python -m data.fetch_shikimori        # русские названия и описания аниме
python -m data.load_tmdb_dumps        # фильтр дампов TMDB (с токеном: --ru для русских описаний)
python -m data.fetch_wikidata_ru      # русские названия фильмов и сериалов из Wikidata
python -m data.build_catalog          # → data/catalog/
python -m data.prefetch_posters       # постеры топ-N в data/posters/ для работы без интернета
```

Маленький каталог:

```powershell
python -m data.make_sample_catalog    # срез источников → data/sample_catalog/
python -m data.build_catalog --sample # → data/sample_catalog/built/
```

Признаки, жанры и настроения задаются таблицами в `data/mappings/*.yaml`:
- `features.yaml` — 39 общих признаков и их настроение (лёгкость, напряжённость);
- `anilist.yaml`, `tmdb.yaml` — какие жанры, теги и ключевые слова каким признакам соответствуют.

Полные данные:

| Источник | Что берём | Ключ |
|---|---|---|
| [AniList](https://anilist.co) GraphQL | всё аниме: жанры, теги, оценки, постеры, трейлеры | не нужен |
| [Shikimori](https://shikimori.io) GraphQL | русские названия и описания аниме | не нужен |
| [TMDB](https://www.themoviedb.org) — дампы с Kaggle | мультфильмы, фильмы, сериалы | не нужен |
| TMDB API | русские описания (необязательно) | `TMDB_TOKEN` в `.env` |
| [Wikidata](https://www.wikidata.org) | русские названия фильмов и сериалов | не нужен |
| [manami-project](https://github.com/manami-project/anime-offline-database) | запасной источник аниме | не нужен |

Дампы TMDB (скачать вручную и положить в `data/raw/tmdb/`):
- [Full TMDB Movies Dataset 2024 (1M Movies)](https://www.kaggle.com/datasets/asaniczka/tmdb-movies-dataset-2023-930k-movies)
- [Full TMDb TV Shows Dataset 2024 (150K Shows)](https://www.kaggle.com/datasets/asaniczka/full-tmdb-tv-shows-dataset-2023-150k-shows)

Токен TMDB: скопируй `.env.example` в `.env` и вставь API Read Access Token
с https://www.themoviedb.org/settings/api. Файл `.env` в git не попадает.

## Консольное демо подбора

```powershell
python -m core.demo                                   # анкета → «Что сегодня?» → карточки
python -m core.demo --auto "Тетрадь смерти" --query "аниме, хочу понервничать"
```

Режим `--auto` — симуляция пользователя со скрытым вкусом: видно, как профиль
уточняется и за сколько шагов подбор приходит к подходящей рекомендации.

Подбор (`core/recommender.py`) считает для каждого тайтла

```
like  = 0.2 + 0.8 · Σ min(Like(g), t(g)) / Σ t(g)
dis   = Σ min(Dislike(g), t(g)) / Σ t(g)
mood  = 1 − max(|Δ лёгкость|, |Δ напряжённость|)
time  = μ_бюджет(длительность)
kind  = 1, или 0.7 для другого типа, чем у X в запросе «как X» без явного типа
score = like · (1 − dis) · mood · time · kind · (0.7 + 0.3 · оценка)
```

Свободный запрос («что-то как „Унесённые призраками“, но короче») разбирается
словарём `data/mappings/lexicon.yaml`, названия ищутся через rapidfuzz.

## Нечёткие блоки интерфейса

Четыре системы Мамдани (`core/ui_controller.py`), правила в `rules/*.txt`:
«Ввод» (голос / карточки / поиск), «Вывод» (подробность, озвучка, автотрейлер),
«Темп» (стадия подбора, число карточек, «Удиви меня»), «Раскладка» (какие кнопки
на экране). Описание для отчёта со всеми правилами и примерами:

```powershell
python -m core.rules_report        # → docs/fuzzy_blocks.md
```

## API

```powershell
python -m api.main                 # http://127.0.0.1:8000, документация — /docs
python -m api.main --sample        # на маленьком каталоге из репозитория
```

Логинов нет. Сессия создаётся `POST /api/session` и живёт только в памяти
сервера: удаляется через 30 минут простоя, по `DELETE /api/session/{id}` или при
перезапуске. На диск ничего о пользователе не пишется (анонимный лог для
эксперимента — `session.anonymous_log` в `config.yaml`, по умолчанию выключен).

| Запрос | Что делает |
|---|---|
| `GET /api/meta`, `/api/search?q=`, `/api/rules` | признаки, типы, пороги; поиск тайтла; базы правил |
| `GET /api/poster/{uid}` | постер (скачивается при первом показе и кэшируется) |
| `POST /api/session` | новая сессия: `asr_available`, `preference`, `hour` |
| `POST /api/session/{id}/questionnaire` | анкета или `{"skip": true}` |
| `POST /api/session/{id}/params` | «Что сегодня?»: `query` и/или `types`, `mood`, `time_budget`, `reference_uid` |
| `POST /api/session/{id}/action` | `choose`, `both_missed`, `watched`, `details`, `trailer`, `surprise`, `accept`, `reject`, `back`, `repeat` |
| `POST /api/session/{id}/telemetry` | шум, успех распознавания, доступность микрофона |
| `GET /api/session/{id}/why` | полный ход нечёткого вывода — панель «Почему так?» |

## Структура

```
config.yaml        все пороги, веса и лимиты
data/              загрузка и сборка каталога, таблицы соответствий
fuzzy/             своё ядро нечёткого вывода
rules/             базы правил «ЕСЛИ … ТО …»
core/              профиль, подбор, нечёткие блоки интерфейса, NLU, хранилище сессий
api/               FastAPI
web/               HTML + JS + CSS
docs/uml/          диаграммы PlantUML
eval/              симулятор пользователя и эксперименты
tests/             pytest
```

## Атрибуция

This product uses the TMDB API but is not endorsed or certified by TMDB.
Данные об аниме — [AniList](https://anilist.co) и [Shikimori](https://shikimori.io).
