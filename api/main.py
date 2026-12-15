"""HTTP API Anikinator (FastAPI).

Без логинов: сессия создаётся запросом POST /api/session, её id хранится
в браузере (sessionStorage) и передаётся в пути. Все данные — только в
памяти сервера и удаляются после session.idle_ttl_minutes простоя или
запросом DELETE /api/session/{id}.

Запуск: python -m api.main            (полный каталог, если собран)
        python -m api.main --sample   (каталог из репозитория, ~300 тайтлов)
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.catalog import catalog_dir, load_catalog
from core.config import ROOT, load_config
from core.recommender import MOOD_LABELS, STAGE_LABELS, TIME_LABELS, TYPE_LABELS
from core.session_service import ActionError, AppCore, UserSession
from core.storage import AnonymousLog, SessionNotFound, SessionStore

log = logging.getLogger("anikinator.api")

ATTRIBUTION = [
    "This product uses the TMDB API but is not endorsed or certified by TMDB.",
    "Данные об аниме: AniList (anilist.co) и Shikimori (shikimori.io).",
    "Русские названия фильмов и сериалов: Wikidata (CC0).",
]


# ------------------------------------------------------------------ схемы запросов
class CreateSession(BaseModel):
    asr_available: bool = True
    preference: Literal["voice", "text", "buttons", "unknown"] = "unknown"
    hour: float | None = Field(None, ge=0, le=24, description="местное время клиента, часы")


class Questionnaire(BaseModel):
    skip: bool = False
    liked: list[str] = []
    disliked: list[str] = []
    favorites: list[str] = Field([], max_length=3, description="uid любимых тайтлов")
    preference: Literal["voice", "text", "buttons", "unknown"] | None = None


class Params(BaseModel):
    query: str | None = Field(None, max_length=300)
    types: list[str] = []
    time_budget: str | None = None
    mood: str | None = None
    features: list[str] = []
    reference_uid: str | None = None
    comparative: Literal["shorter", "longer"] | None = None


class Action(BaseModel):
    action: Literal["choose", "both_missed", "watched", "details", "trailer", "surprise",
                    "accept", "reject", "back", "repeat"]
    uid: str | None = None
    liked: bool | None = None
    decision_s: float | None = Field(None, ge=0, le=3600)
    modality: Literal["voice", "text", "button"] = "button"


class Telemetry(BaseModel):
    noise_dbfs: float | None = Field(None, ge=-160, le=0)
    noise_db: float | None = Field(None, ge=0, le=140)
    asr_success: bool | None = None
    asr_available: bool | None = None
    hour: float | None = Field(None, ge=0, le=24)


# ------------------------------------------------------------------ приложение
def create_app(sample: bool = False, core: AppCore | None = None, store: SessionStore | None = None,
               anon_log: AnonymousLog | None = None) -> FastAPI:
    cfg = load_config()
    core = core or AppCore(load_catalog(catalog_dir(prefer_full=not sample)))
    store = store or SessionStore()
    anon = anon_log or AnonymousLog()
    store.on_expire = lambda sid, _s: (anon.write(sid, "expired"), anon.forget(sid))

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        async def sweeper() -> None:
            while True:
                await asyncio.sleep(cfg["session"]["sweep_interval_s"])
                n = store.purge()
                if n:
                    log.info("Удалено просроченных сессий: %d", n)
        task = asyncio.create_task(sweeper())
        yield
        task.cancel()

    app = FastAPI(title="Anikinator", version="0.6", lifespan=lifespan)
    app.state.core, app.state.store, app.state.anon = core, store, anon

    @app.exception_handler(SessionNotFound)
    async def _not_found(_req, _exc):
        return JSONResponse({"detail": "Сессия не найдена или истекла — начните заново."}, status_code=404)

    @app.exception_handler(ActionError)
    async def _bad_action(_req, exc: ActionError):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    def with_session(sid: str, fn) -> dict[str, Any]:
        s, lock = store.locked(sid)
        with lock:
            fn(s)
            return {"session_id": sid, **s.view()}

    # --- справочники
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "catalog": core.catalog.origin, "titles": len(core.catalog), "sessions": len(store)}

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        cat = core.catalog
        return {
            "catalog": {"origin": cat.origin, "titles": len(cat),
                        "by_type": {k: int(v) for k, v in cat.df["type"].value_counts().items()}},
            "features": [{"name": n, "label": cat.feature_labels[n]} for n in cat.feature_names],
            "types": TYPE_LABELS, "moods": MOOD_LABELS, "time_budgets": TIME_LABELS, "stages": STAGE_LABELS,
            "buttons": {k: v["label"] for k, v in cfg["buttons"].items()},
            "thresholds": {k: cfg["ui"][k] for k in ("voice_mode_thresholds", "search_bar_threshold",
                                                    "layout_hide_threshold", "stage_thresholds",
                                                    "detail_thresholds", "speak_threshold",
                                                    "autotrailer_threshold", "surprise_threshold")},
            "session_ttl_minutes": cfg["session"]["idle_ttl_minutes"],
            "attribution": ATTRIBUTION,
        }

    @app.get("/api/search")
    def search(q: str = Query(..., min_length=1, max_length=200), limit: int = Query(5, ge=1, le=20)):
        res = []
        for m in core.index.search(q, limit=limit):
            info = core.card_info(m.index)
            res.append({k: info[k] for k in ("uid", "title", "title_orig", "type_label", "year", "poster")}
                       | {"match": round(m.score, 1)})
        return res

    @app.get("/api/rules")
    def rules() -> dict[str, Any]:
        """Базы правил и переменные четырёх блоков — для панели «Почему так?»."""
        return core.ui.describe()

    @app.get("/api/poster/{uid}")
    def poster(uid: str):
        from data.prefetch_posters import cache_poster, poster_path
        try:
            i = core.catalog.index_of(uid)
        except KeyError:
            raise HTTPException(404, "нет такого тайтла") from None
        path = poster_path(uid)
        if not (path.exists() and path.stat().st_size > 0):
            url = core.catalog.df.at[i, "poster_url"]
            path = cache_poster(uid, url) if isinstance(url, str) and url else None
        if path is None:
            raise HTTPException(404, "постер недоступен")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=604800"})

    # --- сессия
    @app.post("/api/session", status_code=201)
    def create(body: CreateSession) -> dict[str, Any]:
        s = UserSession(core, asr_available=body.asr_available, preference=body.preference, hour=body.hour)
        sid = store.create(s)
        anon.write(sid, "start", asr=body.asr_available, pref=body.preference)
        return {"session_id": sid, **s.view()}

    @app.get("/api/session/{sid}")
    def get_session(sid: str) -> dict[str, Any]:
        return with_session(sid, lambda s: None)

    @app.delete("/api/session/{sid}")
    def delete_session(sid: str) -> dict[str, Any]:
        anon.write(sid, "end")
        anon.forget(sid)
        return {"deleted": store.delete(sid)}

    @app.post("/api/session/{sid}/questionnaire")
    def questionnaire(sid: str, body: Questionnaire) -> dict[str, Any]:
        def run(s: UserSession) -> None:
            if body.skip:
                if body.preference:
                    s.set_preference(body.preference)
                s.skip_questionnaire()
            else:
                s.questionnaire(body.liked, body.disliked, body.favorites, body.preference)
            anon.write(sid, "questionnaire", skip=body.skip, liked=len(body.liked), disliked=len(body.disliked),
                       favorites=len(body.favorites), pref=s.preference)
        return with_session(sid, run)

    @app.post("/api/session/{sid}/params")
    def params(sid: str, body: Params) -> dict[str, Any]:
        def run(s: UserSession) -> None:
            s.set_params(body.query, body.types, body.time_budget, body.mood, body.features,
                         body.reference_uid, body.comparative)
            anon.write(sid, "params", by_query=bool(body.query), types=sorted(s.selection.params.types),
                       time=s.selection.params.time_budget, mood=s.selection.params.mood,
                       reference=bool(s.selection.params.reference_uid))
        return with_session(sid, run)

    @app.post("/api/session/{sid}/action")
    def action(sid: str, body: Action) -> dict[str, Any]:
        def run(s: UserSession) -> None:
            event = s.act(body.action, body.uid, body.liked, body.decision_s, body.modality)
            anon.write(sid, "action", modality=body.modality, **event, phase=s.phase,
                       pace=None if s.pace is None else {"stage": round(s.pace.stage_value, 3),
                                                         "cards": round(s.pace.cards_value, 3)})
        return with_session(sid, run)

    @app.post("/api/session/{sid}/telemetry")
    def telemetry(sid: str, body: Telemetry) -> dict[str, Any]:
        s, lock = store.locked(sid)
        with lock:
            s.telemetry(body.noise_dbfs, body.noise_db, body.asr_success, body.asr_available, body.hour)
            return {"noise_db": round(s.stats.noise_db, 1), "asr_success": round(s.stats.asr_success, 3),
                    "voice_mode": s.input.mode}

    @app.get("/api/session/{sid}/why")
    def why(sid: str) -> dict[str, Any]:
        s, lock = store.locked(sid)
        with lock:
            return s.why()

    # --- веб-интерфейс (этап 7)
    web = ROOT / "web"
    if (web / "index.html").exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")

    return app


def main() -> None:
    cfg = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", action="store_true", help="маленький каталог из репозитория")
    parser.add_argument("--host", default=cfg["server"]["host"])
    parser.add_argument("--port", type=int, default=cfg["server"]["port"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import uvicorn
    uvicorn.run(create_app(sample=args.sample), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
