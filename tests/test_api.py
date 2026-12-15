"""API и хранилище сессий в памяти: сценарии, ошибки, TTL, анонимный лог."""
from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.catalog import catalog_dir, load_catalog
from core.session_service import AppCore
from core.storage import AnonymousLog, SessionNotFound, SessionStore


@pytest.fixture(scope="module")
def core() -> AppCore:
    return AppCore(load_catalog(catalog_dir(prefer_full=False)))


@pytest.fixture()
def client(core) -> TestClient:
    return TestClient(create_app(core=core, store=SessionStore(), anon_log=AnonymousLog(enabled=False)))


def start(client: TestClient, query: str = "аниме", **kw) -> tuple[str, dict]:
    sid = client.post("/api/session", json={"preference": "buttons", "hour": 20, **kw}).json()["session_id"]
    assert client.post(f"/api/session/{sid}/questionnaire", json={"skip": True}).status_code == 200
    r = client.post(f"/api/session/{sid}/params", json={"query": query})
    assert r.status_code == 200, r.text
    return sid, r.json()


def act(client: TestClient, sid: str, action: str, **kw) -> dict:
    r = client.post(f"/api/session/{sid}/action", json={"action": action, **kw})
    assert r.status_code == 200, r.text
    return r.json()


# ------------------------------------------------------------------ хранилище
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_store_ttl_expires_idle_sessions():
    clock = Clock()
    store: SessionStore[str] = SessionStore(ttl_s=60, clock=clock)
    a, b = store.create("a"), store.create("b")
    clock.t = 50
    assert store.get(a) == "a"                # обращение продлевает жизнь
    clock.t = 100
    assert store.get(a) == "a"
    with pytest.raises(SessionNotFound):
        store.get(b)                          # 100 с без обращений > 60
    clock.t = 200
    assert store.purge() == 1 and len(store) == 0


def test_store_evicts_least_recent_when_full():
    clock = Clock()
    expired: list[str] = []
    store: SessionStore[int] = SessionStore(ttl_s=1000, max_sessions=2, clock=clock)
    store.on_expire = lambda sid, v: expired.append(v)
    a = store.create(1)
    clock.t = 1
    b = store.create(2)
    clock.t = 2
    store.get(a)                              # a свежее, чем b
    store.create(3)
    assert expired == [2] and store.get(a) == 1
    with pytest.raises(SessionNotFound):
        store.get(b)


def test_store_ids_are_unguessable():
    store: SessionStore[int] = SessionStore()
    ids = {store.create(i) for i in range(50)}
    assert len(ids) == 50 and all(len(i) >= 20 for i in ids)


def test_anonymous_log(tmp_path):
    path = tmp_path / "log.jsonl"
    off = AnonymousLog(enabled=False, path=str(path))
    off.write("sid", "start")
    assert not path.exists()
    on = AnonymousLog(enabled=True, path=str(path))
    on.write("secret-session-id", "start", k=3)
    on.write("secret-session-id", "action", action="choose")
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2 and lines[0]["s"] == lines[1]["s"]
    assert "secret-session-id" not in path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ справочники
def test_health_meta_search(client):
    assert client.get("/api/health").json()["titles"] == 300
    meta = client.get("/api/meta").json()
    assert len(meta["features"]) == 39 and any("TMDB" in a for a in meta["attribution"])
    res = client.get("/api/search", params={"q": "тетрадь смерти"}).json()
    assert res[0]["title"] == "Тетрадь смерти" and res[0]["poster"].startswith("/api/poster/")
    assert client.get("/api/search", params={"q": ""}).status_code == 422


def test_rules_endpoint(client):
    rules = client.get("/api/rules").json()
    assert set(rules) == {"input", "output", "pace", "layout"}


def test_poster_unknown_uid(client):
    assert client.get("/api/poster/al:0").status_code == 404


# ------------------------------------------------------------------ сценарии
def test_full_flow_to_acceptance(client):
    sid = client.post("/api/session", json={"preference": "voice", "hour": 21}).json()["session_id"]
    r = client.post(f"/api/session/{sid}/questionnaire",
                    json={"liked": ["comedy"], "disliked": ["horror"], "favorites": ["al:1535"]}).json()
    # любимый тайтл весит больше (0.8), чем отмеченный жанр (0.6)
    assert r["phase"] == "params" and "загадка и детектив" in r["profile"]["top_like"]
    r = client.post(f"/api/session/{sid}/params", json={"types": ["anime"], "mood": "laugh",
                                                        "time_budget": "evening"}).json()
    assert r["phase"] == "selection" and r["stage"] == "explore" and 2 <= len(r["cards"]) <= 4
    card = r["cards"][0]
    for key in ("title", "type_label", "duration", "genres", "desc_short", "poster", "factors", "detail_level"):
        assert key in card
    assert r["say"].startswith("Что ближе?")
    for _ in range(25):
        if r["stage"] == "recommend":
            break
        r = act(client, sid, "choose", uid=r["cards"][0]["uid"], decision_s=5)
    assert r["stage"] == "recommend" and len(r["cards"]) == 1 and r["cards"][0]["why"]
    r = act(client, sid, "accept", uid=r["cards"][0]["uid"])
    assert r["phase"] == "done" and r["accepted"]["title"] in r["say"]


def test_free_query_understood(client):
    _, r = start(client, "что-то как «Унесённые призраками», но короче")
    assert any("Унесённые призраками" in u for u in r["understood"])
    assert all(c["title"] != "Унесённые призраками" for c in r["cards"])


def test_both_missed_and_surprise(client):
    sid, r = start(client)
    for _ in range(3):
        r = act(client, sid, "both_missed", decision_s=3)
    assert r["ui"]["show_surprise"]                       # блок «Темп»: после серии «оба мимо»
    r = act(client, sid, "surprise")
    assert r["stage"] == "surprise" and len(r["cards"]) == 1
    r = act(client, sid, "reject", uid=r["cards"][0]["uid"])
    assert r["stage"] in ("explore", "refine")


def test_back_restores_previous_step(client):
    sid, first = start(client)
    assert not first["can_undo"]
    second = act(client, sid, "choose", uid=first["cards"][1]["uid"])
    assert second["can_undo"] and second["profile"]["reactions"] >= 1
    back = act(client, sid, "back")
    assert [c["uid"] for c in back["cards"]] == [c["uid"] for c in first["cards"]]
    assert back["profile"] == first["profile"] and back["step"] == first["step"]


def test_watched_details_trailer_stay_on_step(client):
    sid, r = start(client)
    uid = r["cards"][0]["uid"]
    r2 = act(client, sid, "watched", uid=uid, liked=True)
    assert r2["step"] == r["step"] and r2["cards"][0]["watched"] is True
    act(client, sid, "details", uid=uid)
    act(client, sid, "trailer", uid=uid)
    why = client.get(f"/api/session/{sid}/why").json()
    assert why["behavior"]["buttons"]["watched"]["rate"] == 0       # учтётся в конце шага
    act(client, sid, "choose", uid=r["cards"][1]["uid"], decision_s=20)
    why = client.get(f"/api/session/{sid}/why").json()
    assert why["behavior"]["details_rate"] > 0 and why["behavior"]["trailer_rate"] > 0
    assert why["behavior"]["buttons"]["watched"]["last_used_step"] == 1


def test_errors(client):
    sid = client.post("/api/session", json={}).json()["session_id"]
    assert client.post(f"/api/session/{sid}/action", json={"action": "choose", "uid": "x"}).status_code == 409
    assert client.post(f"/api/session/{sid}/questionnaire", json={"liked": ["нет_такого"]}).status_code == 409
    assert client.post(f"/api/session/{sid}/params", json={"mood": "angry"}).status_code == 409
    assert client.post(f"/api/session/{sid}/action", json={"action": "dance"}).status_code == 422
    sid, r = start(client)
    assert client.post(f"/api/session/{sid}/action", json={"action": "choose", "uid": "al:0"}).status_code == 409
    assert client.post(f"/api/session/{sid}/action", json={"action": "reject", "uid": r["cards"][0]["uid"]}).status_code == 409
    assert client.post(f"/api/session/{sid}/action", json={"action": "back"}).status_code == 409
    assert client.get("/api/session/nope").status_code == 404


def test_delete_session(client):
    sid, _ = start(client)
    assert client.delete(f"/api/session/{sid}").json() == {"deleted": True}
    assert client.get(f"/api/session/{sid}").status_code == 404


def test_telemetry_switches_voice_mode(client):
    sid = client.post("/api/session", json={"preference": "voice", "hour": 20}).json()["session_id"]
    assert client.get(f"/api/session/{sid}").json()["ui"]["voice_mode"] == "voice_main"
    r = client.post(f"/api/session/{sid}/telemetry", json={"asr_available": False}).json()
    assert r["voice_mode"] == "no_voice"
    v = client.get(f"/api/session/{sid}").json()["ui"]
    assert not v["asr_available"] and v["search_on_top"]


def test_noise_telemetry_affects_next_input_decision(client):
    sid, r = start(client, preference="voice")
    for _ in range(30):
        client.post(f"/api/session/{sid}/telemetry", json={"noise_dbfs": -20})      # ≈ 80 дБ
    for _ in range(5):                                                               # блок «Ввод» — раз в 5 шагов
        r = act(client, sid, "choose", uid=r["cards"][0]["uid"], modality="voice")
    assert r["ui"]["voice_mode"] == "no_voice"


def test_why_contains_inference(client):
    sid, r = start(client)
    why = client.get(f"/api/session/{sid}/why").json()
    assert why["pace"]["inference"]["outputs"]["stage"]["x"]
    assert why["input"]["inference"]["rules"]
    card = why["cards"][r["cards"][0]["uid"]]
    assert card["output"]["inference"] and set(card["factors"]) >= {"like", "dis", "mood", "time", "kind", "quality", "score"}
