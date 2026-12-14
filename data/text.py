"""Очистка описаний: HTML (AniList), BB-коды и вики-ссылки (Shikimori)."""
from __future__ import annotations

import html
import re

_HTML_TAG = re.compile(r"<[^>]+>")
_BR = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SOURCE_NOTE = re.compile(r"\(\s*(source|источник)\s*:[^)]*\)|\[\s*(written by|source)[^\]]*\]", re.IGNORECASE)
_NOTE_TAIL = re.compile(r"\n\s*(note|notes|примечание)\s*:.*$", re.IGNORECASE | re.DOTALL)
_WIKI = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")                 # [[Синигами]] / [[a|b]]
_BB_PAIR = re.compile(r"\[(\w+)(?:=[^\]]*)?\](.*?)\[/\1\]", re.DOTALL)  # [character=1]Имя[/character]
_BB_SINGLE = re.compile(r"\[/?\w+(?:=[^\]]*)?\]")                      # одиночные [spoiler] и т.п.
_CJK_BRACKETS = re.compile(r"\s*[\[(（【][^\])）】]*[぀-ヿ㐀-鿿][^\])）】]*[\])）】]")
_SPACES = re.compile(r"[ \t ]+")
_SENTENCE_END = re.compile(r"(?<=[.!?…])\s+(?=[A-ZА-ЯЁ«\"(])")


def clean_description(text: str | None) -> str:
    """Чистый текст описания без разметки, японских вставок и пометок об источнике."""
    if not text:
        return ""
    t = _BR.sub("\n", text)
    t = _HTML_TAG.sub("", t)
    t = html.unescape(t)
    for _ in range(3):                    # вложенные BB-коды
        t = _BB_PAIR.sub(lambda m: m.group(2), t)
    t = _WIKI.sub(lambda m: m.group(2) or m.group(1), t)
    t = _BB_SINGLE.sub("", t)
    t = _CJK_BRACKETS.sub("", t)
    t = _SOURCE_NOTE.sub("", t)
    t = _NOTE_TAIL.sub("", t)
    t = _SPACES.sub(" ", t)
    t = "\n".join(line.strip() for line in t.splitlines())
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def short_description(text: str, sentences: int = 2, max_chars: int = 240) -> str:
    """Первые 1–2 предложения, не длиннее max_chars (обрезка по слову с «…»)."""
    first_par = text.strip().split("\n")[0].strip()
    parts = _SENTENCE_END.split(first_par)
    short = " ".join(parts[:sentences]).strip()
    if len(short) <= max_chars:
        return short
    # если первое предложение само по себе длинное
    if len(parts[0]) <= max_chars:
        return parts[0].strip()
    cut = short[:max_chars].rsplit(" ", 1)[0].rstrip(",;:—- ")
    return cut + "…"
