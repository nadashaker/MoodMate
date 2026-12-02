"""Accounts and watch history for the web app (SQLite, stored in data/moodmate.db; never committed).

Only emotion labels and timings are stored, never camera images.

Tables
    parents   a parent account (email + password hash)
    children  a child profile belonging to a parent (name, avatar emoji, 4-digit PIN hash)
    sessions  one watching session of a child (start / last heartbeat)
    moods     every few seconds: seconds spent in each emotion, the confirmed emotion, the video playing
    events    things that happened: a video started, a mood section popped up
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager

from werkzeug.security import check_password_hash, generate_password_hash

from ..config import DATA_DIR

DB_PATH = DATA_DIR / "moodmate.db"
LIVE_SECONDS = 20  # a session with a heartbeat this recent counts as "watching now"

SCHEMA = """
CREATE TABLE IF NOT EXISTS parents (
    id INTEGER PRIMARY KEY, email TEXT UNIQUE NOT NULL, name TEXT NOT NULL,
    password_hash TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS children (
    id INTEGER PRIMARY KEY, parent_id INTEGER NOT NULL REFERENCES parents(id) ON DELETE CASCADE,
    name TEXT NOT NULL, avatar TEXT NOT NULL, pin_hash TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY, child_id INTEGER NOT NULL REFERENCES children(id) ON DELETE CASCADE,
    started REAL NOT NULL, last_seen REAL NOT NULL, closed INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS moods (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL, seconds TEXT NOT NULL, confirmed TEXT, video_id TEXT, video_title TEXT);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    t REAL NOT NULL, type TEXT NOT NULL, emotion TEXT, video_id TEXT, video_title TEXT);
CREATE INDEX IF NOT EXISTS moods_session ON moods(session_id, t);
CREATE INDEX IF NOT EXISTS events_session ON events(session_id, t);
CREATE INDEX IF NOT EXISTS sessions_child ON sessions(child_id, started);
"""


@contextmanager
def connect():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init() -> None:
    with connect() as con:
        con.executescript(SCHEMA)


# ------------------------------------------------------------------ accounts
def create_parent(email: str, name: str, password: str) -> int | None:
    try:
        with connect() as con:
            cur = con.execute("INSERT INTO parents (email, name, password_hash, created) VALUES (?, ?, ?, ?)",
                              (email.strip().lower(), name.strip(), generate_password_hash(password), time.time()))
            return cur.lastrowid
    except sqlite3.IntegrityError:  # email already registered
        return None


def check_parent(email: str, password: str) -> sqlite3.Row | None:
    with connect() as con:
        row = con.execute("SELECT * FROM parents WHERE email = ?", (email.strip().lower(),)).fetchone()
    return row if row and check_password_hash(row["password_hash"], password) else None


def parent(pid: int) -> sqlite3.Row | None:
    with connect() as con:
        return con.execute("SELECT id, email, name FROM parents WHERE id = ?", (pid,)).fetchone()


def add_child(parent_id: int, name: str, avatar: str, pin: str) -> int:
    with connect() as con:
        return con.execute("INSERT INTO children (parent_id, name, avatar, pin_hash, created) VALUES (?, ?, ?, ?, ?)",
                           (parent_id, name.strip(), avatar, generate_password_hash(pin), time.time())).lastrowid


def children(parent_id: int) -> list[sqlite3.Row]:
    with connect() as con:
        return con.execute("SELECT id, name, avatar FROM children WHERE parent_id = ? ORDER BY id", (parent_id,)).fetchall()


def child(child_id: int, parent_id: int | None = None) -> sqlite3.Row | None:
    with connect() as con:
        row = con.execute("SELECT * FROM children WHERE id = ?", (child_id,)).fetchone()
    return row if row and (parent_id is None or row["parent_id"] == parent_id) else None


def check_child_pin(child_id: int, pin: str) -> bool:
    row = child(child_id)
    return bool(row and check_password_hash(row["pin_hash"], pin))


def delete_child(child_id: int, parent_id: int) -> None:
    with connect() as con:
        con.execute("DELETE FROM children WHERE id = ? AND parent_id = ?", (child_id, parent_id))


# ------------------------------------------------------------------ watching
def start_session(child_id: int) -> int:
    now = time.time()
    with connect() as con:
        return con.execute("INSERT INTO sessions (child_id, started, last_seen) VALUES (?, ?, ?)",
                           (child_id, now, now)).lastrowid


def close_session(session_id: int) -> None:
    """The child pressed Exit or closed the page: no longer 'watching now'."""
    with connect() as con:
        con.execute("UPDATE sessions SET closed = 1 WHERE id = ?", (session_id,))


def session_owner(session_id: int) -> int | None:
    with connect() as con:
        row = con.execute("SELECT child_id FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return row["child_id"] if row else None


def log_mood(session_id: int, seconds: dict, confirmed: str | None, video_id: str | None, video_title: str | None) -> None:
    now = time.time()
    with connect() as con:
        con.execute("INSERT INTO moods (session_id, t, seconds, confirmed, video_id, video_title) VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, now, json.dumps(seconds), confirmed, video_id, video_title))
        con.execute("UPDATE sessions SET last_seen = ? WHERE id = ?", (now, session_id))


def log_event(session_id: int, type_: str, emotion: str | None, video_id: str | None, video_title: str | None) -> None:
    with connect() as con:
        con.execute("INSERT INTO events (session_id, t, type, emotion, video_id, video_title) VALUES (?, ?, ?, ?, ?, ?)",
                    (session_id, time.time(), type_, emotion, video_id, video_title))


# ------------------------------------------------------------------ parent dashboard
def _add(total: dict, seconds: dict) -> None:
    for e, s in seconds.items():
        total[e] = total.get(e, 0.0) + float(s)


def child_overview(child_id: int, since: float) -> dict:
    """Totals since a time (e.g. today) plus what the child is doing right now."""
    with connect() as con:
        rows = con.execute("""SELECT m.seconds FROM moods m JOIN sessions s ON s.id = m.session_id
                              WHERE s.child_id = ? AND m.t >= ?""", (child_id, since)).fetchall()
        live = con.execute("""SELECT s.id, s.last_seen FROM sessions s WHERE s.child_id = ? AND s.last_seen >= ?
                              AND s.closed = 0 ORDER BY s.last_seen DESC LIMIT 1""", (child_id, time.time() - LIVE_SECONDS)).fetchone()
        last = None
        if live:
            last = con.execute("""SELECT confirmed, video_id, video_title, seconds FROM moods WHERE session_id = ?
                                  ORDER BY t DESC LIMIT 1""", (live["id"],)).fetchone()
    total: dict = {}
    for r in rows:
        _add(total, json.loads(r["seconds"]))
    out = {"seconds": total, "live": None}
    if live:
        out["live"] = {"session": live["id"], "emotion": last["confirmed"] if last else None,
                       "video_id": last["video_id"] if last else None, "video_title": last["video_title"] if last else None}
    return out


def child_sessions(child_id: int, limit: int = 20) -> list[dict]:
    with connect() as con:
        sess = con.execute("SELECT * FROM sessions WHERE child_id = ? ORDER BY started DESC LIMIT ?",
                           (child_id, limit)).fetchall()
        out = []
        for s in sess:
            moods = con.execute("SELECT t, seconds, confirmed, video_id, video_title FROM moods WHERE session_id = ? ORDER BY t",
                                (s["id"],)).fetchall()
            events = con.execute("SELECT t, type, emotion, video_id, video_title FROM events WHERE session_id = ? ORDER BY t",
                                 (s["id"],)).fetchall()
            total, videos = {}, {}
            timeline = []
            for m in moods:
                sec = json.loads(m["seconds"])
                _add(total, sec)
                timeline.append({"t": m["t"], "emotion": max(sec, key=sec.get) if sec else None, "confirmed": m["confirmed"]})
                if m["video_id"]:
                    v = videos.setdefault(m["video_id"], {"id": m["video_id"], "title": m["video_title"], "seconds": {}, "first": m["t"]})
                    _add(v["seconds"], sec)
            if not moods and not events:
                continue
            out.append({
                "id": s["id"], "started": s["started"], "ended": s["last_seen"],
                "live": not s["closed"] and s["last_seen"] >= time.time() - LIVE_SECONDS,
                "seconds": total, "timeline": timeline,
                "videos": sorted(videos.values(), key=lambda v: v["first"]),
                "popups": [dict(e) for e in events if e["type"] == "popup"],
            })
    return out
