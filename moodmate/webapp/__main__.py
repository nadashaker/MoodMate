"""MoodMate web app for children: a scrolling video feed that adapts to the child's emotion.

    python -m moodmate.webapp                    # http://127.0.0.1:5000
    python -m moodmate.webapp --models vgg16 resnet50 xception --weights general

Accounts
    A parent registers (/register), logs in (/login) and adds child profiles (name, avatar, 4-digit PIN).
    On that computer a child then picks their avatar on /kids and types their PIN to watch.
    Starting a child's session logs the parent out of this browser, so the child cannot open the dashboard.
    The parent dashboard (/parent) shows each child live (watching now, current feeling, current video)
    and per session: a mood timeline, time per emotion, how they felt during each video, and the pop-ups shown.

The browser sends webcam frames to this local server, which runs face detection and the model ensemble on
this machine. Frames are processed in memory and never saved; only emotion labels and timings are stored
(data/moodmate.db). Videos per emotion come from moodmate/webapp/content.json.
"""
from __future__ import annotations

import argparse
import secrets
import time
from datetime import datetime
from functools import wraps
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, abort, jsonify, redirect, render_template, request, session, url_for

from ..config import DATA_DIR, EMOTIONS
from ..predictor import EmotionPredictor
from . import db
from .videos import VideoLibrary

HERE = Path(__file__).parent
AVATARS = ["🦁", "🐼", "🦊", "🐸", "🐵", "🦄", "🐙", "🐢", "🐧", "🦖", "🐝", "🐬"]


def secret_key() -> str:
    f = DATA_DIR / "flask_secret.txt"
    if not f.exists():
        f.write_text(secrets.token_hex(32))
    return f.read_text().strip()


def need_parent(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if not session.get("parent_id") or not db.parent(session["parent_id"]):
            return redirect(url_for("login", next=request.path)) if request.method == "GET" else abort(401)
        return fn(*a, **kw)
    return wrapper


def need_child(fn):
    @wraps(fn)
    def wrapper(*a, **kw):
        if not session.get("child_id") or not db.child(session["child_id"]):
            if request.path.startswith("/api/"):
                abort(401)
            return redirect(url_for("kids") if session.get("family") else url_for("login"))
        return fn(*a, **kw)
    return wrapper


def create_app(predictor: EmotionPredictor, library: VideoLibrary) -> Flask:
    app = Flask(__name__, template_folder=str(HERE / "templates"), static_folder=str(HERE / "static"))
    app.config.update(
        TEMPLATES_AUTO_RELOAD=True,       # edits to the pages show up without restarting
        SEND_FILE_MAX_AGE_DEFAULT=0,      # browsers always fetch the current JS/CSS
        SECRET_KEY=secret_key(),
        SESSION_COOKIE_SAMESITE="Lax",
        PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 90,  # remember the family on this computer for 90 days
    )
    db.init()

    @app.template_filter("clock")
    def clock(t: float) -> str:
        return datetime.fromtimestamp(t).strftime("%a %d %b, %H:%M")

    # ------------------------------------------------------------ parent accounts
    @app.route("/register", methods=["GET", "POST"])
    def register():
        error = None
        if request.method == "POST":
            f = request.form
            if len(f.get("password", "")) < 8:
                error = "The password needs at least 8 characters."
            elif not f.get("name", "").strip() or "@" not in f.get("email", ""):
                error = "Please fill in your name and a valid email."
            else:
                pid = db.create_parent(f["email"], f["name"], f["password"])
                if pid is None:
                    error = "An account with this email already exists. Log in instead."
                else:
                    session.clear()
                    session.permanent = True
                    session.update(parent_id=pid, family=pid)
                    return redirect(url_for("parent_home"))
        return render_template("register.html", error=error)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        error = None
        if request.method == "POST":
            row = db.check_parent(request.form.get("email", ""), request.form.get("password", ""))
            if row:
                session.clear()
                session.permanent = True
                session.update(parent_id=row["id"], family=row["id"])
                nxt = request.args.get("next", "")
                return redirect(nxt if nxt.startswith("/") and not nxt.startswith("//") else url_for("parent_home"))
            time.sleep(1)  # slows down password guessing
            error = "Wrong email or password."
        return render_template("login.html", error=error, has_family=bool(session.get("family")))

    @app.get("/logout")
    def logout():
        session.pop("parent_id", None)
        return redirect(url_for("kids") if session.get("family") else url_for("login"))

    # ------------------------------------------------------------ parent dashboard
    @app.get("/parent")
    @need_parent
    def parent_home():
        pid = session["parent_id"]
        return render_template("parent.html", parent=db.parent(pid), children=db.children(pid), avatars=AVATARS,
                               error=request.args.get("error"))

    @app.post("/parent/children")
    @need_parent
    def add_child():
        f = request.form
        name, pin, avatar = f.get("name", "").strip(), f.get("pin", ""), f.get("avatar", AVATARS[0])
        if not name or not (pin.isdigit() and len(pin) == 4):
            return redirect(url_for("parent_home", error="Give the child a name and a 4-digit PIN."))
        db.add_child(session["parent_id"], name, avatar if avatar in AVATARS else AVATARS[0], pin)
        return redirect(url_for("parent_home"))

    @app.post("/parent/children/<int:cid>/delete")
    @need_parent
    def delete_child(cid):
        db.delete_child(cid, session["parent_id"])
        return redirect(url_for("parent_home"))

    @app.post("/parent/watch/<int:cid>")
    @need_parent
    def watch_as(cid):
        """Hand the computer to a child: the parent is logged out of this browser."""
        if not db.child(cid, session["parent_id"]):
            abort(404)
        session.pop("parent_id", None)
        session["child_id"] = cid
        return redirect(url_for("index"))

    @app.get("/parent/child/<int:cid>")
    @need_parent
    def child_page(cid):
        c = db.child(cid, session["parent_id"])
        if not c:
            abort(404)
        return render_template("child.html", child=c, parent=db.parent(session["parent_id"]))

    @app.get("/api/parent/overview")
    @need_parent
    def parent_overview():
        today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
        kids_ = db.children(session["parent_id"])
        return jsonify({"emotions": EMOTIONS, "children": [
            {"id": c["id"], "name": c["name"], "avatar": c["avatar"], **db.child_overview(c["id"], today)} for c in kids_]})

    @app.get("/api/parent/child/<int:cid>/sessions")
    @need_parent
    def parent_child_sessions(cid):
        if not db.child(cid, session["parent_id"]):
            abort(404)
        return jsonify({"emotions": EMOTIONS, "sessions": db.child_sessions(cid)})

    # ------------------------------------------------------------ children
    @app.get("/kids")
    def kids():
        fam = session.get("family")
        if not fam or not db.parent(fam):
            return redirect(url_for("login"))
        return render_template("kids.html", children=db.children(fam), error=request.args.get("error"))

    @app.post("/kids/<int:cid>")
    def kid_login(cid):
        fam = session.get("family")
        if not fam or not db.child(cid, fam):
            abort(404)
        if not db.check_child_pin(cid, request.form.get("pin", "")):
            time.sleep(1)  # slows down PIN guessing
            return redirect(url_for("kids", error=str(cid)))
        session.pop("parent_id", None)
        session["child_id"] = cid
        return redirect(url_for("index"))

    @app.get("/kids/exit")
    def kid_exit():
        if session.get("watch_session"):
            db.close_session(session["watch_session"])
        session.pop("child_id", None)
        session.pop("watch_session", None)
        return redirect(url_for("kids"))

    @app.get("/")
    @need_child
    def index():
        return render_template("index.html", child=db.child(session["child_id"]))

    # ------------------------------------------------------------ child API
    @app.get("/api/info")
    @need_child
    def info():
        c = db.child(session["child_id"])
        return jsonify({**predictor.info(), "content": library.info(), "child": {"name": c["name"], "avatar": c["avatar"]}})

    @app.post("/api/session/start")
    @need_child
    def session_start():
        sid = db.start_session(session["child_id"])
        session["watch_session"] = sid
        return jsonify({"session": sid})

    @app.post("/api/session/end")
    @need_child
    def session_end():
        """Sent by the page when the child closes the tab."""
        db.close_session(own_session())
        return jsonify({"ok": True})

    def own_session() -> int:
        sid = session.get("watch_session")
        if not sid or db.session_owner(sid) != session.get("child_id"):
            abort(409)
        return sid

    @app.post("/api/log")
    @need_child
    def log():
        """Every few seconds: {"seconds": {emotion: s}, "confirmed": e, "video": {"id", "title"} | null}"""
        b = request.get_json(silent=True) or {}
        seconds = {e: round(float(s), 2) for e, s in (b.get("seconds") or {}).items() if e in EMOTIONS}
        v = b.get("video") or {}
        db.log_mood(own_session(), seconds, b.get("confirmed") if b.get("confirmed") in EMOTIONS else None,
                    v.get("id"), (v.get("title") or "")[:200] or None)
        return jsonify({"ok": True})

    @app.post("/api/event")
    @need_child
    def event():
        b = request.get_json(silent=True) or {}
        if b.get("type") not in ("popup", "video"):
            abort(400)
        v = b.get("video") or {}
        db.log_event(own_session(), b["type"], b.get("emotion") if b.get("emotion") in EMOTIONS else None,
                     v.get("id"), (v.get("title") or "")[:200] or None)
        return jsonify({"ok": True})

    @app.post("/api/feed")
    @need_child
    def feed():
        """Body: {"emotion": "Sad", "n": 6, "exclude": [video ids already shown]} -> {"videos": [...]}"""
        body = request.get_json(silent=True) or {}
        emotion = body.get("emotion", "Neutral")
        n = max(1, min(int(body.get("n", 6)), 20))
        return jsonify({"emotion": emotion, "videos": library.pick(emotion, n, set(body.get("exclude", [])))})

    @app.post("/api/blocked")
    @need_child
    def blocked():
        """The page reports a video that refused to play inside the page; it is not offered again."""
        vid = (request.get_json(silent=True) or {}).get("id", "")
        if vid:
            library.block(vid)
        return jsonify({"ok": True})

    @app.post("/api/predict")
    @need_child
    def predict():
        buf = np.frombuffer(request.get_data(), np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
        if frame is None:
            return jsonify({"error": "send one JPEG frame as the request body"}), 400
        return jsonify(predictor(frame))

    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["vgg16", "resnet50", "xception"])
    ap.add_argument("--weights", choices=("auto", "people", "personal", "general"), default="auto")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()

    library = VideoLibrary()
    library.refresh_in_background()  # cached copy is used right away; new videos are fetched at most daily
    predictor = EmotionPredictor(args.models, args.weights)
    print(f"Models: {predictor.info()['weights']} on {predictor.dev}")
    print(f"Open http://127.0.0.1:{args.port} in your browser (Ctrl+C to stop)")
    # localhost only: the camera page works without HTTPS there, and nobody else on the network can reach it
    create_app(predictor, library).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
