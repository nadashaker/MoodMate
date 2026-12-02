"""Video library for the web app: turns content.json (playlists + single videos) into video lists per emotion.

Videos come from YouTube's public feeds (no API key): a playlist feed lists its latest ~15 videos, and
oEmbed gives a single video's title and channel. Results are cached in .cache/videos.json for a day,
and the cache is used as it is when the computer is offline.
"""
from __future__ import annotations

import html
import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from ..config import CACHE_DIR

CONTENT = Path(__file__).parent / "content.json"
CACHE = CACHE_DIR / "videos.json"
MAX_AGE = 24 * 3600
UA = {"User-Agent": "Mozilla/5.0 (MoodMate)"}


def _get(url: str) -> str:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=20) as r:
        return r.read().decode("utf-8")


def fetch_playlist(pid: str) -> list[dict]:
    xml = _get(f"https://www.youtube.com/feeds/videos.xml?playlist_id={pid}")
    out = []
    for entry in re.findall(r"<entry>(.*?)</entry>", xml, flags=re.S):
        vid = re.search(r"<yt:videoId>(.*?)</yt:videoId>", entry)
        title = re.search(r"<media:title>(.*?)</media:title>", entry, flags=re.S)
        author = re.search(r"<author>\s*<name>(.*?)</name>", entry, flags=re.S)
        if vid and title:
            out.append({"id": vid.group(1), "title": html.unescape(title.group(1)).strip(),
                        "channel": html.unescape(author.group(1)) if author else ""})
    return out


def fetch_video(vid: str) -> dict | None:
    try:
        j = json.loads(_get(f"https://www.youtube.com/oembed?format=json&url=https://www.youtube.com/watch?v={vid}"))
    except urllib.error.HTTPError:  # 401/403: embedding not allowed, 404: removed
        return None
    return {"id": vid, "title": j.get("title", ""), "channel": j.get("author_name", "")}


class VideoLibrary:
    def __init__(self) -> None:
        self.content = json.loads(CONTENT.read_text(encoding="utf-8"))
        self.cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
        self.lock = threading.Lock()

    def refresh(self, force: bool = False) -> None:
        """Download sources that are missing or older than a day. Failures keep the old cached copy."""
        now = time.time()
        for emotion, spec in self.content.items():
            if emotion.startswith("_"):
                continue
            for src in spec.get("sources", []):
                key = f"playlist:{src['playlist']}" if "playlist" in src else f"video:{src['video']}"
                old = self.cache.get(key)  # entries: {"time", "videos"}; "blocked" holds unplayable ids
                if old and not force and now - old["time"] < MAX_AGE:
                    continue
                try:
                    if "playlist" in src:
                        videos = fetch_playlist(src["playlist"])
                    else:
                        v = fetch_video(src["video"])
                        videos = [v] if v else []
                except Exception as e:  # offline, timeout...
                    print(f"[videos] could not refresh {key}: {e}")
                    continue
                with self.lock:
                    self.cache[key] = {"time": now, "videos": videos}
        with self.lock:
            CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def refresh_in_background(self) -> None:
        threading.Thread(target=self.refresh, daemon=True).start()

    def videos_for(self, emotion: str) -> list[dict]:
        spec = self.content.get(emotion, {})
        seen, out = set(), []
        with self.lock:
            for src in spec.get("sources", []):
                key = f"playlist:{src['playlist']}" if "playlist" in src else f"video:{src['video']}"
                for v in self.cache.get(key, {}).get("videos", []):
                    if v["id"] not in seen:
                        seen.add(v["id"])
                        out.append(v)
        return out

    def block(self, vid: str) -> None:
        """Remember a video that cannot play inside the page (its owner disabled embedding)."""
        with self.lock:
            blocked = self.cache.setdefault("blocked", [])
            if vid not in blocked:
                blocked.append(vid)
                CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")

    def pick(self, emotion: str, n: int, exclude: set[str]) -> list[dict]:
        """n random videos for the emotion that the child has not been shown yet (repeats once all are used)."""
        blocked = set(self.cache.get("blocked", []))
        pool = [v for v in self.videos_for(emotion) if v["id"] not in blocked]
        fresh = [v for v in pool if v["id"] not in exclude]
        random.shuffle(fresh)
        if len(fresh) < n:  # everything shown already: allow repeats
            rest = [v for v in pool if v not in fresh]
            random.shuffle(rest)
            fresh += rest
        return fresh[:n]

    def info(self) -> dict:
        """Per-emotion texts for the page (without the source lists)."""
        return {e: {k: v for k, v in spec.items() if k != "sources"}
                for e, spec in self.content.items() if not e.startswith("_")}
