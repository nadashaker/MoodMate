// Parent dashboard: live status of each child, and per-session mood history.
"use strict";

const Dashboard = (() => {
  const COLORS = {
    Angry: "#e0484b", Disgust: "#3f9b4a", Fear: "#9a5bc4", Happy: "#f2b51c",
    Sad: "#3d7fd6", Surprise: "#f07c22", Neutral: "#8e93a8",
  };
  const EMOJI = { Angry: "😠", Disgust: "🤢", Fear: "😨", Happy: "😄", Sad: "😢", Surprise: "😲", Neutral: "😐" };
  const FEEL = { Angry: "angry", Disgust: "disgusted", Fear: "scared", Happy: "happy", Sad: "sad", Surprise: "surprised", Neutral: "calm" };
  let EMOTIONS = Object.keys(COLORS);

  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const dur = (s) => (s < 60 ? `${Math.round(s)} s` : s < 3600 ? `${Math.round(s / 60)} min` : `${(s / 3600).toFixed(1)} h`);
  const time = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  const day = (t) => new Date(t * 1000).toLocaleDateString([], { weekday: "long", day: "numeric", month: "short" });
  const top = (sec) => Object.keys(sec || {}).sort((a, b) => sec[b] - sec[a])[0];

  // Stacked bar: share of time in each emotion, biggest labelled.
  function moodbar(sec) {
    const total = Object.values(sec || {}).reduce((a, b) => a + b, 0);
    if (!total) return `<span class="empty">No data</span>`;
    return EMOTIONS.filter((e) => sec[e] > 0).map((e) => {
      const p = (sec[e] / total) * 100;
      return `<span style="width:${p}%;background:${COLORS[e]}" title="${e}: ${dur(sec[e])} (${p.toFixed(0)}%)">${p >= 14 ? EMOJI[e] + " " + p.toFixed(0) + "%" : ""}</span>`;
    }).join("");
  }

  function legend() {
    const el = document.getElementById("legend");
    if (el) el.innerHTML = EMOTIONS.map((e) => `<li><span style="background:${COLORS[e]}"></span>${EMOJI[e]} ${e}</li>`).join("");
  }

  // ---------------------------------------------------------------- overview (live)
  async function overview() {
    const draw = async () => {
      const r = await fetch("/api/parent/overview");
      if (r.status === 401) return location.reload();
      const data = await r.json();
      EMOTIONS = data.emotions;
      for (const c of data.children) {
        const card = document.querySelector(`.kid-card[data-id="${c.id}"]`);
        if (!card) continue;
        const live = c.live;
        card.classList.toggle("live", !!live);
        card.querySelector("[data-status]").innerHTML = live
          ? `<span class="dot"></span> Watching now`
          : "Not watching";
        const now = card.querySelector("[data-now]");
        now.hidden = !live;
        if (live) {
          now.innerHTML = `<div class="now-feel" style="--c:${COLORS[live.emotion] || "#8e93a8"}">
              ${live.emotion ? `${EMOJI[live.emotion]} Feeling <b>${FEEL[live.emotion]}</b>` : "Looking for a face…"}</div>
            <div class="now-video">${live.video_title ? `▶ ${esc(live.video_title)}` : "Scrolling the feed"}</div>`;
        }
        const total = Object.values(c.seconds).reduce((a, b) => a + b, 0);
        card.querySelector("[data-today]").innerHTML = total
          ? moodbar(c.seconds) : `<span class="empty">No watching yet today</span>`;
      }
    };
    await draw();
    setInterval(draw, 4000);
  }

  // ---------------------------------------------------------------- one child's sessions
  function timelineSvg(s) {
    const t0 = s.started, t1 = Math.max(s.ended, t0 + 1), W = 1000;
    const pts = s.timeline;
    const rects = pts.map((p, i) => {
      if (!p.emotion) return "";
      const a = i ? pts[i - 1].t : t0, b = p.t;
      const x = ((a - t0) / (t1 - t0)) * W, w = Math.max(1, ((b - a) / (t1 - t0)) * W);
      return `<rect x="${x.toFixed(1)}" y="0" width="${(w + 0.5).toFixed(1)}" height="28" fill="${COLORS[p.emotion]}"><title>${time(b)}: ${p.emotion}</title></rect>`;
    }).join("");
    const pops = s.popups.map((p) => {
      const x = ((p.t - t0) / (t1 - t0)) * W;
      return `<g><line x1="${x}" x2="${x}" y1="0" y2="36" stroke="currentColor" stroke-width="2"/><title>${time(p.t)}: ${p.emotion} videos popped up</title></g>`;
    }).join("");
    return `<svg class="timeline" viewBox="0 0 ${W} 36" preserveAspectRatio="none" role="img" aria-label="Mood over the session">${rects}${pops}</svg>
      <div class="axis"><span>${time(t0)}</span><span>${time(t1)}</span></div>`;
  }

  function sessionCard(s) {
    const total = Object.values(s.seconds).reduce((a, b) => a + b, 0);
    const main = top(s.seconds);
    const vids = s.videos.map((v) => {
      const vt = Object.values(v.seconds).reduce((a, b) => a + b, 0), m = top(v.seconds);
      return `<tr>
        <td><img src="https://i.ytimg.com/vi/${encodeURIComponent(v.id)}/mqdefault.jpg" alt="" loading="lazy"></td>
        <td><div class="v-title">${esc(v.title)}</div><div class="muted small">watched ${dur(vt)} · mostly ${m ? EMOJI[m] + " " + FEEL[m] : "?"}</div></td>
        <td class="v-bar"><div class="moodbar slim">${moodbar(v.seconds)}</div></td></tr>`;
    }).join("");
    const pops = s.popups.length
      ? s.popups.map((p) => `<li>${time(p.t)}: looked ${FEEL[p.emotion]} ${EMOJI[p.emotion]}, so MoodMate suggested ${p.emotion === "Angry" ? "calm-down" : p.emotion === "Sad" ? "cheer-up" : p.emotion === "Fear" ? "brave" : p.emotion === "Happy" ? "creative" : p.emotion === "Surprise" ? "explore" : "fresh-start"} videos</li>`).join("")
      : "<li>No pop-ups: mostly calm learning time</li>";
    return `<article class="session ${s.live ? "live" : ""}">
      <div class="session-head">
        <div><h2>${day(s.started)}, ${time(s.started)} to ${time(s.ended)}</h2>
          <p class="muted">${dur(s.ended - s.started)} · mostly ${main ? EMOJI[main] + " " + FEEL[main] : "no face seen"} · ${s.videos.length} video${s.videos.length === 1 ? "" : "s"}</p></div>
        ${s.live ? `<span class="badge"><span class="dot"></span> Watching now</span>` : ""}
      </div>
      <h3>Mood during the session</h3>
      ${total ? timelineSvg(s) : `<p class="muted">No face was seen in this session.</p>`}
      <h3>Overall</h3>
      <div class="moodbar">${moodbar(s.seconds)}</div>
      <h3>How they felt during each video</h3>
      ${vids ? `<table class="videos">${vids}</table>` : `<p class="muted">No videos played (only scrolling).</p>`}
      <h3>Pop-ups</h3>
      <ul class="pops">${pops}</ul>
    </article>`;
  }

  async function child(id) {
    legend();
    const draw = async () => {
      const r = await fetch(`/api/parent/child/${id}/sessions`);
      if (r.status === 401) return location.reload();
      const data = await r.json();
      EMOTIONS = data.emotions;
      document.getElementById("sessions").innerHTML = data.sessions.length
        ? data.sessions.map(sessionCard).join("")
        : `<p class="muted">No watching sessions yet.</p>`;
      return data.sessions.some((s) => s.live);
    };
    const live = await draw();
    setInterval(draw, live ? 5000 : 30000);
  }

  return { overview, child };
})();
