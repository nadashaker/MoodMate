// MoodMate for children: a scrolling video feed that adapts to how the child feels.
//
// The webcam frames go to the local server (/api/predict), which returns emotion probabilities.
// The normal feed is "Learning time" (Neutral). When another emotion stays on the child's face for
// 2 seconds, a pop-up appears and a section of matching videos is slotted into the feed where the child is.
// Every 5 seconds the page logs how long each emotion was shown and which video was playing, for the
// parent dashboard (emotion labels only, no pictures).
"use strict";

const COLORS = {
  Angry: "#e0484b", Disgust: "#3f9b4a", Fear: "#9a5bc4", Happy: "#f2b51c",
  Sad: "#3d7fd6", Surprise: "#f07c22", Neutral: "#5b5bd6",
};
const EMOJI = { Angry: "😠", Disgust: "🤢", Fear: "😨", Happy: "😄", Sad: "😢", Surprise: "😲", Neutral: "😐" };
const SMOOTH = 0.5;          // weight of the previous smoothed probabilities (lower = reacts faster)
const MIN_CONF = 0.45;       // smoothed probability needed before an emotion can be confirmed
const HOLD_MS = 2000;        // an emotion must stay on top this long to count
const POPUP_COOLDOWN = 60e3; // the same emotion pops up again at most once a minute
const TOAST_MS = 12000;
const LOG_MS = 5000;
const SEND_WIDTH = 640;

const $ = (id) => document.getElementById(id);
const video = $("video");
const send = document.createElement("canvas"), sctx = send.getContext("2d");

let EMOTIONS = [], CONTENT = {};
let running = false, stream = null, watchSession = null;
let ema = null, candidate = null, candidateSince = 0, confirmed = null;
let feedEmotion = "Neutral", loading = false;
const shown = new Set(), lastPopup = {};
let pending = {}, lastT = 0;       // milliseconds per emotion since the last log
let player = null, playingCard = null, nowPlaying = null, sectionCount = 0;

// ---------------------------------------------------------------- setup
async function init() {
  const info = await (await fetch("/api/info")).json();
  EMOTIONS = info.emotions;
  CONTENT = info.content;
  setMode("Neutral");
  await loadMore();
  new IntersectionObserver((entries) => {
    if (entries.some((en) => en.isIntersecting)) loadMore();
  }, { rootMargin: "800px" }).observe($("sentinel"));
  setInterval(tickBreathing, 250);
}

async function startWatching(withCamera) {
  $("start-screen").hidden = true;
  if (!watchSession) {
    watchSession = (await (await api("/api/session/start", {})).json()).session;
    setInterval(sendLog, LOG_MS);
  }
  if (withCamera) startCamera(); else cameraOff();
}

async function startCamera() {
  if (running) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
  } catch (e) {
    cameraOff();
    $("cam").title = "Camera blocked. Allow the camera for this page (camera icon in the address bar), then tap 📷.";
    return;
  }
  video.srcObject = stream;
  await video.play();
  running = true;
  $("cam").classList.remove("off");
  $("cam").title = "MoodMate is looking at how you feel";
  $("cam-badge").textContent = EMOJI[confirmed || "Neutral"];
  loop();
}

// Without the camera the feed stays on learning videos; the 📷 bubble turns the camera on.
function cameraOff() {
  $("cam").classList.add("off");
  $("cam").title = "Tap to turn the camera on";
  $("cam-badge").textContent = "📷";
}

// ---------------------------------------------------------------- logging for the parent dashboard
function api(path, body) {
  return fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => { if (r.status === 401) location.href = "/kids"; return r; });
}

function sendLog() {
  const seconds = {};
  for (const [e, ms] of Object.entries(pending)) seconds[e] = ms / 1000;
  pending = {};
  api("/api/log", { seconds, confirmed, video: nowPlaying }).catch(() => {});
}

// ---------------------------------------------------------------- feed
async function fetchVideos(emotion, n) {
  const res = await api("/api/feed", { emotion, n, exclude: [...shown] });
  const { videos } = await res.json();
  videos.forEach((v) => shown.add(v.id));
  return videos;
}

async function loadMore() {
  if (loading) return;
  loading = true;
  try {
    const vids = await fetchVideos(feedEmotion, 6);
    vids.forEach((v) => $("feed").appendChild(videoCard(v, feedEmotion)));
  } finally {
    loading = false;
  }
}

// group: "feed" for the normal feed, or the id of the mood section a card belongs to
function videoCard(v, emotion, group = "feed") {
  const card = document.createElement("article");
  card.className = "video" + (emotion !== "Neutral" ? " mood" : "");
  card.style.setProperty("--c", COLORS[emotion]);
  card.dataset.id = v.id;
  card.dataset.title = v.title;
  card.dataset.emotion = emotion;
  card.dataset.group = group;
  card.innerHTML = `
    <div class="player">
      <img loading="lazy" alt="" src="https://i.ytimg.com/vi/${encodeURIComponent(v.id)}/hqdefault.jpg">
      <button class="play" aria-label="Play ${escapeHtml(v.title)}"><span>▶</span></button>
    </div>
    <div class="video-info">
      <div class="video-title">${escapeHtml(v.title)}</div>
      <div class="video-channel">${escapeHtml(v.channel)}</div>
    </div>`;
  card.querySelector(".play").addEventListener("click", () => play(card));
  return card;
}

// Plays inside the card (YouTube's privacy-enhanced player). Only one video plays at a time.
function play(card) {
  stopPlaying();
  const box = card.querySelector(".player");
  const holder = document.createElement("div");
  holder.className = "yt";
  box.appendChild(holder);
  playingCard = card;
  const info = { id: card.dataset.id, title: card.dataset.title };
  if (watchSession) api("/api/event", { type: "video", video: info, emotion: confirmed }).catch(() => {});
  if (window.YT && YT.Player) {
    player = new YT.Player(holder, {
      videoId: card.dataset.id,
      host: "https://www.youtube-nocookie.com",
      playerVars: { autoplay: 1, rel: 0, modestbranding: 1, playsinline: 1 },
      events: {
        onError: () => cantPlay(card),
        // the parent dashboard links moods to a video only while it is actually playing
        onStateChange: (ev) => { nowPlaying = ev.data === YT.PlayerState.PLAYING ? info : null; },
      },
    });
  } else {  // YouTube's player script did not load: plain embed
    holder.outerHTML = `<iframe class="yt" allow="autoplay; encrypted-media; picture-in-picture" allowfullscreen
      src="https://www.youtube-nocookie.com/embed/${encodeURIComponent(card.dataset.id)}?autoplay=1&rel=0&playsinline=1"></iframe>`;
    nowPlaying = info;
  }
}

function stopPlaying() {
  if (player && player.destroy) player.destroy();
  player = null;
  nowPlaying = null;
  if (playingCard) playingCard.querySelectorAll(".yt").forEach((el) => el.remove());
  playingCard = null;
}

// Some videos do not allow playing outside YouTube: say so and swap in another one.
async function cantPlay(card) {
  stopPlaying();
  card.querySelector(".player").insertAdjacentHTML("beforeend",
    `<div class="cant-play">This video can't play here. Finding another one…</div>`);
  api("/api/blocked", { id: card.dataset.id });  // the server never offers this video again
  const emotion = card.dataset.emotion;
  const [next] = await fetchVideos(emotion, 1);
  setTimeout(() => (next ? card.replaceWith(videoCard(next, emotion, card.dataset.group)) : card.remove()), 1200);
}

// Where to slot a new mood section: after what the child is looking at (the playing video, or the first
// item still visible below the header), but never in the middle of another mood section and its videos.
function insertionPoint() {
  const items = [...document.querySelectorAll("#feed > *")];
  let anchor = playingCard || items.find((c) => c.getBoundingClientRect().bottom > 120) || items[items.length - 1];
  if (!anchor) return null;
  const g = anchor.dataset.group;
  if (g && g !== "feed") {
    while (anchor.nextElementSibling && anchor.nextElementSibling.dataset.group === g) anchor = anchor.nextElementSibling;
  }
  return anchor;
}

async function insertMoodSection(emotion) {
  const c = CONTENT[emotion];
  const group = `mood-${++sectionCount}`;
  const section = document.createElement("section");
  section.className = "section";
  section.dataset.group = group;
  section.style.setProperty("--c", COLORS[emotion]);
  section.innerHTML = `<div class="section-head"><span class="section-icon">${c.icon}</span>
    <div><h2>${escapeHtml(c.goal)}</h2><p>${escapeHtml(c.message)}</p></div></div>`;
  if (c.activity === "breathing") {
    section.appendChild($("breathe-tpl").content.cloneNode(true));
    section.querySelector(".bubble span").dataset.t0 = performance.now();
  }
  const vids = await fetchVideos(emotion, 4);
  const frag = document.createDocumentFragment();
  frag.appendChild(section);
  vids.forEach((v) => frag.appendChild(videoCard(v, emotion, group)));
  const anchor = insertionPoint();
  if (anchor) anchor.after(frag); else $("feed").prepend(frag);
  return section;
}

// ---------------------------------------------------------------- mood
function setMode(e) {
  const c = CONTENT[e] || CONTENT.Neutral;
  $("mode-icon").textContent = c.icon;
  $("mode-text").textContent = c.goal;
  document.documentElement.style.setProperty("--mood", COLORS[e]);
  if (running) $("cam-badge").textContent = EMOJI[e];
}

async function onConfirmed(e, now) {
  confirmed = e;
  feedEmotion = e;
  setMode(e);
  if (e === "Neutral") return;  // neutral = the normal learning feed, no pop-up
  if (now - (lastPopup[e] ?? -Infinity) < POPUP_COOLDOWN) return;
  lastPopup[e] = now;
  api("/api/event", { type: "popup", emotion: e, video: nowPlaying }).catch(() => {});
  const section = await insertMoodSection(e);
  showToast(e, section);
}

let toastTimer = null;
function showToast(e, section) {
  const c = CONTENT[e];
  const t = $("toast");
  t.style.setProperty("--c", COLORS[e]);
  $("toast-icon").textContent = c.icon;
  $("toast-title").textContent = c.goal;
  $("toast-msg").textContent = c.message;
  $("toast-go").onclick = () => { section.scrollIntoView({ behavior: "smooth", block: "start" }); t.hidden = true; };
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), TOAST_MS);
}

function tickBreathing() {
  const now = performance.now();
  document.querySelectorAll(".bubble span").forEach((s) => {
    s.textContent = ((now - Number(s.dataset.t0 || 0)) % 8000) < 4000 ? "Breathe in" : "Breathe out";
  });
}

// ---------------------------------------------------------------- camera loop
async function loop() {
  while (running) {
    const w = video.videoWidth, h = video.videoHeight;
    const scale = Math.min(1, SEND_WIDTH / w);
    send.width = Math.round(w * scale); send.height = Math.round(h * scale);
    sctx.save();
    sctx.translate(send.width, 0); sctx.scale(-1, 1);  // mirrored, like the preview
    sctx.drawImage(video, 0, 0, send.width, send.height);
    sctx.restore();
    const blob = await new Promise((r) => send.toBlob(r, "image/jpeg", 0.85));
    let res;
    try {
      const r = await fetch("/api/predict", { method: "POST", body: blob });
      if (r.status === 401) { location.href = "/kids"; return; }
      res = await r.json();
    } catch (e) {
      await new Promise((r) => setTimeout(r, 1000));
      continue;
    }
    update(res, performance.now());
  }
}

function update(res, now) {
  const dt = lastT ? Math.min(now - lastT, 2000) : 0;
  lastT = now;
  if (!res.face) {
    ema = null; candidate = null;
    return;
  }
  const p = res.probs;
  ema = ema ? ema.map((v, i) => SMOOTH * v + (1 - SMOOTH) * p[i]) : p.slice();
  const top = ema.indexOf(Math.max(...ema));
  const topE = EMOTIONS[top];
  pending[topE] = (pending[topE] || 0) + dt;  // time shown per emotion, for the parent dashboard

  if (ema[top] >= MIN_CONF) {
    if (candidate !== topE) { candidate = topE; candidateSince = now; }
    if (now - candidateSince >= HOLD_MS && confirmed !== candidate) onConfirmed(candidate, now);
  } else {
    candidate = null;
  }
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------------------------------------------------------------- wiring
$("start").addEventListener("click", () => startWatching(true));
$("start-nocam").addEventListener("click", () => startWatching(false));
$("cam").addEventListener("click", () => { if (!running) startCamera(); });
$("cam").addEventListener("keydown", (ev) => { if ((ev.key === "Enter" || ev.key === " ") && !running) startCamera(); });
$("toast-close").addEventListener("click", () => ($("toast").hidden = true));
// closing the tab ends the session, so the parent dashboard stops showing "watching now"
window.addEventListener("pagehide", () => { if (watchSession) { sendLog(); navigator.sendBeacon("/api/session/end"); } });
init().then(() => { if (new URLSearchParams(location.search).has("autostart")) startWatching(true); });
