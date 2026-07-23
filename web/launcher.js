/* Air Gesture launcher grid.
   Python (src/ui.py LauncherApp) drives it through:
     window.setDwell(action, 0..1)  - hover + dwell progress from the hand cursor
     window.pressCard(action)       - flash on click
   A clicked card sets document.title = "open:<action>" which Python polls. */

const APPS = [
  { action: "youtube",    name: "YouTube",     desc: "Watch videos",  icon: "\u25B6", bg: "#ff4444" },
  { action: "google",     name: "Google",      desc: "Search web",    icon: "G",      bg: "#34a853" },
  { action: "gmail",      name: "Gmail",       desc: "Check email",   icon: "@",      bg: "#ea4335" },
  { action: "maps",       name: "Maps",        desc: "Find places",   icon: "\u2316", bg: "#4285f4" },
  { action: "weather",    name: "Weather",     desc: "Forecast",      icon: "\u2600", bg: "#fbbc05" },
  { action: "news",       name: "News",        desc: "Headlines",     icon: "N",      bg: "#4682b4" },
  { action: "notepad",    name: "Text Editor", desc: "Write notes",   icon: "\u270E", bg: "#28a7bE" },
  { action: "calculator", name: "Calculator",  desc: "Do math",       icon: "=",      bg: "#b04cff" },
  { action: "paint",      name: "Paint",       desc: "Pinch to draw", icon: "\u2710", bg: "#f2a01e" },
  { action: "clock",      name: "Clock",       desc: "Time & timer",  icon: "\u23F1", bg: "#f28c1e" },
];

const grid = document.getElementById("grid");
const cards = {};

APPS.forEach((app, i) => {
  const el = document.createElement("div");
  el.className = "card";
  el.dataset.action = app.action;
  el.style.setProperty("--i", i);           // staggers the gravity drop
  el.innerHTML = `
    <div class="icon" style="background:${app.bg}">${app.icon}</div>
    <div class="name">${app.name}</div>
    <div class="desc">${app.desc}</div>
    <div class="dwell"></div>`;
  /* once landed, drop the animation so the CSS :hover lift can animate */
  el.addEventListener("animationend", (ev) => {
    if (ev.animationName === "gravity-drop") el.classList.add("landed");
  });
  el.addEventListener("click", () => {
    el.classList.add("pressed");
    setTimeout(() => el.classList.remove("pressed"), 320);
    document.title = "open:" + app.action + ":" + Date.now();
  });
  grid.appendChild(el);
  cards[app.action] = el;
});

/* Hover + dwell state pushed from Python every frame. */
window.setDwell = function (action, progress) {
  for (const [key, el] of Object.entries(cards)) {
    const on = key === action;
    el.classList.toggle("hover", on);
    el.querySelector(".dwell").style.width =
      on ? Math.round(progress * 100) + "%" : "0%";
  }
};

window.pressCard = function (action) {
  const el = cards[action];
  if (!el) return;
  el.classList.add("pressed");
  setTimeout(() => el.classList.remove("pressed"), 320);
};

/* Entrance VFX gate: Python calls replayEntrance() once its first frame is
   visible; a timer fallback makes sure the cards never stay hidden. */
window.replayEntrance = function () {
  document.body.classList.remove("warmup");
};
setTimeout(window.replayEntrance, 3000);

/* live clock */
function tick() {
  const d = new Date();
  document.getElementById("clock").textContent =
    String(d.getHours()).padStart(2, "0") + ":" +
    String(d.getMinutes()).padStart(2, "0");
}
tick();
setInterval(tick, 10000);
