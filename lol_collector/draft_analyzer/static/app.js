// Draft Studio front end.
// Renders draft state locally and shows ONLY statistics returned by /api/analyze.
"use strict";

const $ = (sel) => document.querySelector(sel);
const ESC = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ESC[c]);
const pct = (v, d = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);
const num = (v) => (v === null || v === undefined ? "—" : Number(v).toLocaleString());
const gold = (v) => (v === null || v === undefined ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(Math.round(v)).toLocaleString()}g`);
const compact = (v) => new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 }).format(v);
const ARCH_COLORS = {
  Engage: "#e8a15a", Poke: "#2dd4bf", Scaling: "#b48cff", "Split push": "#4cc38a", Mixed: "#8b8b96", Balanced: "#4b4b56",
};

// ── Icons ──────────────────────────────────────────────────────────────────
// Local stroke icons (24×24, currentColor) so the UI needs no emoji or remote icon assets.
const ICON_PATHS = {
  top: '<rect x="3" y="3" width="18" height="18" rx="3" class="faint"/><path d="M6.5 17.5V6.5h11"/>',
  mid: '<rect x="3" y="3" width="18" height="18" rx="3" class="faint"/><path d="M6.5 17.5l11-11"/>',
  bot: '<rect x="3" y="3" width="18" height="18" rx="3" class="faint"/><path d="M6.5 17.5h11v-11"/>',
  all: '<rect x="4" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="4" width="6.5" height="6.5" rx="1.5"/><rect x="4" y="13.5" width="6.5" height="6.5" rx="1.5"/><rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.5"/>',
  random: '<rect x="4" y="4" width="16" height="16" rx="3.5"/><circle cx="9" cy="9" r="1.1" class="dot"/><circle cx="15" cy="15" r="1.1" class="dot"/><circle cx="15" cy="9" r="1.1" class="dot"/><circle cx="9" cy="15" r="1.1" class="dot"/>',
  swap: '<path d="M4 8h14l-3.5-3.5M20 16H6l3.5 3.5"/>',
  clear: '<path d="M4 12a8 8 0 1 0 2.4-5.7L4 8.5"/><path d="M4 4v4.5h4.5"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5.5"/><circle cx="12" cy="7.8" r="1" class="dot"/>',
  close: '<path d="M7 7l10 10M17 7L7 17"/>',
  chevron: '<path d="M7 10l5 5 5-5"/>',
  check: '<path d="M5.5 12.5l4 4 9-9"/>',
};
// In-game position icons (filled, 34×34). © Riot Games, from CommunityDragon
// (rcp-fe-lol-static-assets/svg/position-*.svg); used under Riot's
// "Legal Jibber Jabber" fan-content policy.
const RIOT_ICON_PATHS = {
  jng: "M25,3c-2.128,3.3-5.147,6.851-6.966,11.469A42.373,42.373,0,0,1,20,20a27.7,27.7,0,0,1,1-3C21,12.023,22.856,8.277,25,3ZM13,20c-1.488-4.487-4.76-6.966-9-9,3.868,3.136,4.422,7.52,5,12l3.743,3.312C14.215,27.917,16.527,30.451,17,31c4.555-9.445-3.366-20.8-8-28C11.67,9.573,13.717,13.342,13,20Zm8,5a15.271,15.271,0,0,1,0,2l4-4c0.578-4.48,1.132-8.864,5-12C24.712,13.537,22.134,18.854,21,25Z",
  sup: "M26,13c3.535,0,8-4,8-4H23l-3,3,2,7,5-2-3-4h2ZM22,5L20.827,3H13.062L12,5l5,6Zm-5,9-1-1L13,28l4,3,4-3L18,13ZM11,9H0s4.465,4,8,4h2L7,17l5,2,2-7Z",
};

const icon = (name, cls = "icon") => RIOT_ICON_PATHS[name]
  ? `<svg class="${cls} icon-fill" viewBox="0 0 34 34" aria-hidden="true" focusable="false"><path fill-rule="evenodd" d="${RIOT_ICON_PATHS[name]}"/></svg>`
  : `<svg class="${cls}" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${ICON_PATHS[name] || ""}</svg>`;

let BOOT = null;
const state = {
  blue: {}, red: {},
  active: { side: "blue", role: "top" },
  roleFilter: "top",
  mode: "", patch: "",
  showNeural: false,
  analysis: null,
};
const lift = (v) => (v === null || v === undefined ? "—" : `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)} pts`);
let requestSeq = 0;
let inflight = null;
let debounceTimer = null;

// ── Helpers ────────────────────────────────────────────────────────────────
function emptyTeam() { return Object.fromEntries(BOOT.roles.map((r) => [r, ""])); }
function takenSet() { return new Set([...Object.values(state.blue), ...Object.values(state.red)].filter(Boolean)); }
function sideLabel(side) { return side === "blue" ? "Blue" : "Red"; }
function poolEntry(role, champ) { return BOOT.poolIndex[role][champ]; }

function monogram(name) {
  const initials = (name || "?").split(/[\s'&.]+/).filter(Boolean).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"><rect width="64" height="64" rx="8" fill="#26262c"/><text x="32" y="40" text-anchor="middle" fill="#d8b86a" font-family="sans-serif" font-weight="700" font-size="22">${initials}</text></svg>`;
  return "data:image/svg+xml;utf8," + encodeURIComponent(svg);
}

function portrait(name, cls = "portrait") {
  const meta = BOOT.champMeta[name] || {};
  return `<img class="${cls}" src="${esc(meta.image || monogram(name))}" data-champ="${esc(name)}" alt="" loading="lazy">`;
}

// Image fallback chain: Data Dragon → CommunityDragon → monogram.
document.addEventListener("error", (ev) => {
  const img = ev.target;
  if (!(img instanceof HTMLImageElement) || !img.dataset.champ) return;
  const meta = BOOT.champMeta[img.dataset.champ] || {};
  if (!img.dataset.fb && meta.fallback_image) {
    img.dataset.fb = "1";
    img.src = meta.fallback_image;
  } else if (img.dataset.fb !== "2") {
    img.dataset.fb = "2";
    img.src = monogram(img.dataset.champ);
  }
}, true);

// ── Custom dropdown ────────────────────────────────────────────────────────
// Replaces a native <select> visually. The hidden <select> stays the source of
// truth: choosing an option sets its value and dispatches "change", so normal
// listeners keep working. Implements the WAI-ARIA select-only combobox pattern.
let ddCount = 0;
let openDropdown = null;

function enhanceSelect(select) {
  const id = `dd-${++ddCount}`;
  const wrap = document.createElement("div");
  wrap.className = "dd";
  select.before(wrap);
  wrap.append(select);
  select.classList.add("dd-native");
  select.tabIndex = -1;
  select.setAttribute("aria-hidden", "true");

  const trigger = document.createElement("button");
  trigger.type = "button";
  trigger.className = "dd-trigger";
  trigger.setAttribute("role", "combobox");
  trigger.setAttribute("aria-haspopup", "listbox");
  trigger.setAttribute("aria-expanded", "false");
  trigger.setAttribute("aria-controls", `${id}-list`);
  const labelledBy = select.getAttribute("aria-labelledby");
  if (labelledBy) trigger.setAttribute("aria-labelledby", `${labelledBy} ${id}-value`);
  else trigger.setAttribute("aria-label", select.getAttribute("aria-label") || "");
  trigger.innerHTML = `<span class="dd-value" id="${id}-value"></span>${icon("chevron", "icon dd-chevron")}`;

  const menu = document.createElement("ul");
  menu.className = "dd-menu";
  menu.id = `${id}-list`;
  menu.setAttribute("role", "listbox");
  menu.tabIndex = -1;
  wrap.append(trigger, menu);

  const options = [...select.options];
  const choices = options.map((o, i) => i).filter((i) => !options[i].hidden); // menu row -> option index
  menu.innerHTML = choices.map((oi, k) =>
    `<li class="dd-option" role="option" id="${id}-opt-${k}" data-index="${k}">
      <span class="dd-option-label">${esc(options[oi].textContent)}</span>${icon("check", "icon dd-check")}</li>`).join("");
  const items = [...menu.children];
  let active = -1;
  let typed = "";
  let typedTimer = null;

  function sync() {
    const i = select.selectedIndex;
    const valueEl = trigger.querySelector(".dd-value");
    valueEl.textContent = i >= 0 ? options[i].textContent : "";
    trigger.classList.toggle("placeholder", select.value === "");
    items.forEach((li, k) => li.setAttribute("aria-selected", String(choices[k] === i)));
  }

  // Scroll only the menu (scrollIntoView could also scroll the page).
  function reveal(li, center = false) {
    const top = li.offsetTop, h = li.offsetHeight;
    if (center) menu.scrollTop = top - (menu.clientHeight - h) / 2;
    else if (top < menu.scrollTop) menu.scrollTop = top;
    else if (top + h > menu.scrollTop + menu.clientHeight) menu.scrollTop = top + h - menu.clientHeight;
  }

  function setActive(i, center = false) {
    active = Math.max(0, Math.min(items.length - 1, i));
    items.forEach((li, j) => li.classList.toggle("active", j === active));
    trigger.setAttribute("aria-activedescendant", items[active].id);
    reveal(items[active], center);
  }

  function open() {
    if (openDropdown && openDropdown !== api) openDropdown.close(false);
    openDropdown = api;
    wrap.classList.add("open");
    trigger.setAttribute("aria-expanded", "true");
    // Keep the menu inside the viewport.
    wrap.classList.remove("align-right");
    const r = trigger.getBoundingClientRect();
    if (r.left + Math.max(menu.offsetWidth, r.width) > window.innerWidth - 8) wrap.classList.add("align-right");
    setActive(Math.max(0, choices.indexOf(select.selectedIndex)), true);
  }

  function close(focusTrigger = true) {
    if (!wrap.classList.contains("open")) return;
    wrap.classList.remove("open");
    trigger.setAttribute("aria-expanded", "false");
    trigger.removeAttribute("aria-activedescendant");
    if (openDropdown === api) openDropdown = null;
    if (focusTrigger) trigger.focus();
  }

  function choose(k) {
    const i = choices[k];
    const changed = select.selectedIndex !== i;
    select.selectedIndex = i;
    if (changed) select.dispatchEvent(new Event("change", { bubbles: true }));
    sync(); // the change handler may reset the value (e.g. presets)
    close();
  }

  trigger.addEventListener("click", () => (wrap.classList.contains("open") ? close() : open()));
  menu.addEventListener("mousedown", (ev) => ev.preventDefault()); // keep focus on the trigger
  menu.addEventListener("click", (ev) => {
    const li = ev.target.closest(".dd-option");
    if (li) choose(Number(li.dataset.index));
  });
  menu.addEventListener("mousemove", (ev) => {
    const li = ev.target.closest(".dd-option");
    if (li && Number(li.dataset.index) !== active) setActive(Number(li.dataset.index));
  });
  trigger.addEventListener("keydown", (ev) => {
    const isOpen = wrap.classList.contains("open");
    const keys = {
      ArrowDown: () => (isOpen ? setActive(active + 1) : open()),
      ArrowUp: () => (isOpen ? setActive(active - 1) : open()),
      Home: () => isOpen && setActive(0),
      End: () => isOpen && setActive(items.length - 1),
      PageDown: () => isOpen && setActive(active + 8),
      PageUp: () => isOpen && setActive(active - 8),
      Enter: () => (isOpen ? choose(active) : open()),
      " ": () => (isOpen ? choose(active) : open()),
      Escape: () => close(),
    };
    if (keys[ev.key]) {
      if (ev.key !== "Escape" || isOpen) ev.preventDefault();
      keys[ev.key]();
    } else if (ev.key === "Tab") {
      close(false);
    } else if (ev.key.length === 1 && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
      // Type-ahead: jump to the first option starting with the typed text.
      typed += ev.key.toLowerCase();
      clearTimeout(typedTimer);
      typedTimer = setTimeout(() => { typed = ""; }, 600);
      const hit = choices.findIndex((oi) => options[oi].textContent.toLowerCase().startsWith(typed));
      if (hit >= 0) { if (!isOpen) open(); setActive(hit); }
    }
  });

  const api = { close, sync, wrap };
  select.dd = api;
  sync();
}

document.addEventListener("pointerdown", (ev) => {
  if (openDropdown && !openDropdown.wrap.contains(ev.target)) openDropdown.close(false);
});
// Close on width changes only: height changes (mobile URL bar, browser banners)
// fire resize events constantly and would snap the menu shut mid-interaction.
let lastWidth = window.innerWidth;
window.addEventListener("resize", () => {
  if (window.innerWidth !== lastWidth && openDropdown) openDropdown.close(false);
  lastWidth = window.innerWidth;
});

// ── Boot ───────────────────────────────────────────────────────────────────
async function boot() {
  try {
    const res = await fetch("/api/boot");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    BOOT = await res.json();
  } catch (err) {
    $("#data-summary").textContent = `Could not load data (${err.message}). Is the server running?`;
    return;
  }
  BOOT.poolIndex = {};
  BOOT.roles.forEach((r) => {
    BOOT.poolIndex[r] = {};
    BOOT.rolePools[r].forEach(([champ, matches, wr, eligible]) => {
      BOOT.poolIndex[r][champ] = { matches, wr, eligible };
    });
  });

  $("#data-summary").textContent =
    `${num(BOOT.totalMatches)} ranked matches · ${BOOT.patches.length} patches (${BOOT.patches[BOOT.patches.length - 1]}–${BOOT.patches[0]})`;
  $("#min-evidence").textContent = num(BOOT.minEvidence);
  $("#min-role-games").textContent = num(BOOT.minRoleGames);

  const patchSel = $("#sel-patch");
  const minPatch = BOOT.minPatchMatches || 1000;
  patchSel.innerHTML = [`<option value="${esc(BOOT.allPatches)}">All patches</option>`]
    .concat(BOOT.patches.map((p) => {
      const cnt = (BOOT.patchCounts || {})[p] || 0;
      const tag = cnt < minPatch ? " · low sample" : "";
      return `<option value="${esc(p)}">Patch ${esc(p)} · ${compact(cnt)} games${tag}</option>`;
    })).join("");
  $("#sel-mode").innerHTML = BOOT.modes.map((m) => `<option value="${esc(m)}">${esc(m)}</option>`).join("");
  $("#sel-preset").innerHTML += Object.keys(BOOT.presets).map((p) => `<option value="${esc(p)}">${esc(p)}</option>`).join("");
  state.patch = BOOT.allPatches;
  state.mode = BOOT.modes[0];
  if (BOOT.hasNeural) $("#win-neural-wrap").hidden = false;

  document.querySelectorAll("select").forEach(enhanceSelect);
  // Static markup declares icons with data-icon; inject them once.
  document.querySelectorAll("[data-icon]").forEach((el) => el.insertAdjacentHTML("afterbegin", icon(el.dataset.icon)));
  bindEvents();
  loadPreset(Object.keys(BOOT.presets).at(-1));
}

// ── Draft actions ──────────────────────────────────────────────────────────
function firstOpenSlot(from) {
  const order = [];
  BOOT.roles.forEach((r) => { order.push({ side: "blue", role: r }); order.push({ side: "red", role: r }); });
  const start = from ? order.findIndex((s) => s.side === from.side && s.role === from.role) : -1;
  for (let step = 1; step <= order.length; step++) {
    const cand = order[(start + step + order.length) % order.length];
    if (!state[cand.side][cand.role]) return cand;
  }
  return null;
}

function setActive(slot) {
  state.active = slot;
  state.roleFilter = slot.role;
}

function pick(champ) {
  if (!champ || !BOOT.champMeta[champ]) return;
  const { side, role } = state.active;
  const current = state[side][role];
  if (takenSet().has(champ) && champ !== current) return;
  state[side][role] = champ;
  const next = firstOpenSlot(state.active);
  if (next) setActive(next);
  $("#search").value = "";
  update();
}

function clearSlot(side, role) {
  state[side][role] = "";
  setActive({ side, role });
  update();
}

function loadPreset(name) {
  const p = BOOT.presets[name];
  if (!p) return;
  state.blue = { ...emptyTeam(), ...p.blue };
  state.red = { ...emptyTeam(), ...p.red };
  setActive(firstOpenSlot(null) || { side: "blue", role: "top" });
  update();
}

function randomDraft() {
  const used = new Set();
  state.blue = emptyTeam();
  state.red = emptyTeam();
  BOOT.roles.forEach((r) => {
    const pool = BOOT.rolePools[r].filter((e) => e[3]).slice(0, 25).map((e) => e[0]);
    ["blue", "red"].forEach((side) => {
      const options = pool.filter((c) => !used.has(c));
      if (!options.length) return;
      const c = options[Math.floor(Math.random() * options.length)];
      state[side][r] = c;
      used.add(c);
    });
  });
  setActive({ side: "blue", role: "top" });
  update();
}

function swapSides() {
  [state.blue, state.red] = [state.red, state.blue];
  state.active = { ...state.active, side: state.active.side === "blue" ? "red" : "blue" };
  update();
}

function clearDraft() {
  state.blue = emptyTeam();
  state.red = emptyTeam();
  setActive({ side: "blue", role: "top" });
  update();
}

// ── Update cycle ───────────────────────────────────────────────────────────
function update() {
  renderSlots();
  renderPickerHead();
  renderRoleTabs();
  renderGrid();
  scheduleAnalyze();
}

function scheduleAnalyze() {
  clearTimeout(debounceTimer);
  // Invalidate any in-flight response now, so it cannot render stale numbers
  // or clear the loading state while the debounced request is pending.
  const seq = ++requestSeq;
  if (inflight) inflight.abort();
  setStatus("loading", "Updating…");
  debounceTimer = setTimeout(() => analyze(seq), 60);
}

async function analyze(seq) {
  if (seq !== requestSeq) return;
  inflight = new AbortController();
  try {
    const res = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        blue: state.blue, red: state.red,
        active_side: state.active.side, active_role: state.active.role,
        mode: state.mode, patch: state.patch,
      }),
      signal: inflight.signal,
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    if (seq !== requestSeq) return;
    state.analysis = data;
    setStatus("", "");
    renderAnalysis();
  } catch (err) {
    if (err.name === "AbortError" || seq !== requestSeq) return;
    setStatus("error", "Could not reach the analysis server.");
  }
}

function setStatus(kind, text) {
  const el = $("#status");
  el.className = `status ${kind}`;
  el.textContent = text;
}

// ── Rendering: draft ───────────────────────────────────────────────────────
function renderSlots() {
  ["blue", "red"].forEach((side) => {
    let count = 0;
    $(`#${side}-slots`).innerHTML = BOOT.roles.map((role) => {
      const champ = state[side][role];
      const active = state.active.side === side && state.active.role === role;
      const label = BOOT.roleLabels[role];
      if (!champ) {
        return `<li><button type="button" class="slot ${active ? "active" : ""}" data-slot="${side}:${role}" aria-pressed="${active}">
          <span class="portrait role">${icon(role)}</span>
          <div class="slot-body"><div class="slot-role">${esc(label)}</div><div class="slot-name empty">Empty</div></div>
        </button></li>`;
      }
      count++;
      const meta = BOOT.champMeta[champ] || {};
      const entry = poolEntry(role, champ);
      const sub = entry ? `${pct(entry.wr)} · ${compact(entry.matches)} games` : "Rarely played here";
      const subTitle = entry ? `${pct(entry.wr)} win rate over ${num(entry.matches)} ${label} games` : "";
      return `<li><div class="slot ${active ? "active" : ""}" role="button" tabindex="0" data-slot="${side}:${role}" aria-pressed="${active}">
        <div class="slot-splash" style="background-image:url('${esc(meta.splash || "")}')"></div>
        ${portrait(champ)}
        <div class="slot-body"><div class="slot-role">${icon(role, "icon icon-xs")}${esc(label)}</div><div class="slot-name">${esc(champ)}</div><div class="slot-sub" title="${esc(subTitle)}">${esc(sub)}</div></div>
        <button type="button" class="slot-clear" data-clear="${side}:${role}" aria-label="Remove ${esc(champ)}">${icon("close")}</button>
      </div></li>`;
    }).join("");
    $(`#${side}-count`).textContent = `${count}/5`;
  });
}

function renderPickerHead() {
  const { side, role } = state.active;
  $("#picker-target").innerHTML = `<span class="side-${side}">${sideLabel(side)}</span> ${esc(BOOT.roleLabels[role])}`;
  $("#ban-title").textContent = `Ban threats · ${sideLabel(side === "blue" ? "red" : "blue")} open roles`;
}

function renderRoleTabs() {
  const tabs = [["all", "All"], ...BOOT.roles.map((r) => [r, BOOT.roleLabels[r]])];
  $("#role-tabs").innerHTML = tabs.map(([key, label]) =>
    `<button type="button" role="tab" class="role-tab" data-role="${key}" aria-selected="${state.roleFilter === key}">
      ${icon(key)}${esc(label)}</button>`).join("");
}

function fitMap() {
  const a = state.analysis;
  const map = {};
  if (a && a.active.side === state.active.side && a.active.role === state.active.role) {
    a.recommendations.forEach((r) => { map[r.champion] = r; });
  }
  return map;
}

function renderGrid() {
  const query = $("#search").value.trim().toLowerCase();
  const sort = $("#sel-sort").value;
  const role = state.roleFilter === "all" ? state.active.role : state.roleFilter;
  const taken = takenSet();
  const current = state[state.active.side][state.active.role];
  const fits = state.roleFilter === state.active.role ? fitMap() : {};

  let pool;
  if (query) {
    pool = BOOT.champions.filter((c) => c.toLowerCase().includes(query)
      || (BOOT.champMeta[c]?.archetypes || []).some((t) => t.toLowerCase().includes(query)));
  } else if (state.roleFilter === "all") {
    pool = [...BOOT.champions];
  } else {
    pool = BOOT.rolePools[role].filter((e) => e[3]).map((e) => e[0]);
  }

  const stat = (c) => poolEntry(role, c) || { matches: 0, wr: 0 };
  const sorters = {
    az: (a, b) => a.localeCompare(b),
    popular: (a, b) => stat(b).matches - stat(a).matches,
    wr: (a, b) => (stat(b).wr - stat(a).wr) || (stat(b).matches - stat(a).matches),
    fit: (a, b) => ((fits[b]?.score ?? -1) - (fits[a]?.score ?? -1)) || (stat(b).matches - stat(a).matches),
  };
  pool.sort(sorters[sort] || sorters.popular);

  $("#champ-grid").innerHTML = pool.map((c) => {
    const s = poolEntry(role, c);
    let meta = "";
    if (sort === "fit" && fits[c]) meta = `Fit ${fits[c].score}`;
    else if (s) meta = sort === "popular" ? `${num(s.matches)}` : pct(s.wr);
    const disabled = taken.has(c) && c !== current;
    return `<button type="button" class="cell" data-pick="${esc(c)}" ${disabled ? "disabled" : ""} title="${esc(c)}">
      ${portrait(c)}<span class="cell-name">${esc(c)}</span><span class="cell-meta">${esc(meta)}</span></button>`;
  }).join("") || `<p class="empty-note">No champions match. Try the “All” tab.</p>`;
}

// ── Rendering: analysis ────────────────────────────────────────────────────
function renderAnalysis() {
  const a = state.analysis;
  renderWinbar(a);
  renderSuggestions(a);
  renderGrid();
  renderOverview(a);
  renderObjectives(a);
  renderMatchups(a);
  renderCandidates(a);
}

function renderWinbar(a) {
  const wr = a.observed_blue_wr;
  $("#win-blue").textContent = pct(wr);
  $("#win-red").textContent = pct(a.observed_red_wr);
  $("#win-fill").style.width = `${(wr ?? 0.5) * 100}%`;
  const ci = $("#win-ci");
  if (a.ci_low !== null) {
    ci.style.left = `${a.ci_low * 100}%`;
    ci.style.width = `${(a.ci_high - a.ci_low) * 100}%`;
    ci.hidden = false;
  } else {
    ci.hidden = true;
  }
  $("#win-track").setAttribute("aria-label", `Historical blue win rate ${pct(wr)}`);
  if (!a.similar_matches) {
    $("#win-evidence").innerHTML =
      `<span class="warn">No past matches fit ${esc(a.resolved_mode)}.</span> Try Auto or a broader comparison.`;
  } else {
    const warn = a.low_evidence ? ` <span class="warn">· thin evidence</span>` : "";
    $("#win-evidence").innerHTML =
      `${num(a.similar_matches)} comparable matches · ${esc(a.resolved_mode)} · 95% CI ${pct(a.ci_low)}–${pct(a.ci_high)}${warn}`;
  }
  $("#win-neural").textContent = (state.showNeural && a.neural) ? `· ${pct(a.neural.blue_win_prob)} Blue` : "";
}

function suggestionMeta(r) {
  if (r.lane_wr !== null) return `${r.lane_wr}% vs ${r.opp_laner} (${compact(r.lane_matches)})`;
  return `${r.role_wr}% WR · ${compact(r.role_matches)}`;
}

function renderSuggestions(a) {
  const recs = a.recommendations.slice(0, 6);
  $("#rec-list").innerHTML = recs.map((r) => `<li>
    <button type="button" class="suggestion" data-pick="${esc(r.champion)}" data-breakdown="${esc(r.champion)}">
      ${portrait(r.champion)}
      <div class="suggestion-body"><div class="suggestion-name">${esc(r.champion)} <span class="score">${r.score}</span></div>
      <div class="suggestion-meta">${esc(suggestionMeta(r))}</div></div>
    </button></li>`).join("") || `<li class="empty-note">No eligible champions for this role.</li>`;

  $("#ban-list").innerHTML = a.bans.slice(0, 4).map((b) => `<li>
    <div class="suggestion ban" data-breakdown-ban="${esc(b.champion)}">
      ${portrait(b.champion)}
      <div class="suggestion-body"><div class="suggestion-name">${esc(b.champion)} <span class="score">${b.score}</span></div>
      <div class="suggestion-meta">${esc(BOOT.roleLabels[b.role])} · ${b.role_wr}% WR</div></div>
    </div></li>`).join("") || `<li class="empty-note">Enemy roles are all locked.</li>`;
}

function deltaHtml(deltaPts, base) {
  if (deltaPts === null || deltaPts === undefined) return "";
  const cls = deltaPts >= 0 ? "delta-pos" : "delta-neg";
  return `<span class="${cls}">${deltaPts >= 0 ? "+" : "−"}${Math.abs(deltaPts).toFixed(1)} pts</span> vs ${pct(base)} overall`;
}

function renderOverview(a) {
  $("#kpi-wr").textContent = pct(a.observed_blue_wr);
  $("#kpi-wr-sub").innerHTML = deltaHtml(a.wr_delta_pts, a.baseline_wr) || "—";
  $("#kpi-conv").textContent = pct(a.lead_conversion_10);
  $("#kpi-conv-sub").textContent = `Blue ahead at 10 min · ${num(a.lead_conversion_n)} games`;
  $("#kpi-come").textContent = pct(a.comeback_rate_10);
  $("#kpi-come-sub").textContent = `Blue behind at 10 min · ${num(a.comeback_n)} games`;
  $("#kpi-g15").textContent = a.gold_curve_hist ? gold(a.gold_curve_hist[2]) : "—";

  renderGoldChart(a.gold_curve_hist, a.gold_curve_n, (state.showNeural && a.neural) ? a.neural.gold_curve : null);

  $("#ladder-table").innerHTML = `<thead><tr><th>Comparison</th><th class="num">Matches with every pick</th></tr></thead><tbody>${
    a.ladder.map((r) => `<tr><td>${esc(r.mode)}</td><td class="num">${num(r.matches)}</td></tr>`).join("")
  }<tr class="current"><td>Used: ${esc(a.resolved_mode)}</td><td class="num">${num(a.similar_matches)}</td></tr></tbody>`;

  const labels = new Set();
  const mixRow = (side) => {
    const dist = a.arch_dist[side] || {};
    Object.keys(dist).forEach((k) => labels.add(k));
    const segs = Object.entries(dist).sort((x, y) => y[1] - x[1]).map(([k, v]) =>
      `<div class="mix-seg" style="width:${v}%;background:${ARCH_COLORS[k] || "#5f6a80"}" title="${esc(k)} ${v}%">${v >= 12 ? `${Math.round(v)}%` : ""}</div>`).join("");
    return `<div class="mix-row"><span class="${side}-text">${sideLabel(side)}</span><div class="mix-bar">${segs}</div></div>`;
  };
  const rows = mixRow("blue") + mixRow("red");
  $("#arch-mix").innerHTML = rows + `<div class="mix-legend">${[...labels].map((k) =>
    `<span><i style="background:${ARCH_COLORS[k] || "#5f6a80"}"></i>${esc(k)}</span>`).join("")}</div>`;
}

function renderGoldChart(hist, histN, neural) {
  const box = $("#gold-chart");
  $("#gold-legend").innerHTML = `<span><i style="background:#d4d4dc"></i>Historical mean (Blue + / Red −)</span>` +
    (neural ? `<span><i style="background:var(--accent)"></i>Neural baseline</span>` : "");
  if (!hist || hist.every((v) => v === null)) { box.innerHTML = `<p class="empty-note">No comparable matches.</p>`; return; }

  const W = 600, H = 220, L = 52, R = 12, T = 12, B = 26;
  const known = hist.filter((v) => v !== null);
  const vals = [...known, ...(neural || []), 0];
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max(150, (hi - lo) * 0.15);
  lo -= pad; hi += pad;
  const x = (i) => L + (i / 5) * (W - L - R);
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  // Minutes with no data (null) break the line instead of being drawn as 0.
  const path = (arr) => {
    let d = "", pen = false;
    arr.forEach((v, i) => {
      if (v === null) { pen = false; return; }
      d += `${pen ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const step = niceStep((hi - lo) / 4);
  let ticks = "";
  for (let v = Math.ceil(lo / step) * step; v <= hi; v += step) {
    ticks += `<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}" stroke="${v === 0 ? "#464652" : "#23232a"}" ${v === 0 ? "" : 'stroke-dasharray="2,4"'}/>
      <text x="${L - 8}" y="${y(v) + 4}" text-anchor="end" fill="#9898a3" font-size="11">${v > 0 ? "+" : ""}${Math.round(v)}</text>`;
  }
  const mins = [5, 10, 15, 20, 25, 30];
  const xLabels = mins.map((m, i) => `<text x="${x(i)}" y="${H - 6}" text-anchor="middle" fill="#9898a3" font-size="11">${m}m</text>`).join("");
  const histDots = hist.map((v, i) => (v === null ? "" :
    `<circle cx="${x(i)}" cy="${y(v)}" r="4" fill="${v > 0 ? "#4c92ff" : v < 0 ? "#f25c6e" : "#d4d4dc"}" stroke="#141417" stroke-width="1.5"><title>Historical at ${mins[i]} min: ${gold(v)} (${num(histN[i])} games)</title></circle>`)).join("");
  const neuralDots = (neural || []).map((v, i) => (v === null ? "" :
    `<circle cx="${x(i)}" cy="${y(v)}" r="3.5" fill="#d8b86a"><title>Neural baseline at ${mins[i]} min: ${gold(v)}</title></circle>`)).join("");
  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Gold difference by minute">
    ${ticks}${xLabels}
    <path d="${path(hist)}" fill="none" stroke="#d4d4dc" stroke-width="2.2" vector-effect="non-scaling-stroke"/>
    ${neural ? `<path d="${path(neural)}" fill="none" stroke="#d8b86a" stroke-width="2" stroke-dasharray="5,4" vector-effect="non-scaling-stroke"/>` : ""}
    ${histDots}${neural ? neuralDots : ""}
  </svg>`;
}

function niceStep(raw) {
  const p = 10 ** Math.floor(Math.log10(Math.max(raw, 1)));
  const n = raw / p;
  return (n <= 1 ? 1 : n <= 2 ? 2 : n <= 5 ? 5 : 10) * p;
}

function renderObjectives(a) {
  const objs = Object.values(a.objectives || {});
  $("#obj-table").innerHTML = objs.length ? `<table class="table"><thead><tr>
      <th>Objective</th><th class="num">Blue first</th><th class="num">Red first</th><th class="num">Not taken</th>
      <th class="num">Blue win if first</th><th class="num">…when ahead at 10</th><th class="num">…when behind at 10</th></tr></thead><tbody>${
    objs.map((o) => `<tr><td>${esc(o.label)}</td>
      <td class="num blue-text">${pct(o.blue_first)}</td><td class="num red-text">${pct(o.red_first)}</td>
      <td class="num muted">${pct(o.none_rate)}</td><td class="num">${pct(o.blue_win_if_first)}</td>
      <td class="num">${pct(o.blue_win_ahead_first)}</td><td class="num">${pct(o.blue_win_behind_first)}</td></tr>`).join("")
  }</tbody></table>` : `<p class="empty-note">No comparable matches.</p>`;

  $("#neural-obj-card").hidden = !(BOOT.hasNeural && state.showNeural);
  if (!state.showNeural || !a.neural) {
    $("#neural-obj-table").innerHTML = `<p class="empty-note">Lock at least one champion to run the baseline model.</p>`;
    return;
  }
  $("#neural-obj-table").innerHTML = `<table class="table"><thead><tr><th>Objective</th>
    <th class="num">Blue first</th><th class="num">Red first</th><th class="num">Not taken</th></tr></thead><tbody>${
    Object.entries(a.neural.obj_probs).map(([k, p]) => `<tr><td>${esc(k[0].toUpperCase() + k.slice(1))}</td>
      <td class="num blue-text">${pct(p.blue)}</td><td class="num red-text">${pct(p.red)}</td><td class="num muted">${pct(p.none)}</td></tr>`).join("")
  }</tbody></table>`;
}

function renderMatchups(a) {
  const rows = a.lane_matchups || [];
  $("#lane-table").innerHTML = rows.length ? `<table class="table"><thead><tr><th>Lane</th><th>Blue</th><th>Red</th>
    <th class="num">Games</th><th class="num">Blue win rate</th><th class="num" title="Blue minus Red total team gold at 10 minutes, averaged over these games">Team gold at 10</th></tr></thead><tbody>${
    rows.map((m) => `<tr><td>${esc(BOOT.roleLabels[m.role])}</td>
      <td><div class="champ-cell">${portrait(m.blue_champ)}${esc(m.blue_champ)}</div></td>
      <td><div class="champ-cell">${portrait(m.red_champ)}${esc(m.red_champ)}</div></td>
      <td class="num">${num(m.matches)}</td>
      <td class="num ${m.blue_wr === null ? "" : m.blue_wr >= 0.5 ? "blue-text" : "red-text"}">${pct(m.blue_wr)}${m.matches && m.matches < 100 ? ' <span class="muted">(small)</span>' : ""}</td>
      <td class="num">${gold(m.gold_10)}</td></tr>`).join("")
  }</tbody></table>` : `<p class="empty-note">Lock champions in the same role on both sides to compare lanes.</p>`;
}

function renderCandidates(a) {
  $("#cand-title").textContent = `Candidates for ${sideLabel(a.active.side)} ${BOOT.roleLabels[a.active.role]}`;
  const recs = a.recommendations.slice(0, 20);
  const v = (x) => (x === null || x === undefined ? "—" : `${x}%`);
  const liftCell = (x) => {
    if (x === null || x === undefined) return "—";
    const cls = x > 0 ? "delta-pos" : x < 0 ? "delta-neg" : "muted";
    return `<span class="${cls}">${lift(x)}</span>`;
  };
  $("#cand-table").innerHTML = recs.length ? `<table class="table"><thead><tr><th>Champion</th><th class="num">Score</th>
    <th class="num">Role WR</th><th class="num">Games</th><th class="num" title="Win-rate lift above individual champion win rates">Synergy lift</th><th class="num" title="Win-rate lift vs locked enemies above individual win rates">Counter lift</th><th class="num">Lane</th></tr></thead><tbody>${
    recs.map((r) => `<tr class="clickable" data-pick="${esc(r.champion)}">
      <td><div class="champ-cell">${portrait(r.champion)}${esc(r.champion)}</div></td>
      <td class="num score">${r.score}</td><td class="num">${v(r.role_wr)}</td><td class="num">${num(r.role_matches)}</td>
      <td class="num">${liftCell(r.syn_lift)}</td><td class="num">${liftCell(r.cnt_lift)}</td>
      <td class="num">${r.lane_wr === null ? "—" : `${r.lane_wr}% (${num(r.lane_matches)})`}</td></tr>`).join("")
  }</tbody></table>` : `<p class="empty-note">No eligible champions.</p>`;
}

// ── Tooltip ────────────────────────────────────────────────────────────────
function scoreTip() {
  const w = BOOT.scoring.weights;
  const p = (k) => `${Math.round(w[k] * 100)}%`;
  return `<b>Score</b> combines shrunk role win rate (${p("role")}), ally synergy lift (${p("syn")}),
    enemy counter lift (${p("cnt")}) above individual win rates, and the direct lane matchup (${p("lane")}). Missing parts are left out and the weights rescaled.`;
}

function tooltipFor(el) {
  if (el.dataset.tip === "score") return scoreTip();
  const name = el.dataset.breakdown || el.dataset.breakdownBan;
  if (!name || !state.analysis) return null;
  const list = el.dataset.breakdown ? state.analysis.recommendations : state.analysis.bans;
  const r = list.find((x) => x.champion === name);
  if (!r) return null;
  const row = (k, v) => `<div class="tt-row"><span>${k}</span><span>${v}</span></div>`;
  return `<b>${esc(r.champion)}</b> · ${esc(BOOT.roleLabels[r.role])}<br>` +
    row("Score", r.score) +
    row("Role win rate", `${r.role_wr}% (${num(r.role_matches)} games)`) +
    (r.syn_lift !== null ? row("Ally synergy lift", lift(r.syn_lift)) : "") +
    (r.cnt_lift !== null ? row("Enemy counter lift", lift(r.cnt_lift)) : "") +
    (r.lane_wr !== null ? row(`Lane vs ${esc(r.opp_laner)}`, `${r.lane_wr}% (${num(r.lane_matches)})`) : "");
}

function showTip(el) {
  const html = tooltipFor(el);
  const tip = $("#tooltip");
  if (!html) { tip.hidden = true; return; }
  tip.innerHTML = html;
  tip.hidden = false;
  const r = el.getBoundingClientRect();
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  const left = Math.min(window.innerWidth - tw - 8, Math.max(8, r.left));
  const top = r.bottom + 6 + th > window.innerHeight ? r.top - th - 6 : r.bottom + 6;
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

// ── Events ─────────────────────────────────────────────────────────────────
function bindEvents() {
  document.addEventListener("click", (ev) => {
    const t = ev.target.closest("[data-clear],[data-slot],[data-pick],[data-role],[data-action],.tab");
    if (!t) return;
    if (t.dataset.clear) {
      ev.stopPropagation();
      const [side, role] = t.dataset.clear.split(":");
      clearSlot(side, role);
    } else if (t.dataset.slot) {
      const [side, role] = t.dataset.slot.split(":");
      setActive({ side, role });
      update();
    } else if (t.dataset.pick) {
      pick(t.dataset.pick);
    } else if (t.dataset.role) {
      state.roleFilter = t.dataset.role;
      renderRoleTabs();
      renderGrid();
    } else if (t.dataset.action) {
      ({ random: randomDraft, swap: swapSides, clear: clearDraft })[t.dataset.action]();
    } else if (t.classList.contains("tab")) {
      document.querySelectorAll(".tab").forEach((b) => {
        const on = b === t;
        b.classList.toggle("active", on);
        b.setAttribute("aria-selected", String(on));
        $(`#panel-${b.dataset.tab}`).hidden = !on;
      });
    }
  });

  document.addEventListener("keydown", (ev) => {
    // Only the slot card itself; its nested × button handles its own activation.
    const slot = ev.target.matches?.("div[data-slot]") ? ev.target : null;
    if (slot && (ev.key === "Enter" || ev.key === " ")) {
      ev.preventDefault();
      slot.click();
    }
  });

  $("#search").addEventListener("input", renderGrid);
  $("#search").addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") { ev.target.value = ""; renderGrid(); }
    if (ev.key === "Enter") {
      const first = $("#champ-grid .cell:not(:disabled)");
      if (first) pick(first.dataset.pick);
    }
  });
  $("#sel-sort").addEventListener("change", renderGrid);
  $("#sel-mode").addEventListener("change", (ev) => { state.mode = ev.target.value; scheduleAnalyze(); });
  $("#sel-patch").addEventListener("change", (ev) => { state.patch = ev.target.value; scheduleAnalyze(); });
  $("#toggle-neural").addEventListener("change", (ev) => {
    state.showNeural = ev.target.checked;
    if (state.analysis) renderAnalysis();
  });
  $("#sel-preset").addEventListener("change", (ev) => {
    loadPreset(ev.target.value);
    ev.target.value = "";
  });

  const tipTargets = "[data-tip],[data-breakdown],[data-breakdown-ban]";
  document.addEventListener("mouseover", (ev) => { const el = ev.target.closest(tipTargets); if (el) showTip(el); });
  document.addEventListener("mouseout", (ev) => {
    const el = ev.target.closest(tipTargets);
    if (el && !el.contains(ev.relatedTarget)) $("#tooltip").hidden = true;
  });
  document.addEventListener("focusin", (ev) => { const el = ev.target.closest(tipTargets); if (el) showTip(el); });
  document.addEventListener("focusout", () => { $("#tooltip").hidden = true; });
  window.addEventListener("scroll", () => { $("#tooltip").hidden = true; }, { passive: true });
}

boot();
