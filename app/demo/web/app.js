/* LIFENOLOGY LAB — 프런트엔드
   구조: 카드 그리드 / (기사) 히어로 리더 + 하단 가로 캐러셀
   사용자 통계(THIS WEEK / ALL TIME / IN THIS FEED)는 우측 상단 사용자 버튼 팝오버 안에 있다.
   색: REAL = 청록, FAKE = 코랄. 기사 카드의 상단 바와 코너 점으로만 구분한다. */

const $ = (id) => document.getElementById(id);
const state = { user: null, model: null, boot: null, openNode: null };

const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);
const fmtDate = (iso) => (iso || "").slice(0, 10).replace(/-/g, ".");

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

function toast(msg) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(t._h);
  t._h = setTimeout(() => t.classList.add("hidden"), 2600);
}

async function api(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

/* ── 조각 ──────────────────────────────────────────────── */

// KPI 카드 한 칸: 큰 숫자(가짜 비율) + 얇은 분할 막대 + 내역
function kpiBody(r) {
  const fakePct = pct(r.fake, r.total);
  const realPct = 100 - fakePct;
  const hot = fakePct >= 50;
  return `
    <div class="kpi-lead">
      <span class="kpi-num ${hot ? "fake" : "real"}">${fakePct}%</span>
      <span class="kpi-cap">FAKE</span>
    </div>
    <div class="split">
      <div class="s-real" style="width:${realPct}%"></div>
      <div class="s-fake" style="width:${fakePct}%"></div>
    </div>
    <div class="kpi-detail">REAL ${r.real} · FAKE ${r.fake} · TOTAL ${r.total}</div>`;
}

function thumb(url, cls) {
  return url
    ? `<div class="ph-wrap ${cls || ""}"><img src="${url}" alt="" loading="lazy"
         onerror="this.parentElement.classList.add('ph'); this.remove()"></div>`
    : `<div class="ph-wrap ph ${cls || ""}"></div>`;
}

function card(item) {
  return `
    <li class="${item.label === 1 ? "fake" : ""}" data-node="${item.node}">
      ${thumb(item.image)}
      <span class="dot"></span>
      <div class="c-body"><span class="c-title">${esc(item.title)}</span></div>
    </li>`;
}

function railCard(item) {
  return `
    <li class="${item.label === 1 ? "fake" : ""}" data-node="${item.node}">
      ${thumb(item.image)}
      <span class="dot"></span>
      <div class="r-title">${esc(item.title)}</div>
    </li>`;
}

function bindCards(root) {
  root.querySelectorAll("[data-node]").forEach((el) =>
    el.addEventListener("click", () => openArticle(Number(el.dataset.node))));
}

/* ── 메인 피드 ─────────────────────────────────────────── */

async function loadFeed() {
  const d = await api(`/api/feed?user=${state.user}&model=${state.model}&n=18`);

  $("kpi-weekly").innerHTML = kpiBody(d.weekly);
  $("kpi-overall").innerHTML = kpiBody(d.overall);
  $("kpi-feed").innerHTML = kpiBody(d.feed_mix);

  $("feed-list").innerHTML = d.items.map(card).join("");
  $("history-list").innerHTML = d.history_preview.map(card).join("");
  bindCards($("view-feed"));
}

/* ── 기사 상세 ─────────────────────────────────────────── */

// 원형 링 게이지 — 채우는 값은 '판정 확신도' (반지름 30, 둘레 ≈ 188.5)
function ring(percent) {
  const C = 2 * Math.PI * 30;
  const len = (C * percent) / 100;
  return `
    <div class="ring">
      <svg width="74" height="74" viewBox="0 0 74 74">
        <circle class="track" cx="37" cy="37" r="30"></circle>
        <circle class="val" cx="37" cy="37" r="30"
                stroke-dasharray="${len.toFixed(1)} ${(C - len).toFixed(1)}"></circle>
      </svg>
      <b>${percent}%</b>
    </div>`;
}

async function openArticle(node) {
  const d = await api(`/api/article/${node}?user=${state.user}&model=${state.model}&n=12`);
  const a = d.article;

  $("art-hero").innerHTML = a.image
    ? `<img src="${a.image}" alt="" onerror="this.parentElement.style.display='none'">` : "";
  $("art-hero").style.display = a.image ? "" : "none";
  $("art-date").textContent = fmtDate(a.published_at);
  $("art-title").textContent = a.title;
  $("art-body").textContent = a.body;
  $("art-keywords").innerHTML = a.keywords.map((k) => `<span>${esc(k)}</span>`).join("");

  const fp = d.prediction.fake_prob;
  const box = $("verdict");
  if (fp == null) {
    box.className = "verdict";
    box.innerHTML = `<p class="hint">No detector result.</p>`;
  } else {
    const isFake = fp >= 0.5;
    // 링은 '판정에 대한 확신도'다. 진짜로 보면 REAL 확률, 가짜로 보면 FAKE 확률.
    // 가짜 확률을 그대로 쓰면 진짜 기사에서 0%가 떠 "점수 0점"처럼 읽힌다.
    const conf = Math.round((isFake ? fp : 1 - fp) * 100);
    box.className = "verdict" + (isFake ? " is-fake" : "");
    box.innerHTML = ring(conf) + `
      <div class="v-text">
        <h5>VERACITY CHECK</h5>
        <div class="v-label">${isFake ? "LIKELY FAKE" : "LIKELY REAL"}</div>
      </div>`;
  }

  $("related-list").innerHTML = d.related.map(railCard).join("");
  bindCards($("view-article"));

  $("view-feed").classList.add("hidden");
  $("view-article").classList.remove("hidden");
  window.scrollTo(0, 0);
  state.openNode = node;
}

function showFeed() {
  state.openNode = null;
  $("view-article").classList.add("hidden");
  $("view-feed").classList.remove("hidden");
  window.scrollTo(0, 0);
}

/* ── 검색 ──────────────────────────────────────────────── */

async function doSearch() {
  const q = $("search").value.trim();
  if (!q) return;
  const d = await api(`/api/search?q=${encodeURIComponent(q)}`);
  if (!d.items.length) return toast(`No results for "${q}"`);
  showFeed();
  $("feed-list").innerHTML = d.items.map(card).join("");
  bindCards($("view-feed"));
  toast(`${d.items.length} results for "${q}"`);
}

/* ── 초기화 ────────────────────────────────────────────── */

function renderUser() {
  const u = state.boot.users.find((x) => x.user_id === state.user);
  if (!u) return;
  $("u-name").textContent = u.display;
  $("u-avatar").textContent = u.display.replace(/\D/g, "") || "U";
  $("u-persona").textContent = u.persona;
}

function toggleUserPop(force) {
  const pop = $("user-pop");
  const open = force != null ? force : pop.classList.contains("hidden");
  pop.classList.toggle("hidden", !open);
  $("btn-user").classList.toggle("on", open);
}

function renderTabs() {
  // 진위 필터 유무로 두 무리로 나눠 테두리와 제목을 붙인다.
  // 일반인은 어느 모델이 가짜뉴스를 걸러주는지 알 수 없으므로 화면에서 구분해 준다.
  const groups = [
    { title: "가짜뉴스 탐지 모델", filtered: true },
    { title: "일반 모델", filtered: false },
  ];
  $("model-tabs").innerHTML = groups.map((g) => {
    const list = state.boot.models.filter((m) => !!m.veracity_filter === g.filtered);
    if (!list.length) return "";
    const btns = list.map((m) => {
      const [name, venue] = m.label.split(" (");
      return `<button class="${m.key === state.model ? "on" : ""}" data-model="${m.key}">
          ${name}<span class="mt-sub">${venue ? venue.replace(")", "") : ""}</span>
        </button>`;
    }).join("");
    return `<div class="mt-group ${g.filtered ? "guard" : "plain"}">
        <span class="mt-cap">${g.title}</span>
        <div class="mt-btns">${btns}</div>
      </div>`;
  }).join("");

  $("model-tabs").querySelectorAll("[data-model]").forEach((el) =>
    el.addEventListener("click", () => {
      if (el.dataset.model === state.model) return;
      state.model = el.dataset.model;
      refresh();
    }));
}

async function refresh() {
  renderTabs();
  renderUser();
  if (state.openNode != null) await openArticle(state.openNode);
  else await loadFeed();
}

async function init() {
  const boot = await api("/api/bootstrap");
  state.boot = boot;

  $("sel-user").innerHTML = boot.users
    .map((u) => `<option value="${u.user_id}">${u.display}</option>`).join("");

  state.user = boot.users[0]?.user_id;
  state.model = boot.models[0]?.key;
  if (!state.model) return toast("No models available. Run the training scripts first.");

  $("sel-user").onchange = (e) => { state.user = e.target.value; state.openNode = null; refresh(); };
  $("btn-user").onclick = (e) => { e.stopPropagation(); toggleUserPop(); };
  $("user-pop").addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => toggleUserPop(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleUserPop(false); });
  $("btn-back").onclick = () => { showFeed(); loadFeed(); };
  $("btn-home").onclick = () => { showFeed(); loadFeed(); };
  $("btn-search").onclick = doSearch;
  $("search").addEventListener("keydown", (e) => { if (e.key === "Enter") doSearch(); });

  await refresh();
}

init().catch((e) => toast("Failed to load: " + e.message));
