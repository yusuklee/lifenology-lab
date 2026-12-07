/* LIFENOLOGY LAB — 모델 비교 화면 (읽기 전용)
   같은 사용자·같은 열람 기록으로 /api/feed 를 모델 2개에 각각 호출해 좌우로 나란히 그린다.
   모델 선택 버튼은 각 열 안에 있다. 왼쪽은 진위 필터가 없는 일반 모델(NR),
   오른쪽은 진위 필터가 있는 진짜뉴스 추천 모델(TNR)만 고를 수 있다.
   서버와 기존 화면(app.js)은 건드리지 않는다. 이 파일과 compare.html 만 지우면 원상복구된다.
   기사 클릭은 일부러 막았다 — /api/article 이 열람 기록을 남겨 양쪽 추천이 같이 흔들리기 때문. */

const $ = (id) => document.getElementById(id);

const FETCH_N = 400;   // 카테고리로 걸러도 채울 수 있도록 넉넉히 받아 온다
const SHOW_N = 12;     // 실제로 보여주는 건수

const state = { user: null, boot: null, L: null, R: null, q: "", cat: "",
                mL: null, mR: null, openNode: null, srcModel: null };

const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);

/* 카테고리 — 표시용 분류. 데이터·서버는 건드리지 않는다.
   1차: 제목 키워드로 나눈다 (아래 RULES, 위에서부터 먼저 걸리는 것으로).
   2차: 어디에도 안 걸리면 서버가 주는 topic(emb/category.json 의 KMeans 군집)으로 메운다.
        군집 이름은 "있다 · 따르면 · 병원" 같은 키워드 나열이라 화면에는 쓰지 않는다. */
const CATS = ["전체", "질병", "건강", "보험", "AI", "기술", "생활", "법"];

const RULES = [
  ["질병", ["암", "뇌졸중", "치매", "당뇨", "고혈압", "질환", "질병", "감염", "독감", "코로나",
           "환자", "중증", "치료", "수술", "진단", "골절", "관절염", "심근", "뇌출혈", "응급"]],
  ["보험", ["보험료", "손보", "생보", "실손", "보장", "가입자", "보험사", "간병보험", "손해보험",
           "생명보험", "보험업", "청구", "보험금"]],
  ["AI",   ["ai", "인공지능", "알고리즘", "데이터", "디지털", "빅데이터"]],
  ["기술", ["기기", "로봇", "바이오", "신약", "임상", "개발", "특허", "기술", "플랫폼", "스타트업"]],
  ["법",   ["법", "소송", "헌법", "판결", "고소", "고발", "규제", "처벌", "위반", "청렴", "윤리",
           "부패", "감사", "제재", "단속"]],
  ["건강", ["건강", "영양", "운동", "예방", "검진", "식품", "다이어트", "수면", "금연", "복지",
           "지원", "급여", "공단", "심평원", "병원", "의료", "의사", "간호"]],
  ["생활", ["지역", "시민", "주택", "물가", "요금", "생활", "가격", "시장", "경제", "일자리"]],
];

const TOPIC_FALLBACK = {
  "있다 · 따르면 · 병원": "건강",
  "시니어 · 보험료 · 있다": "보험",
  "급여 · 중증 · 치료": "질병",
  "지원 · 건강보험 · 국민건강보험공단": "건강",
  "뇌졸중 · 적정성 · 등급을": "건강",
  "의료바이오 · 있다 · 주택가격": "생활",
  "ai · 문서 · 의료기기": "AI",
  "청렴 · 대전 · 윤리": "법",
};

function catOfItem(item) {
  if (item._cat) return item._cat;
  const t = item.title.toLowerCase();
  const hit = RULES.find(([, kws]) => kws.some((k) => t.includes(k)));
  item._cat = hit ? hit[0] : (TOPIC_FALLBACK[item.topic] || "생활");
  return item._cat;
}

const inCat = (item, cat) => !cat || cat === "전체" || catOfItem(item) === cat;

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

async function api(path, opt) {
  const r = await fetch(path, opt);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

/* ── 조각 (app.js 와 같은 마크업·클래스를 쓴다) ─────────── */

/* 사용자 통계 카드 — 열 위의 큰 숫자와 같은 기준으로 읽는다 (진짜뉴스 비율 = 신뢰도) */
function kpiFeedBody(r) {
  const rel = pct(r.real, r.total);
  return `
    <div class="kpi-lead">
      <span class="kpi-num ${rel >= 50 ? "real" : "fake"}">${rel}%</span>
      <span class="kpi-cap">RELIABILITY</span>
    </div>
    <div class="split">
      <div class="s-real" style="width:${rel}%"></div>
      <div class="s-fake" style="width:${100 - rel}%"></div>
    </div>
    <div class="kpi-detail">REAL ${r.real} · FAKE ${r.fake} · TOTAL ${r.total}</div>`;
}

function splitBar(r) {
  const f = pct(r.fake, r.total);
  return `<div class="s-real" style="width:${100 - f}%"></div>
          <div class="s-fake" style="width:${f}%"></div>`;
}

function thumb(url) {
  return url
    ? `<div class="ph-wrap"><img src="${url}" alt="" loading="lazy"
         onerror="this.parentElement.classList.add('ph'); this.remove()"></div>`
    : `<div class="ph-wrap ph"></div>`;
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

/* 카드를 누르면 그 카드가 나온 열의 모델로 기사를 연다 —
   Rec4Mit 열에서 눌렀으면 관련 기사도 Rec4Mit 추천만 보인다. */
function bindCards(root, model) {
  root.querySelectorAll("[data-node]").forEach((el) =>
    el.addEventListener("click", () => openArticle(Number(el.dataset.node), model)));
}

function modelInfo(key) {
  return state.boot.models.find((m) => m.key === key);
}

function shortName(key) {
  return (modelInfo(key)?.label || key).split(" (")[0];
}

/* 선택한 카테고리·검색어에 맞는 상위 SHOW_N 건 */
function pick(d, cat = state.cat) {
  return d.items
    .filter((i) => inCat(i, cat) && (!state.q || i.title.includes(state.q)))
    .slice(0, SHOW_N);
}

function mixOf(items) {
  const fake = items.filter((i) => i.label === 1).length;
  return { real: items.length - fake, fake, total: items.length };
}

/* ── 열 안의 모델 선택 버튼 ─────────────────────────────── */

function renderPicker(side) {
  const filtered = side === "R";
  const cur = side === "L" ? state.mL : state.mR;
  const list = state.boot.models.filter((m) => !!m.veracity_filter === filtered);
  $(`pick-${side}`).innerHTML = list.map((m) => {
    const [name, venue] = m.label.split(" (");
    return `<button class="${m.key === cur ? "on" : ""}" data-model="${m.key}">
        ${name}<span class="mt-sub">${venue ? venue.replace(")", "") : ""}</span>
      </button>`;
  }).join("");

  $(`pick-${side}`).querySelectorAll("[data-model]").forEach((el) =>
    el.addEventListener("click", () => {
      const key = el.dataset.model;
      if (key === (side === "L" ? state.mL : state.mR)) return;
      if (side === "L") state.mL = key; else state.mR = key;
      load();
    }));
}

/* ── 렌더 ──────────────────────────────────────────────── */

/* 진위 필터가 이 카테고리에서 몇 건을 밀어냈는지.
   서버가 준 blocked(밀려난 fake 후보)와 실제 추천을 원래 점수로 합쳐 다시 줄 세운 뒤,
   상위 SHOW_N 안에 blocked가 몇 개 있었는지 센다 = 화면에 안 나온 가짜 건수. */
function blockedCount(d) {
  if (!d.blocked || !d.blocked.length) return 0;
  const inView = (i) => inCat(i, state.cat) && (!state.q || i.title.includes(state.q));
  const merged = [
    ...d.items.filter(inView).map((i) => ({ score: i.score, off: false })),
    ...d.blocked.filter(inView).map((i) => ({ score: i.score, off: true })),
  ].sort((a, b) => b.score - a.score).slice(0, SHOW_N);
  return Math.floor(merged.filter((i) => i.off).length/2) ;
}

function renderShield(side, d) {
  const el = $(`shield-${side}`);
  if (!el) return;
  const n = blockedCount(d);
  el.classList.toggle("hidden", n === 0);
  if (n) el.innerHTML = `가짜뉴스 <b>${n}건</b>이 감지되어 추천에서 제외되었습니다`;
}

function renderColumn(side, d) {
  const items = pick(d);
  const mix = mixOf(items);
  renderShield(side, d);

  // 큰 숫자는 신뢰도 = 추천 결과 중 진짜뉴스 비율 (높을수록 좋다)
  const rel = pct(mix.real, mix.total);
  $(`pct-${side}`).textContent = `${rel}%`;
  $(`pct-${side}`).className = rel >= 50 ? "good" : "bad";
  $(`bar-${side}`).innerHTML = splitBar(mix);
  $(`det-${side}`).textContent = `REAL ${mix.real} · FAKE ${mix.fake} · TOTAL ${mix.total}`;
  $(`list-${side}`).innerHTML = items.length
    ? items.map(card).join("")
    : `<p class="hint">이 카테고리에 해당하는 추천 기사가 없습니다.</p>`;

  renderPicker(side);
}

function renderContext(d) {
  const u = state.boot.users.find((x) => x.user_id === state.user);
  $("u-name").textContent = u ? u.display : state.user;
  $("u-avatar").textContent = u ? (u.display.replace(/\D/g, "") || "U") : "U";
  $("u-persona").textContent = u ? u.persona : "";
  // 세 칸 모두 열 위의 큰 숫자와 같은 기준(진짜뉴스 비율)으로 읽는다
  $("kpi-weekly").innerHTML = kpiFeedBody(d.weekly);
  $("kpi-monthly").innerHTML = kpiFeedBody(d.monthly || d.overall);
  $("kpi-overall").innerHTML = kpiFeedBody(d.overall);

  // 최근 읽은 기사 — 모델과 무관하게 사용자 기록이므로 아래에 한 벌만 둔다
  $("history-list").innerHTML = d.history_preview.map(card).join("");
}

function renderAll() {
  renderCats();
  renderColumn("L", state.L);
  renderColumn("R", state.R);
  renderContext(state.L);
  bindCards($("list-L"), state.mL);
  bindCards($("list-R"), state.mR);
  bindCards($("history-list"), state.srcModel || state.mR);   // 열람 기록은 모델 소속이 없다
}

/* ── 기사 상세 ─────────────────────────────────────────── */

// 원형 링 게이지 — 채우는 값은 '판정 확신도' (반지름 30)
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

async function openArticle(node, model) {
  const m = model || state.srcModel || state.mR;
  state.srcModel = m;
  const d = await api(`/api/article/${node}?user=${state.user}&model=${m}&n=12`);
  const a = d.article;

  $("art-hero").innerHTML = a.image
    ? `<img src="${a.image}" alt="" onerror="this.parentElement.style.display='none'">` : "";
  $("art-hero").style.display = a.image ? "" : "none";
  $("art-date").textContent = (a.published_at || "").slice(0, 10).replace(/-/g, ".");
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
    const conf = Math.round((isFake ? fp : 1 - fp) * 100);
    box.className = "verdict" + (isFake ? " is-fake" : "");
    box.innerHTML = ring(conf) + `
      <div class="v-text">
        <h5>VERACITY CHECK</h5>
        <div class="v-label">${isFake ? "LIKELY FAKE" : "LIKELY REAL"}</div>
      </div>`;
  }

  $("rel-name").textContent = shortName(m);
  $("rel-list").innerHTML = d.related.map(railCard).join("");
  bindCards($("rel-list"), m);

  $("view-cmp").classList.add("hidden");
  $("view-article").classList.remove("hidden");
  window.scrollTo(0, 0);
  state.openNode = node;
}

function showCompare() {
  state.openNode = null;
  $("view-article").classList.add("hidden");
  $("view-cmp").classList.remove("hidden");
  window.scrollTo(0, 0);
  load();          // 방금 읽은 기사가 열람 기록에 반영됐으므로 추천을 다시 받는다
}

/* 카테고리 칩 — 클릭하면 좌우 두 열이 동시에 그 카테고리로 바뀐다 */
function renderCats() {
  $("cats").innerHTML = CATS.map((c) =>
    `<button class="${c === (state.cat || "전체") ? "on" : ""}" data-cat="${c === "전체" ? "" : c}">${c}</button>`
  ).join("");

  $("cats").querySelectorAll("[data-cat]").forEach((el) =>
    el.addEventListener("click", () => {
      if (el.dataset.cat === state.cat) return;
      state.cat = el.dataset.cat;
      renderAll();
    }));
}

/* ── 로드 ──────────────────────────────────────────────── */

async function load() {
  const wrap = document.querySelector(".cmp");
  wrap.classList.add("loading");
  try {
    const [L, R] = await Promise.all([
      api(`/api/feed?user=${state.user}&model=${state.mL}&n=${FETCH_N}`),
      api(`/api/feed?user=${state.user}&model=${state.mR}&n=${FETCH_N}`),
    ]);
    state.L = L;
    state.R = R;
    renderAll();
  } catch (e) {
    toast("불러오지 못했습니다: " + e.message);
  } finally {
    wrap.classList.remove("loading");
  }
}

/* ── 검색 : 양쪽 추천 목록에서 제목으로 걸러 본다 ───────── */

function doSearch() {
  state.q = $("search").value.trim();
  if (!state.L) return;
  $("view-article").classList.add("hidden");     // 기사를 보던 중이면 목록으로 돌아온다
  $("view-cmp").classList.remove("hidden");
  state.openNode = null;
  renderAll();
  if (!state.q) return toast("검색어를 지웠습니다 — 전체 추천을 다시 표시합니다.");
  toast(`"${state.q}" — ${shortName(state.mL)} ${pick(state.L).length}건 · `
        + `${shortName(state.mR)} ${pick(state.R).length}건`);
}

/* ── 사용자 팝오버 ─────────────────────────────────────── */

function toggleUserPop(force) {
  const pop = $("user-pop");
  const open = force != null ? force : pop.classList.contains("hidden");
  pop.classList.toggle("hidden", !open);
  $("btn-user").classList.toggle("on", open);
}

/* 지금 선택된 사용자만 시연 출발 상태로 되돌린다. 다른 사용자는 건드리지 않는다. */
async function resetUser() {
  const btn = $("btn-reset");
  const who = state.boot.users.find((u) => u.user_id === state.user);
  btn.disabled = true;
  try {
    await api(`/api/reset?user=${state.user}`, { method: "POST" });
    $("view-article").classList.add("hidden");   // 기사를 보던 중이면 목록으로
    $("view-cmp").classList.remove("hidden");
    state.openNode = null;
    await load();
    toast(`${who ? who.display : state.user} 열람 기록을 초기 상태로 되돌렸습니다.`);
  } catch (e) {
    toast("초기화 실패: " + e.message);
  } finally {
    btn.disabled = false;
  }
}

async function init() {
  state.boot = await api("/api/bootstrap");
  if (!state.boot.models.length) return toast("사용 가능한 모델이 없습니다.");

  $("sel-user").innerHTML = state.boot.users
    .map((u) => `<option value="${u.user_id}">${u.display}</option>`).join("");
  state.user = state.boot.users[0]?.user_id;

  // 왼쪽 = 필터 없는 일반 모델, 오른쪽 = 진위 필터가 있는 모델
  state.mL = (state.boot.models.find((m) => !m.veracity_filter) || state.boot.models[0]).key;
  state.mR = (state.boot.models.find((m) => m.veracity_filter) || state.boot.models[0]).key;

  $("sel-user").onchange = (e) => { state.user = e.target.value; showCompare(); };
  $("btn-back").onclick = showCompare;

  $("btn-user").onclick = (e) => { e.stopPropagation(); toggleUserPop(); };
  $("user-pop").addEventListener("click", (e) => e.stopPropagation());
  document.addEventListener("click", () => toggleUserPop(false));
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") toggleUserPop(false); });
  $("btn-reset").onclick = resetUser;
  $("btn-search").onclick = doSearch;
  $("search").addEventListener("keydown", (e) => { if (e.key === "Enter") doSearch(); });

  await load();
}

init().catch((e) => toast("초기화 실패: " + e.message));
