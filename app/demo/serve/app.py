# -*- coding: utf-8 -*-
"""
LIFENOLOGY LAB 데모 서버 (FastAPI).

실행:
  cd demo/serve && python app.py           # http://127.0.0.1:8000
  또는  uvicorn app:app --port 8000

모델 4종을 메모리에 올려두고 요청마다 실제로 추론한다.
학습이 끝나지 않은 모델은 자동으로 목록에서 빠진다.
"""
import json
import os
import sys
from datetime import datetime, timedelta

import numpy as np
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(BASE, "demo", "data")
WEB = os.path.join(BASE, "demo", "web")
sys.path.insert(0, HERE)

import engines as E

S = {}          # 전역 상태


@asynccontextmanager
async def lifespan(_app):
    load_state()
    yield


app = FastAPI(title="LIFENOLOGY LAB", lifespan=lifespan)


def load_state():
    with open(os.path.join(DATA, "news.json"), encoding="utf-8") as f:
        news = json.load(f)
    with open(os.path.join(DATA, "interactions.json"), encoding="utf-8") as f:
        inter = json.load(f)
    with open(os.path.join(DATA, "demo_users.json"), encoding="utf-8") as f:
        demo_users = json.load(f)
    with open(os.path.join(DATA, "user_index.json"), encoding="utf-8") as f:
        uidx = json.load(f)
    with open(os.path.join(DATA, "emb", "category.json"), encoding="utf-8") as f:
        cat = json.load(f)
    with open(os.path.join(DATA, "emb", "keywords.json"), encoding="utf-8") as f:
        keywords = json.load(f)

    media = {}
    p = os.path.join(DATA, "media.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            media = {int(k): v for k, v in json.load(f).items()}

    fake_prob = {}
    p = os.path.join(DATA, "detector", "fake_prob.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            fake_prob = {int(k): v for k, v in json.load(f).items()}

    detector_metrics = {}
    p = os.path.join(DATA, "detector", "metrics.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            detector_metrics = json.load(f)

    metrics = {}
    for key in ("rec4mit", "hdint", "nrms", "naml"):
        p = os.path.join(DATA, "models", f"{key}_metrics.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                metrics[key] = json.load(f)

    # 리셋 기준점 — 데모에서 보여주고 싶은 "출발 상태"의 클릭 기록.
    # interactions.json 을 다시 만들지 않고도 시연 시작점을 조정할 수 있게 따로 뒀다.
    # 없으면 빈 상태(= 생성된 히스토리만)로 출발한다.
    baseline = {}
    p = os.path.join(DATA, "clicks_baseline.json")
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            baseline = json.load(f)

    S.update(dict(news=news, inter=inter, demo_users=demo_users, uidx=uidx,
                  vert=cat["vert"], vert_names=cat["vert_names"], subvert=cat["subvert"],
                  keywords=keywords, fake_prob=fake_prob, media=media,
                  detector_metrics=detector_metrics, metrics=metrics,
                  labels=np.array([n["label"] for n in news]),
                  ref_date=datetime.fromisoformat(inter["ref_date"]),
                  baseline=baseline,
                  clicks={u: [list(c) for c in seq] for u, seq in baseline.items()}))

    print("추천 엔진 로드 ...")
    S["engines"] = E.load_all_engines(news, uidx, cat["vert"], cat["subvert"])
    print(f"준비 완료 — 엔진 {len(S['engines'])}종")


def brief(node, extra=None):
    n = S["news"][node]
    out = {
        "node": node,
        "title": n["title"],
        "label": n["label"],                      # 0=real, 1=fake (색상 기준)
        "verdict": "fake" if n["label"] == 1 else "real",
        "fake_prob": S["fake_prob"].get(node),
        "published_at": n["published_at"],
        "topic": S["vert_names"][str(S["vert"][node])],
        "image": (S["media"].get(node) or {}).get("image"),
    }
    if extra:
        out.update(extra)
    return out


def history_of(user_id):
    """미리 생성된 열람 기록 + 이번 세션에서 실제로 클릭한 기사."""
    seq = S["inter"]["users"].get(user_id)
    if seq is None:
        raise HTTPException(404, f"unknown user: {user_id}")
    return list(seq) + S["clicks"].get(user_id, [])


def record_click(user_id, node):
    """기사를 열면 열람 기록에 남긴다. 시각은 기준일 = 항상 '이번 주'에 들어간다."""
    log = S["clicks"].setdefault(user_id, [])
    if log and log[-1][0] == node:      # 같은 기사 연속 새로고침은 한 번만
        return
    log.append([node, S["ref_date"].isoformat()])


def ratio(nodes):
    if not nodes:
        return {"real": 0, "fake": 0, "total": 0, "fake_pct": 0.0}
    lab = S["labels"][np.asarray(nodes)]
    f = int(lab.sum())
    return {"real": len(nodes) - f, "fake": f, "total": len(nodes),
            "fake_pct": round(100.0 * f / len(nodes), 1)}


def rank_for(model, user_id, history, exclude, n):
    eng = S["engines"].get(model)
    if eng is None:
        raise HTTPException(400, f"model not available: {model}")
    block = set(exclude)
    cands = np.array([i for i in range(len(S["news"])) if i not in block])
    scores = eng.rank(history, user_id, cands)
    order = np.argsort(-scores)[:n]
    return [int(cands[i]) for i in order], [float(scores[i]) for i in order]


def blocked_preview(model, user_id, history, exclude, n):
    """
    진위 필터가 뒤로 밀어낸 fake 후보들 — 필터가 없었다면 상위 n건에 들어왔을 것들.

    필터는 fake로 판정한 후보 점수에서 FAKE_PUSH를 빼 뒤로 민다. 최종 점수에 그만큼을
    도로 더하면 필터 적용 전 순위가 복원된다. 화면이 카테고리별로 잘라 보여주므로
    개수만 주지 않고 후보 자체(node, topic, 원래 점수)를 넘겨, 어느 카테고리에서 몇 건이
    빠졌는지 화면에서 세게 한다. 필터가 없는 모델(NRMS/NAML)은 빈 목록.
    """
    eng = S["engines"].get(model)
    if eng is None or not eng.veracity_filter:
        return []
    block = set(exclude)
    cands = np.array([i for i in range(len(S["news"])) if i not in block])
    mask = np.asarray(eng.blocked(cands), dtype=bool)
    raw = eng.rank(history, user_id, cands) + mask * E.FAKE_PUSH
    out = []
    for i in np.argsort(-raw)[:n]:
        if mask[i]:
            node = int(cands[i])
            out.append({"node": node,
                        "topic": S["vert_names"][str(S["vert"][node])],
                        "title": S["news"][node]["title"],
                        "score": round(float(raw[i]), 4)})
    return out


@app.get("/api/bootstrap")
def bootstrap():
    users = list(S["demo_users"])
    return {
        "app": "LIFENOLOGY LAB",
        "ref_date": S["inter"]["ref_date"],
        "users": users,
        "models": [{"key": k, "label": e.label, "family": e.family,
                    "veracity_filter": e.veracity_filter}
                   for k, e in S["engines"].items()],
        "model_metrics": S["metrics"],
        "detector": S["detector_metrics"],
        "news_count": len(S["news"]),
    }


@app.get("/api/feed")
def feed(user: str = "demo1", model: str = "rec4mit", n: int = 18):
    seq = history_of(user)
    nodes = [c for c, _ in seq]
    ts = [datetime.fromisoformat(t) for _, t in seq]

    week_ago = S["ref_date"] - timedelta(days=7)
    month_ago = S["ref_date"] - timedelta(days=30)
    weekly_nodes = [c for c, t in zip(nodes, ts) if t >= week_ago]
    monthly_nodes = [c for c, t in zip(nodes, ts) if t >= month_ago]

    items, scores = rank_for(model, user, nodes, nodes, n)
    return {
        "user": user,
        "model": model,
        # A-1
        "weekly": ratio(weekly_nodes),
        "monthly": ratio(monthly_nodes),
        "overall": ratio(nodes),
        # A-2 — 지금 이 모델이 추천한 피드의 구성
        "feed_mix": ratio(items),
        # 진위 필터가 뒤로 밀어낸 fake 후보들 (필터 없는 모델은 빈 목록)
        "blocked": blocked_preview(model, user, nodes, nodes, n),
        "items": [brief(c, {"score": round(s, 4)}) for c, s in zip(items, scores)],
        "history_preview": [brief(c) for c in nodes[::-1][:9]],
    }


@app.get("/api/article/{node}")
def article(node: int, user: str = "demo1", model: str = "rec4mit", n: int = 8):
    if not 0 <= node < len(S["news"]):
        raise HTTPException(404, "unknown article")
    art = S["news"][node]
    record_click(user, node)          # 읽은 기사를 열람 기록에 반영 (A-1 통계가 즉시 갱신됨)
    seq = history_of(user)
    hist = [c for c, _ in seq]

    # 현재 읽는 기사를 컨텍스트 끝에 붙여 추천 (B-3)
    ctx = hist + [node]
    rel, scores = rank_for(model, user, ctx, set(ctx), n)

    # B-2 근거: fake 기사는 생성 시 적용된 조작 기법이 기록돼 있다
    evidence = art.get("applied_characteristics") or {}
    m = S["media"].get(node) or {}
    body = m.get("full_body") or art["body"]      # real은 수집한 전체 본문, fake는 합성 본문
    return {
        "article": {
            "node": node, "title": art["title"], "body": body,
            "image": m.get("image"),
            "label": art["label"], "published_at": art["published_at"],
            "naver_link": art["naver_link"], "original_link": art["original_link"],
            "topic": S["vert_names"][str(S["vert"][node])],
            "keywords": S["keywords"][node],
        },
        # B-1
        "prediction": {
            "fake_prob": S["fake_prob"].get(node),
            "verdict": "fake" if S["fake_prob"].get(node, 0) >= 0.5 else "real",
            "truth": "fake" if art["label"] == 1 else "real",
        },
        # B-2
        "evidence": evidence,
        # B-3
        "model": model,
        "related": [brief(c, {"score": round(s, 4)}) for c, s in zip(rel, scores)],
        "related_mix": ratio(rel),
    }


@app.post("/api/reset")
def reset(user: str = "demo1"):
    """
    해당 사용자만 시연 출발 상태로 되돌린다.

    지우는 건 이번 세션의 클릭뿐이고, clicks_baseline.json 에 적힌 기준 클릭은 다시 깔아 준다
    (미리 생성된 히스토리는 애초에 건드리지 않는다). 다른 사용자는 그대로 둔다.
    """
    before = len(S["clicks"].get(user, []))
    base = [list(c) for c in S["baseline"].get(user, [])]
    if base:
        S["clicks"][user] = base
    else:
        S["clicks"].pop(user, None)
    return {"user": user, "cleared": max(0, before - len(base)), "restored": len(base)}


@app.get("/api/search")
def search(q: str, limit: int = 20):
    q = q.strip()
    if not q:
        return {"items": []}
    hits = [i for i, n in enumerate(S["news"])
            if q in n["title"] or q in n["body"]][:limit]
    return {"items": [brief(i) for i in hits]}


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))


app.mount("/static", StaticFiles(directory=WEB), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
