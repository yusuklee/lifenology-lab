# -*- coding: utf-8 -*-
"""
네 모델이 공유하는 데이터 로딩과 채점 코드.

여기서 정의한 평가셋(eval_common.json)으로 모든 모델을 채점하므로 수치가 서로 비교 가능하다.
학습 데이터만 계열별로 다르다 (Rec4Mit/HDInt는 fake 정답 폐기).
"""
import json
import os

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(BASE, "demo", "data")
EMB = os.path.join(DATA, "emb")
MODELS = os.path.join(DATA, "models")

TOPKS = (5, 10, 20)


def load_all():
    with open(os.path.join(DATA, "news.json"), encoding="utf-8") as f:
        news = json.load(f)
    with open(os.path.join(DATA, "instances.json"), encoding="utf-8") as f:
        inst = json.load(f)
    with open(os.path.join(DATA, "eval_common.json"), encoding="utf-8") as f:
        ev = json.load(f)
    with open(os.path.join(DATA, "user_index.json"), encoding="utf-8") as f:
        uidx = json.load(f)
    labels = np.array([n["label"] for n in news], dtype=np.int64)
    return news, inst, ev, uidx, labels


def load_emb():
    """content [2000,1536], keyword [2000,2304] — 둘 다 float32."""
    content = np.load(os.path.join(EMB, "content.npy"))
    keyword = np.load(os.path.join(EMB, "keyword.npy"))
    return content, keyword


def pad_ctx(ctx, ctx_len=4):
    """왼쪽 0 패딩. 0은 두 모델 모두 패딩 예약 번호라서 뉴스 id는 +1 시프트해서 쓴다."""
    c = list(ctx)[-ctx_len:]
    return [0] * (ctx_len - len(c)) + [x + 1 for x in c]


def metrics_from_ranks(ranks, cand_labels_topk):
    """
    ranks: 정답의 순위(1부터). 후보에 없으면 0.
    cand_labels_topk: {K: [상위K 후보의 fake 라벨 리스트, ...]}  RT@K 계산용
    """
    out = {}
    n = len(ranks)
    for K in TOPKS:
        hit = float(np.mean([1.0 if 0 < r <= K else 0.0 for r in ranks]))
        mrr = float(np.mean([1.0 / r if 0 < r <= K else 0.0 for r in ranks]))
        ndcg = float(np.mean([1.0 / np.log2(r + 1) if 0 < r <= K else 0.0 for r in ranks]))
        rt = float(np.mean([1.0 - np.mean(lbls) for lbls in cand_labels_topk[K]]))
        out[f"HR@{K}"] = round(hit, 4)
        out[f"MRR@{K}"] = round(mrr, 4)
        out[f"NDCG@{K}"] = round(ndcg, 4)
        out[f"RT@{K}"] = round(rt, 4)     # Real-Top: 상위 K 중 real 비율
    out["n"] = n
    return out


def score_to_metrics(all_scores, all_cands, targets, labels):
    """
    all_scores: [N, C] 후보 점수, all_cands: [N, C] 후보 node id, targets: [N]
    """
    ranks = []
    cand_labels_topk = {K: [] for K in TOPKS}
    order = np.argsort(-all_scores, axis=1)
    for i in range(len(targets)):
        ranked = all_cands[i][order[i]]
        pos = np.where(ranked == targets[i])[0]
        ranks.append(int(pos[0]) + 1 if len(pos) else 0)
        for K in TOPKS:
            cand_labels_topk[K].append(labels[ranked[:K]])
    return metrics_from_ranks(ranks, cand_labels_topk)


def save_metrics(name, payload):
    os.makedirs(MODELS, exist_ok=True)
    with open(os.path.join(MODELS, f"{name}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
