# -*- coding: utf-8 -*-
"""
NRMS/NAML 입력 인덱스 생성 — 학습 스크립트와 서빙이 같은 코드를 쓰도록 분리.

recommenders의 MINDIterator가 news.tsv를 읽어 만드는 배열과 동일한 규칙이다.
  · 토큰화: newsrec_utils.word_tokenize 와 같은 정규식
  · 0번 행은 패딩 (뉴스 노드 i -> 행 i+1)
  · NRMS: [title_size]
    NAML: [title_size + body_size + 2]  (뒤 2칸은 vert, subvert)
두 곳에서 따로 구현하면 어긋나므로 반드시 여기만 고친다.
"""
import os
import pickle
import re

import numpy as np

TITLE_SIZE = 16
BODY_SIZE = 48
_TOKEN_PAT = re.compile(r"[\w]+|[.,!?;|]")


def tokenize(sent):
    return _TOKEN_PAT.findall(sent.lower())


def load_dicts(utils_dir, model_type):
    with open(os.path.join(utils_dir, "word_dict.pkl"), "rb") as f:
        word_dict = pickle.load(f)
    vert_dict = subvert_dict = None
    if model_type == "naml":
        with open(os.path.join(utils_dir, "vert_dict.pkl"), "rb") as f:
            vert_dict = pickle.load(f)
        with open(os.path.join(utils_dir, "subvert_dict.pkl"), "rb") as f:
            subvert_dict = pickle.load(f)
    return word_dict, vert_dict, subvert_dict


def _idx(text, size, word_dict):
    row = np.zeros(size, dtype="int32")
    for i, w in enumerate(tokenize(text)[:size]):
        row[i] = word_dict.get(w, 0)
    return row


def build_news_input(news, vert, subvert, model_type, word_dict,
                     vert_dict=None, subvert_dict=None):
    """[뉴스수+1, F] 정수 배열. 0번 행 = 패딩."""
    n = len(news) + 1
    if model_type == "nrms":
        arr = np.zeros((n, TITLE_SIZE), dtype="int32")
        for k, item in enumerate(news):
            arr[k + 1] = _idx(item["title"], TITLE_SIZE, word_dict)
        return arr

    arr = np.zeros((n, TITLE_SIZE + BODY_SIZE + 2), dtype="int32")
    for k, item in enumerate(news):
        arr[k + 1, :TITLE_SIZE] = _idx(item["title"], TITLE_SIZE, word_dict)
        arr[k + 1, TITLE_SIZE:TITLE_SIZE + BODY_SIZE] = _idx(item["body"], BODY_SIZE, word_dict)
        arr[k + 1, TITLE_SIZE + BODY_SIZE] = vert_dict.get(f"C{vert[k]}", 0)
        arr[k + 1, TITLE_SIZE + BODY_SIZE + 1] = subvert_dict.get(f"S{subvert[k]}", 0)
    return arr


def pad_history(ctx, his_size):
    """왼쪽 0 패딩 + 노드 id를 +1 시프트한 히스토리 행 인덱스."""
    c = list(ctx)[-his_size:]
    return [0] * (his_size - len(c)) + [x + 1 for x in c]
