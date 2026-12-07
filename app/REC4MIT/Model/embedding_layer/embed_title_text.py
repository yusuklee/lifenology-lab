
#   ├ 제목(BERT)   →  768  ┐
#   └ 설명(BERT)   →  768  ┘  로 변환해 (뉴스id, 제목768, 설명768) 형태로 저장.

# 결과물 gossipcop.npz = { ids, title_emb[22140×768], desc_emb[22140×768] }

import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

data_path = "../../../data"
ENCODER = "bert-base-uncased"    #bert 사용
MAXLEN = 64 #글자 64개까지 임베딩
DATASETS = [
    # (이름 , 출력 파일 형태)
    ("gossipcop",  "news_emb/gossipcop.npz"),
    ("politifact", "news_emb/politifact.npz"),
]


def build(ds, out, model):   #제목이랑 본문을 768 벡터로
    df = pd.concat([pd.read_csv(f"{data_path}/{ds}_with_text_real.csv"), #fakeNewsNet 에서 제공하는 csv에 text 라는 열 추가한 csv 가 gossipcop_with_text_real.csv 로 만듬
                    pd.read_csv(f"{data_path}/{ds}_with_text_fake.csv")])
    #npz 파일은 fakenewsnet에서 제공하는 모든 뉴스들을 임베딩한것
    #upfd 는 5400개 사용했으니 embedding_layer.py에서 사용할떄


    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    ids = df["id"].astype(str).tolist()
    titles = [t if t.strip() else "unknown news" for t in df["title"]]
    has_text = df["text"].str.len() > 5

    embed = lambda t: model.encode(t, batch_size=128, normalize_embeddings=True,
                                 convert_to_numpy=True).astype(np.float32)
    T = embed(titles)                                        # [N,768] 제목
    D = np.zeros((len(df), T.shape[1]), dtype=np.float32)  # [N,768] 설명 (없으면 0벡터)
    idx = np.where(has_text.values)[0].tolist()
    if idx:
        D[idx] = embed([df["text"].iloc[i] for i in idx])

    np.savez(out, ids=np.array(ids), title_emb=T, desc_emb=D)
  #   {
  #   "ids":       ["gossipcop-841", "gossipcop-943234", ...],   # 길이 22140
  #   "title_emb": [[0.01, -0.03, ...], ...],                    # 22140 × 768
  #   "desc_emb":  [[0.02,  0.00, ...], ...],                    # 22140 × 768
  # }       형식으로 저장 되면 첫번쨰 ids[0] 의 제목 임베딩은 title_emb[0] 이런식으로 동일한 인덱스면 동일한 뉴스에 대한 임베딩이다.



