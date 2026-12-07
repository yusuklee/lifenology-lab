# =====================================================================
# embed_title_text.py
# 산출물(npz):
# ids = ["gossipcop-841", ...]   ← 이름표(벡터
# 아님)
# title_emb = [22140 × 768]
# desc_emb = [22140 × 768]




#  embedding_layer 에서는
#id 128 차원
# id, 제목 , 본문 이어붙임 → 1,664 차원
# FC 로 압축      1664 →  256  차원으로  embedding layer에서 출력

# =====================================================================
import json
import numpy as np
import torch
import torch.nn as nn


def load_init_matrix(NEWS_EMB, NEWS_LABEL):    #[gossipcop-943234의 제목768 | 설명768] 이어 붙이는 코드
    """npz(id별 재료) + news_labels(키 순서=내부번호) -> [뉴스수+1, 1536] 초기값 행렬 (0행=패딩)"""
    z = np.load(NEWS_EMB)
    # gossipcop.npz
    #  ids: 22140개 뉴스 이름
    # title_emb: 22140 *768  제목 벡터
    # desc_emb:22140 *768 설명 벡터


    nid2Z_idx = {i: j for j, i in enumerate(z["ids"].tolist())}
    # z["ids"] = ["gossipcop-841", "gossipcop-1067", ...]  # npz의 행 순서
    #
    # enumerate(...) → (0, "gossipcop-841"), (1, "gossipcop-1067"), ...


    nl = json.load(open(NEWS_LABEL))  #
    nid2M_idx = {name: i + 1 for i, name in enumerate(nl)}

    # nid2idx = {"gossipcop-841": 1,
    #            "gossipcop-1067": 2,
    #            "gossipcop-92": 3, ...}



    T, D = z["title_emb"], z["desc_emb"]
    M = np.zeros((len(nl) + 1, 1536), dtype=np.float32)
    for name, k in nid2M_idx.items():
        r = nid2Z_idx.get(name)
        if r is not None:
            M[k, :768] = T[r]
            M[k, 768:] = D[r]
    return torch.from_numpy(M)
#nid2idx ->  gossipcop1 이게 M의 몇번쨰 행에 있나


class EmbeddingLayer(nn.Module):          #  -> 256 압축코드
    """뉴스 번호 -> 256차원 뉴스 벡터 (Eq 1). rec4mit_model.py의 입구와 동일 구조."""
    def __init__(self, init_matrix, id_dim=128, v_dim=256):
        super().__init__()
        num_news, meta_dim = init_matrix.shape
        self.id_emb = nn.Embedding(num_news, id_dim, padding_idx=0)      # 학습되는 번호표
        self.meta_emb = nn.Embedding(num_news, meta_dim, padding_idx=0)  # BERT 초기화, 학습됨
        with torch.no_grad():
            self.meta_emb.weight.copy_(init_matrix)
        self.fc_v = nn.Linear(id_dim + meta_dim, v_dim)                  #  -> 256 압축

    def forward(self, ids):
        """ids [배치, 길이] (뉴스 번호) -> [배치, 길이, 256]"""
        return self.fc_v(torch.cat([self.id_emb(ids), self.meta_emb(ids)], -1))



