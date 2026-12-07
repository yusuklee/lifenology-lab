# =====================================================================
# Event Transition Net (논문 4.2.2, Eq 15~19)
#
#   ① 사건 서랍장 R 만들기 (컨텍스트 요약)
#      f_i = [e_i ; p_i]        (위치임베딩 p 붙여 순서 반영)
#      γ = softmax(tanh(F·W2)·W3)         — 뉴스별 어텐션 비중   (Eq 15)
#      r_j = Σ_i γ_i · e_{i,j}            — j번 사건의 응집 표현  (Eq 16)
#      R ∈ R^{k×dim(r)}                    — 사건 서랍장
#
#   ② 후보에 맞는 서랍 열기 (활성화)
#      δ = softmax(R · e_t)               — 후보 관련 사건 정도   (Eq 17)
#      c_t = Σ_j δ_j · r_j                — 후보 맞춤 문맥 벡터   (Eq 18)
#      c_t^u = tanh([c_t ; u]·W4)         — 유저ID 결합           (Eq 19)
#
#   위치임베딩 32차원 (논문 5.2.3 명시)
# =====================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class EventTransitionNet(nn.Module):
    def __init__(self, e_dim=128, k=20, max_len=4, pos_dim=32, attn_dim=64, user_dim=32):
        super().__init__()
        self.pos_emb = nn.Embedding(max_len, pos_dim)             # p_i (학습됨)
        self.W2 = nn.Linear(e_dim + pos_dim, attn_dim)            # Eq 15 에있는 W2
        self.W3 = nn.Linear(attn_dim, 1, bias=False)    # eq 15 부품
        self.W4 = nn.Linear(e_dim + user_dim, e_dim)              # Eq 19에 쓰일 부품

    def build_R(self, e, e_split, pad_mask=None):
        """컨텍스트 -> 사건 서랍장 R  (Eq 15~16)
        e [B,L,128], e_split [B,L,k,128] -> R [B,k,128]"""
        B, L, _ = e.shape
        p = self.pos_emb(torch.arange(L, device=e.device))        # [L,32]
        f = torch.cat([e, p.unsqueeze(0).expand(B, -1, -1)], -1)  # f_i = [e_i ; p_i]
        gamma = self.W3(torch.tanh(self.W2(f))).squeeze(-1)       # Eq 15공식
        if pad_mask is not None:
            gamma = gamma.masked_fill(~pad_mask, -1e9)            # 패딩 자리 제외
        gamma = F.softmax(gamma, dim=-1)                          # [B,L]
        R = torch.einsum("bl,blkd->bkd", gamma, e_split)          # Eq 16
        return R, gamma

    def activate(self, R, e_t, u):
        """후보 사건표현 e_t 로 서랍 열기  (Eq 17~19)
        R [B,k,128], e_t [B,C,128], u [B,user_dim] -> c_t^u [B,C,128]"""
        delta = F.softmax(torch.einsum("bkd,bcd->bck", R, e_t), -1)   # Eq 17
        c = torch.einsum("bck,bkd->bcd", delta, R)                    # Eq 18
        u = u.unsqueeze(1).expand(-1, c.size(1), -1)
        c_u = torch.tanh(self.W4(torch.cat([c, u], -1)))              # Eq 19
        return c_u, delta


