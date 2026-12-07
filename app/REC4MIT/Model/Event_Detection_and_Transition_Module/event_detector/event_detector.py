# =====================================================================
# Event Detector (논문 4.2.1, Eq 13~14)
#
#   입력: e (뉴스별 사건 표현, 128)     ← event_decoder의 출력
#   출력: ① β  [k]   — 이 뉴스가 k개 잠재 사건 각각에 속할 확률   (Eq 13)
#         ② e_j [k,128] — 사건별로 쪼갠 표현 (β_j × e)             (Eq 14)
#
#   k = 잠재 사건 개수 (하이퍼파라미터): Politi 10 / Gossip 20 (논문 명시)
#   "잠재" = 사건 이름표가 데이터에 없고, 학습이 알아서 k개의 사건
#   축을 형성함 (예: '열애설 축', '시상식 축'...)
# =====================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class EventDetector(nn.Module):
    def __init__(self, e_dim=128, k=20):
        super().__init__()
        self.W1 = nn.Linear(e_dim, k, bias=False)     # W1 ∈ R^{dim(e)×k} (Eq 13)

    def forward(self, e):
        """e [..., 128] -> (beta [..., k],  e_split [..., k, 128])"""
        beta = F.softmax(self.W1(e), dim=-1)                    # Eq 13
        e_split = beta.unsqueeze(-1) * e.unsqueeze(-2)          # Eq 14: e_{i,j} = β_{i,j}·e_i
        return beta, e_split


