# =====================================================================
# Encoder (논문 4.1.1, Eq 2~4) — Event-veracity Disentangler의 첫 부품
#
#   입력: 뉴스 벡터 v (embedding layer의 출력, 256차원)
#   출력: 은닉 상태 h (뉴스의 고수준 추상 표현, 256차원)
#         -> 이 h가 event decoder와 label decoder 둘 다의 입력이 됨
#
#   z¹ = LeakyReLU(Dense(v))            (2)
#   z² = LeakyReLU(Dense([v ; z¹]))     (3)   [ ; ] = 이어붙임 (잔차 연결)
#   h  = LeakyReLU(Dense([v ; z²]))     (4)
#   LeakyReLU의 α = 0.1 (논문 명시)
# =====================================================================
import torch
import torch.nn as nn


class Encoder(nn.Module):
    """3층 + 잔차(concat) 구조. Dense = nn.Linear."""
    def __init__(self, v_dim=256, out_dim=256):
        super().__init__()
        self.dense1 = nn.Linear(v_dim, out_dim)              # Eq (2)
        self.dense2 = nn.Linear(v_dim + out_dim, out_dim)    # Eq (3)  입력 = [v ; z¹]
        self.dense3 = nn.Linear(v_dim + out_dim, out_dim)    # Eq (4)  입력 = [v ; z²]
        self.act = nn.LeakyReLU(0.1)                         # α = 0.1

    def forward(self, v):
        """v [..., 256] -> h [..., 256]"""
        z1 = self.act(self.dense1(v))                        # Eq (2)
        z2 = self.act(self.dense2(torch.cat([v, z1], -1)))   # Eq (3)
        h = self.act(self.dense3(torch.cat([v, z2], -1)))    # Eq (4)
        return h

