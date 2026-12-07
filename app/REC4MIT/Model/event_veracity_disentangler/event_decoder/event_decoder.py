# =====================================================================
# Event Decoder (논문 4.1.2, Eq 5~7)
#
#   입력: h (encoder가 만든 뉴스의 추상 표현, 256)
#   출력: e (이 뉴스 뒤에 있는 "사건"의 잠재 표현, 128)
#
#   d¹ = LeakyReLU(Dense(h))            (5)
#   d² = LeakyReLU(Dense([d¹ ; h]))     (6)
#   e  = LeakyReLU(Dense([d² ; h]))     (7)
#   구조는 encoder와 같은 3층+잔차, 방향만 반대(추상 -> 사건 성분 추출)
#
#   e가 128인 이유: 진위 표현 l(128)과 이어붙여 [e;l]=256으로
#   원본 v(256)를 재구성해야 해서 (Eq 9의 재구성 손실).
# =====================================================================
import torch
import torch.nn as nn


class EventDecoder(nn.Module):
    def __init__(self, h_dim=256, e_dim=128):
        super().__init__()
        self.dense1 = nn.Linear(h_dim, e_dim)             # Eq (5)
        self.dense2 = nn.Linear(e_dim + h_dim, e_dim)     # Eq (6)  입력 = [d¹ ; h]
        self.dense3 = nn.Linear(e_dim + h_dim, e_dim)     # Eq (7)  입력 = [d² ; h]
        self.act = nn.LeakyReLU(0.1)                      # α = 0.1

    def forward(self, h):
        """h [..., 256] -> e [..., 128]"""
        d1 = self.act(self.dense1(h))                     # Eq (5)
        d2 = self.act(self.dense2(torch.cat([d1, h], -1)))  # Eq (6)
        e = self.act(self.dense3(torch.cat([d2, h], -1)))   # Eq (7)
        return e


