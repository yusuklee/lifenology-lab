# =====================================================================
# Veracity(Label) Decoder (논문 4.1.3, Eq 5~7 구조 + Eq 8 분류기)
#
#   두 부품:
#   ① normal decoder — event decoder와 똑같은 3층+잔차 구조
#        입력 h(256) -> 출력 l(128) = 뉴스의 "진위 성분" 표현
#   ② veracity classifier — Eq 8
#        ỹ = sigmoid(Dense(l))   : l을 보고 진짜/가짜 확률 예측
#
#   훈련: ỹ와 정답 라벨의 차이를 줄이도록 -> l이 진위 정보만 담게 강제됨
#   테스트: 이 분류기로 후보 뉴스의 진위를 예측 -> 진짜로 판정된 것만 추천
# =====================================================================
import torch
import torch.nn as nn


class VeracityDecoder(nn.Module):
    def __init__(self, h_dim=256, l_dim=128):
        super().__init__()
        # ① normal decoder (Eq 5~7과 동일 구조)
        self.dense1 = nn.Linear(h_dim, l_dim)
        self.dense2 = nn.Linear(l_dim + h_dim, l_dim)
        self.dense3 = nn.Linear(l_dim + h_dim, l_dim)
        self.act = nn.LeakyReLU(0.1)
        # ② 분류기 (Eq 8) — sigmoid는 loss/추론 쪽에서 적용 (수치 안정)
        self.cls_dense = nn.Linear(l_dim, 1)

    def forward(self, h):
        """h [..., 256] -> (l [..., 128], 진위 로짓 [...])"""
        d1 = self.act(self.dense1(h))
        d2 = self.act(self.dense2(torch.cat([d1, h], -1)))
        l = self.act(self.dense3(torch.cat([d2, h], -1)))
        logit = self.cls_dense(l).squeeze(-1)     # sigmoid(logit) = ỹ (Eq 8)
        return l, logit


