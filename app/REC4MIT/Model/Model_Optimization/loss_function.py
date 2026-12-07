# =====================================================================
# 4.4.1 The Loss Function (Eq 21~22)
#
#   전체 손실 (Eq 21):
#     L = L_p + L_d^con + L_d^can
#         │      │         └ 후보 뉴스들에 건 분리 손실 (Eq 12)
#         │      └ 컨텍스트 뉴스들에 건 분리 손실 (Eq 12)
#         └ 다음뉴스 예측 손실 (Eq 22)
#
#   L_p (Eq 22): 정답 s+ 하나 + 네거티브 n개(S-)의 대조 손실
#     L_p = -[ log(p_{s+}) + Σ_{s-} log(1 - p_{s-}) ]     (p = sigmoid(점수))
#
#   분리 손실 L_d 자체의 정의 = event_veracity_disentangler/loss_function/losses.py (4.1.4)
# =====================================================================
import torch
import torch.nn.functional as F


def loss_p(logits):
    """Eq 22 — logits [B, 1+n]: 0번 열=정답 s+, 나머지=네거티브 S-.
    -[log p+ + Σ log(1-p-)] 를 BCE로 계산 (동일식)"""
    target = torch.zeros_like(logits)
    target[:, 0] = 1.0
    return F.binary_cross_entropy_with_logits(logits, target, reduction="none").sum(-1)


def total_loss(lp, ld_con, ld_can):
    """Eq 21 — L = L_p + L_d^con + L_d^can"""
    return lp + ld_con + ld_can

