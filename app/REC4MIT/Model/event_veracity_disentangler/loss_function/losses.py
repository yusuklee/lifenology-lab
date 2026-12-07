# =====================================================================
# Loss Function Module (논문 4.1.4, Eq 9~12) — 분리기 전용 손실 3종
#
#   L_r (재구성):  [e ; l] 를 다시 붙였을 때 원본 v와 같아야 함
#                  -> 쪼개는 과정에서 정보 유실 금지          (Eq 9)
#   L_l (라벨):    l 로 진위를 맞혀야 함 (BCE)
#                  -> l 에 진위 정보를 밀어넣음               (Eq 10)
#   L_a (적대):    e 로는 진위를 맞히면 안 됨 (오차를 키움)
#                  -> e 에서 진위 정보를 빼냄                 (Eq 11)
#   L_d = L_r + L_l + L_a                                     (Eq 12)
#
#   ※ 논문 수식 그대로 구현 불가능한 두 곳의 표준 해석:
#     - Eq 10은 −y·log(ŷ) 반쪽만 적혀 있으나 본문이 "commonly used
#       binary cross entropy loss"라 명시 -> 완전한 BCE 사용
#     - Eq 11의 1/오차 는 오차→0에서 발산 -> 1/(오차+1) 로 안정화
# =====================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F


class DisentangleLoss(nn.Module):
    def __init__(self, e_dim=128):
        super().__init__()
        # Eq 11의 적대 예측기: ỹ = sigmoid(Dense(e))
        self.adv_dense = nn.Linear(e_dim, 1)

    def forward(self, v, e, l, cls_logit, y, mask=None):
        """
        v [..., 256] 원본 뉴스 벡터 / e [...,128] 사건 표현 / l [...,128] 진위 표현
        cls_logit [...] veracity decoder 분류기의 로짓 / y [...] 정답 (1=fake)
        mask [...] 유효 위치=1 (패딩 자리 제외용, 없으면 전체 평균)
        """
        # Eq 9 — 재구성: ½‖[e;l] − v‖²
        loss_r = 0.5 * ((torch.cat([e, l], -1) - v) ** 2).mean(-1)

        # Eq 10 — 라벨 예측 (BCE)
        loss_l = F.binary_cross_entropy_with_logits(cls_logit, y, reduction="none")

        # Eq 11 — 적대: e로 진위를 예측한 "오차"가 클수록 손실이 작아짐
        adv_logit = self.adv_dense(e).squeeze(-1)
        adv_err = F.binary_cross_entropy_with_logits(adv_logit, y, reduction="none")
        loss_a = 1.0 / adv_err.clamp(min=1e-6)      # 논문 Eq 11 원식 (검증용, 0나눗셈만 방지)

        # Eq 12 — 합 (mask 있으면 패딩 자리 빼고 평균)
        per = loss_r + loss_l + loss_a
        if mask is not None:
            total = (per * mask).sum() / mask.sum().clamp(min=1)
        else:
            total = per.mean()
        return total, \
               {"L_r": loss_r.mean().item(), "L_l": loss_l.mean().item(), "L_a": loss_a.mean().item()}


