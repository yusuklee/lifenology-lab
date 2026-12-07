# =====================================================================
# Next-news Prediction Module (논문 4.3, Eq 20) — 마지막 기둥
#
#   입력: c_t^u  (유저 결합 문맥, transition net의 출력)      [후보별 128]
#         e_t    (후보 뉴스의 사건 표현, disentangler 출력)   [후보별 128]
#         진위확률 ỹ_t (veracity classifier, Eq 8)            [후보별]
#
#   ① 선호 점수:  p_t = sigmoid(c_t^u · e_t)                  (Eq 20)
#      "이 후보가 유저 취향(문맥)에 맞는가" — 내적 후 확률화
#   ② 진위 필터:  ỹ_t 로 가짜 판정된 후보는 제외
#   ③ 추천:      진짜 판정 후보 중 p_t 상위 K개
#
#   학습 때는 ①의 점수가 손실 L_p(Eq 22)로 들어가고,
#   ②③은 테스트(실제 추천) 단계에서만 작동.
# =====================================================================
import torch
import torch.nn as nn


class NextNewsPredictor(nn.Module):
    """파라미터 없는 모듈 — 내적과 필터만 수행 (학습 재료는 앞 모듈들이 만듦)"""

    def forward(self, c_u, e_t):
        """c_u [B,C,128], e_t [B,C,128] -> 선호 로짓 [B,C]  (sigmoid 전)"""
        return (c_u * e_t).sum(-1)                       # Eq 20의 내적부

    @staticmethod
    def recommend(logits, fake_prob, topk=5, threshold=0.5):
        """진짜 판정(ỹ<0.5) 후보만 남기고 점수 상위 K개 추천 (4.3 마지막 문단)"""
        score = torch.sigmoid(logits)                    # p_t (Eq 20)  순수 선호도만 반영한 추천
        score = score.masked_fill(fake_prob >= threshold, -1.0)   # 가짜 판정 -> 탈락
        return score.topk(min(topk, score.size(-1)), dim=-1)

#

