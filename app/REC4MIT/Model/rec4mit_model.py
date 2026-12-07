# =====================================================================
# Rec4Mit 모델 (WWW'22, Wang et al.) — 총조립 (순수 조립식)
#   논문 목차별 폴더의 모듈을 그대로 불러와 연결만 한다. 수식 구현은 전부
#   각 폴더 파일에 있고, 여기에 남은 것은 유저 임베딩과 접착 코드뿐.
#     Eq 1      embedding_layer/embedding_layer.py          (EmbeddingLayer, load_init_matrix)
#     Eq 2~4    event_veracity_disentangler/encoder         (Encoder)
#     Eq 5~7    〃 /event_decoder                           (EventDecoder)
#     Eq 5~8    〃 /veracity_decoder                        (VeracityDecoder + 분류기)
#     Eq 9~12   〃 /loss_function/losses.py                 (DisentangleLoss + 적대헤드)
#     Eq 13~14  Event_Detection.../event_detector           (EventDetector)
#     Eq 15~19  Event_Detection.../event_transition_net     (EventTransitionNet)
#     Eq 20     Next_news_Prediction_Module                 (NextNewsPredictor)
#     Eq 21~22  Model_Optimization/loss_function.py         (loss_p, total_loss — train.py가 사용)
# =====================================================================
import os
import sys
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # Model 폴더를 경로에 (어디서 import하든 동작)

from embedding_layer.embedding_layer import EmbeddingLayer, load_init_matrix
from event_veracity_disentangler.encoder.encoder import Encoder
from event_veracity_disentangler.event_decoder.event_decoder import EventDecoder
from event_veracity_disentangler.veracity_decoder.veracity_decoder import VeracityDecoder
from event_veracity_disentangler.loss_function.losses import DisentangleLoss
from Event_Detection_and_Transition_Module.event_detector.event_detector import EventDetector
from Event_Detection_and_Transition_Module.event_transition_net.event_transition_net import EventTransitionNet
from Next_news_Prediction_Module.next_news_predictor import NextNewsPredictor
from Model_Optimization.loss_function import loss_p, total_loss   # Eq 22, Eq 21


class Rec4Mit(nn.Module):
    def __init__(self, num_news, num_users, meta_dim=768,
                 id_dim=128, v_dim=256, user_dim=128, k_events=20, max_len=10):
        super().__init__()
        self.k = k_events
        self.v_dim = v_dim
        e_dim = v_dim // 2
        # Eq 1 — 뉴스 임베딩 (초기값은 0, init_meta()가 BERT 벡터로 채움)
        self.embedding = EmbeddingLayer(torch.zeros(num_news, meta_dim), id_dim=id_dim, v_dim=v_dim)
        # Eq 2~8 — Disentangler
        self.encoder = Encoder(v_dim, v_dim)
        self.event_dec = EventDecoder(v_dim, e_dim)
        self.veracity_dec = VeracityDecoder(v_dim, e_dim)
        # Eq 9~12 — 분리 손실 (적대 헤드 포함)
        self.disentangle_loss = DisentangleLoss(e_dim)
        # Eq 13~19 — Event Detection & Transition
        self.detector = EventDetector(e_dim, k_events)
        self.transition = EventTransitionNet(e_dim=e_dim, k=k_events, max_len=max_len,
                                             pos_dim=32, attn_dim=64, user_dim=user_dim)
        # Eq 20 — 예측 (파라미터 없음)
        self.predictor = NextNewsPredictor()
        # 유저 임베딩 (마지막 번호 = 미등록 유저, 0벡터 고정)
        self.user_emb = nn.Embedding(num_users + 1, user_dim, padding_idx=num_users)
        nn.init.zeros_(self.user_emb.weight[num_users])

    # ---------- 공통 ----------
    @property
    def cls_head(self):
        """진위 분류기 (Eq 8) — veracity decoder 안의 층 (test.py 진위필터용)"""
        return self.veracity_dec.cls_dense

    def init_meta(self, emb_matrix):
        """BERT 벡터 [num_news, meta_dim] 로 메타 테이블 초기화 (이후 학습으로 fine-tune)"""
        with torch.no_grad():
            self.embedding.meta_emb.weight.copy_(emb_matrix)

    def news_vec(self, ids, meta=None):
        """ids [..] -> v [..,256]  (Eq 1)"""
        return self.embedding(ids)

    def disentangle(self, v):
        """v -> (e 사건표현, l 진위표현)  (Eq 2~7)"""
        h = self.encoder(v)
        e = self.event_dec(h)
        l, _ = self.veracity_dec(h)
        return e, l

    # ---------- 학습/추론 ----------
    def context_event_matrix(self, seq_ids, seq_meta, pad_mask):
        """컨텍스트 -> 이벤트 행렬 R [B,k,d/2]  (Eq 13~16)"""
        v = self.news_vec(seq_ids, seq_meta)               # [B,L,256]
        e, l = self.disentangle(v)                         # [B,L,128]
        beta, e_split = self.detector(e)                   # Eq 13~14
        R, _ = self.transition.build_R(e, e_split, pad_mask)   # Eq 15~16
        return R, (v, e, l)

    def score(self, R, u_idx, e_t):
        """후보 이벤트표현 e_t [B,C,d/2] -> 선호 로짓 [B,C]  (Eq 17~20)"""
        u = self.user_emb(u_idx)                           # [B,user_dim]
        cu, _ = self.transition.activate(R, e_t, u)        # Eq 17~19
        return self.predictor(cu, e_t)                     # Eq 20 내적 (sigmoid는 loss에서)

    def disentangle_losses(self, v, e, l, y, mask=None):
        """분리 손실 L_d (Eq 9~12). y=진위(1=fake), mask=유효 위치"""
        cls_logit = self.cls_head(l).squeeze(-1)           # Eq 8
        total, _ = self.disentangle_loss(v, e, l, cls_logit, y, mask)
        return total
