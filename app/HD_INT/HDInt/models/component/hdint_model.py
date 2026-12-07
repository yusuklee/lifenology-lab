"""
HDInt
편향되지 않은 진실 뉴스 추천을 위한 계층적 관심사 분리 학습 프레임워크 (KDD 2024)

구성 요소:
  1. DisentanglingModule — 뉴스 임베딩에서 편향 정보 분리
     - PolarityDisentangler  : 정치적 편향(좌/중립/우) 제거
            DisentangleEncoder
            DisentangleDecoder
            
     - VeracityDisentangler  : 가짜뉴스 신호 제거
            DisentangleEncoder
            DisentangleDecoder

  2. HierarchicalInterestModule — 계층적 사용자 관심사 학습
     - InterestLearner(high) : 키워드 기반 고수준(이벤트/토픽) 관심사
     - InterestLearner(low)  : 정제된 콘텐츠 기반 저수준(기사) 관심사
     - InterestAggregation   : 후보 뉴스 기준 두 관심사 통합

  3. 다음 뉴스 예측 헤드
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────
# 분리 모듈 기본 빌딩 블록
# ─────────────────────────────────────────────


class DisentangleEncoder(nn.Module):
    """
    원본 입력 c_j를 매 층 결합(concat)하는 3층 인코더 (수식 2-4).

      z1  = LeakyReLU(Dense(c_j))              (수식 2)
      z2  = LeakyReLU(Dense([c_j ; z1]))       (수식 3)
      h^P = LeakyReLU(Dense([c_j ; z2]))       (수식 4)

    DenseNet 스타일: 원본 입력 c_j를 매 층 concat.
    반환값은 병목 표현 h^P 하나만 (z1, z2는 인코더 내부 전용).
    """

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim)          # 수식 2: Dense(c_j)
        self.fc2 = nn.Linear(embed_dim * 2, embed_dim)      # 수식 3: Dense([c_j; z1])
        self.fc3 = nn.Linear(embed_dim * 2, embed_dim)      # 수식 4: Dense([c_j; z2])
        self.drop = nn.Dropout(dropout)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, c_j: torch.Tensor) -> torch.Tensor:
        """c_j: [N, embed_dim]  →  h^P [N, embed_dim]"""
        z1 = self.act(self.drop(self.fc1(c_j)))
        z2 = self.act(self.drop(self.fc2(torch.cat([c_j, z1], dim=-1))))
        h = self.act(self.drop(self.fc3(torch.cat([c_j, z2], dim=-1))))
        return h


class DisentangleDecoder(nn.Module):
    """
    병목 표현 h^P를 매 층 결합(concat)하는 3층 디코더 (수식 5-7).

      d1  = LeakyReLU(Dense(h^P))              (수식 5)
      d2  = LeakyReLU(Dense([d1 ; h^P]))       (수식 6)
      f_j = LeakyReLU(Dense([d2 ; h^P]))       (수식 7)

    DenseNet 스타일: 인코더 출력 h^P를 매 층 concat.
    (인코더의 z1/z2 스킵은 논문에 존재하지 않음.)
    """

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(embed_dim, embed_dim)          # 수식 5: Dense(h^P)
        self.fc2 = nn.Linear(embed_dim * 2, embed_dim)      # 수식 6: Dense([d1; h^P])
        self.fc3 = nn.Linear(embed_dim * 2, embed_dim)      # 수식 7: Dense([d2; h^P])
        self.drop = nn.Dropout(dropout)
        self.act = nn.LeakyReLU(0.2)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """h(=h^P): [N, embed_dim]  →  [N, embed_dim]"""
        d1 = self.act(self.drop(self.fc1(h)))
        d2 = self.act(self.drop(self.fc2(torch.cat([d1, h], dim=-1))))
        f = self.act(self.drop(self.fc3(torch.cat([d2, h], dim=-1))))
        return f


# ─────────────────────────────────────────────
# 분리 모듈
# ─────────────────────────────────────────────


class PolarityDisentangler(nn.Module):
    """
    뉴스 콘텐츠 임베딩에서 정치적 편향 정보를 분리.

    구조:
      encoder           : e_j → h^P (병목 표현)
      polarity_decoder  : h^P → p_j   (편향 성분)
      polarity_free_dec : h^P → f_j   (편향 제거 콘텐츠)
      recon_proj        : [f_j; p_j] → embed_dim  (재구성)
      classifier        : embed_dim → 편향 클래스 수

    손실 함수 (논문 4.1.4절):
      L^R_P = (1/2) * ||recon_proj([f_j; p_j]) − e_j||²   (수식 9,  재구성 손실)
      L^L_P = CE(classifier(p_j), y^P)                      (수식 10, 레이블 손실)
      L^A_P = mean(−1 / log(ŷ^P_true))                      (수식 11, 적대 손실 — f_j 대상)
      L_P   = L^R_P + L^L_P + L^A_P                         (수식 12)
    """

    def __init__(
        self, embed_dim: int, num_polarity_classes: int = 3, dropout: float = 0.1
    ):
        super().__init__()
        self.encoder = DisentangleEncoder(embed_dim, dropout)
        self.polarity_decoder = DisentangleDecoder(embed_dim, dropout)
        self.polarity_free_dec = DisentangleDecoder(embed_dim, dropout)
        # 재구성: [f_j; p_j] (2*embed_dim) → embed_dim  (수식 9)
        self.recon_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.classifier = nn.Linear(embed_dim, num_polarity_classes)

    def forward(self, e_j: torch.Tensor, polarity_labels: torch.Tensor | None = None):
        """
        인자:
            e_j            : [N, embed_dim]
            polarity_labels: [N] LongTensor — 0=좌, 1=중립, 2=우
        반환:
            f_j      : [N, embed_dim]  편향 제거 표현
            p_j      : [N, embed_dim]  편향 성분
            loss_dict: 'recon', 'label', 'adversarial' 키를 가진 딕셔너리
        """
        h = self.encoder(e_j)
        p_j = self.polarity_decoder(h)  # 편향 성분
        f_j = self.polarity_free_dec(h)  # 편향 제거 콘텐츠

        loss_dict = {}
        if polarity_labels is not None:
            # L^R_P : recon_proj([f_j; p_j]) ≈ e_j  (수식 9)
            recon = self.recon_proj(torch.cat([f_j, p_j], dim=-1))
            loss_dict["recon"] = 0.5 * F.mse_loss(recon, e_j)

            # L^L_P : 편향 성분 p_j가 정치 성향을 예측해야 함  (수식 10)
            logits_p = self.classifier(p_j)
            loss_dict["label"] = F.cross_entropy(logits_p, polarity_labels)

            # L^A_P : 편향 제거 f_j는 정치 성향을 예측하면 안 됨  (수식 11)
            #   ŷ^P = softmax(classifier(f_j))
            #   L^A_P = mean(-1 / log(ŷ^P_실제클래스))
            #   이 손실을 최소화 → CE 최대화 → f_j가 편향 정보를 잃게 됨
            logits_f = self.classifier(f_j)
            y_hat = F.softmax(logits_f, dim=-1)
            y_true_p = y_hat.gather(1, polarity_labels.unsqueeze(1)).squeeze(1)
            # [0.05, 0.95]로 clamp: 분류기가 확신할 때 -1/log(y)와 그 gradient가
            # 무한대로 폭발해 NaN이 되는 것을 방지 (forward·backward 모두 유계).
            y_true_p = y_true_p.clamp(0.05, 0.95)
            loss_dict["adversarial"] = (-1.0 / torch.log(y_true_p)).mean()

        return f_j, p_j, loss_dict

    def total_loss(self, loss_dict: dict) -> torch.Tensor:
        return sum(loss_dict.values()) if loss_dict else torch.tensor(0.0)


class VeracityDisentangler(nn.Module):
    """
    편향 제거 임베딩에서 진위(진짜/가짜) 정보를 분리.

    구조 (PolarityDisentangler와 동일):
      encoder          : f_j → h^P (병목 표현)
      veracity_decoder : h^P → v_j       (진위 성분)
      clean_decoder    : h^P → e_clean    (완전 정제 표현)
      recon_proj       : [e_clean; v_j] → embed_dim
      classifier       : embed_dim → 2  (진짜=0 / 가짜=1)

    손실 함수 (논문 4.1.4절, 편향 분리와 동일 구조):
      L^R_V = (1/2) * ||recon_proj([e_clean; v_j]) − f_j||²
      L^L_V = CE(classifier(v_j), y^V)
      L^A_V = mean(−1 / log(ŷ^V_true))   (적대 손실 — e_clean 대상)
      L_V   = L^R_V + L^L_V + L^A_V      (수식 13)
    """

    def __init__(self, embed_dim: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = DisentangleEncoder(embed_dim, dropout)
        self.veracity_decoder = DisentangleDecoder(embed_dim, dropout)
        self.clean_decoder = DisentangleDecoder(embed_dim, dropout)
        self.recon_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.classifier = nn.Linear(embed_dim, 2)  # 진짜(0) / 가짜(1)

    def forward(self, f_j: torch.Tensor, veracity_labels: torch.Tensor | None = None):
        """
        인자:
            f_j            : [N, embed_dim]  편향 제거 임베딩
            veracity_labels: [N] LongTensor — 0=진짜, 1=가짜
        반환:
            e_clean  : [N, embed_dim]  완전 정제 표현 (편향+진위 모두 제거)
            v_j      : [N, embed_dim]  진위 성분
            loss_dict: 딕셔너리
        """
        h = self.encoder(f_j)
        v_j = self.veracity_decoder(h)
        e_clean = self.clean_decoder(h)

        loss_dict = {}
        if veracity_labels is not None:
            # 재구성 손실: [e_clean; v_j] → f_j 복원
            recon = self.recon_proj(torch.cat([e_clean, v_j], dim=-1))
            loss_dict["recon"] = 0.5 * F.mse_loss(recon, f_j)

            # 레이블 손실: 진위 성분 v_j가 가짜 여부를 예측해야 함
            logits_v = self.classifier(v_j)
            loss_dict["label"] = F.cross_entropy(logits_v, veracity_labels)

            # 적대 손실: 정제 표현 e_clean은 가짜 여부를 예측하면 안 됨
            logits_c = self.classifier(e_clean)
            y_hat = F.softmax(logits_c, dim=-1)
            y_true_v = y_hat.gather(1, veracity_labels.unsqueeze(1)).squeeze(1)
            # [0.05, 0.95]로 clamp: gradient 폭발/NaN 방지 (편향 분리와 동일)
            y_true_v = y_true_v.clamp(0.05, 0.95)
            loss_dict["adversarial"] = (-1.0 / torch.log(y_true_v)).mean()

        return e_clean, v_j, loss_dict

    def total_loss(self, loss_dict: dict) -> torch.Tensor:
        return sum(loss_dict.values()) if loss_dict else torch.tensor(0.0)

    def predict_veracity_from_f(self, f_j: torch.Tensor) -> torch.Tensor:
        """
        진위 성분 v_j를 이용해 가짜뉴스 확률을 반환.
        논문 4.4절: "분리된 진위 정보를 분류기에 입력해 진위 레이블을 예측"
        → 적대 학습으로 진위 정보가 제거된 e_clean이 아닌 v_j를 사용.
        """
        h = self.encoder(f_j)
        v_j = self.veracity_decoder(h)
        return F.softmax(self.classifier(v_j), dim=-1)[:, 1]  # P(가짜)


class DisentanglingModule(nn.Module):
    """
    PolarityDisentangler → VeracityDisentangler 직렬 연결 래퍼.
    완전 정제된 뉴스 표현과 분리 손실을 생성.
    """

    def __init__(
        self, embed_dim: int, num_polarity_classes: int = 3, dropout: float = 0.1
    ):
        super().__init__()
        self.polarity_dis = PolarityDisentangler(
            embed_dim, num_polarity_classes, dropout
        )
        self.veracity_dis = VeracityDisentangler(embed_dim, dropout)

    def forward(
        self,
        e_j: torch.Tensor,
        polarity_labels: torch.Tensor | None = None,
        veracity_labels: torch.Tensor | None = None,
    ):
        """
        반환:
            e_clean  : [N, embed_dim] — 편향+진위 모두 제거된 표현
            pol_loss : 스칼라 — 편향 분리 손실 (트레이너에서 γ 가중치 적용)
            ver_loss : 스칼라 — 진위 분리 손실
        """
        f_j, _, pol_loss_dict = self.polarity_dis(e_j, polarity_labels)
        e_clean, _, ver_loss_dict = self.veracity_dis(f_j, veracity_labels)

        pol_loss = self.polarity_dis.total_loss(pol_loss_dict)
        ver_loss = self.veracity_dis.total_loss(ver_loss_dict)

        return e_clean, pol_loss, ver_loss

    def predict_veracity(self, e_j: torch.Tensor) -> torch.Tensor:
        """
        각 뉴스의 가짜뉴스 확률 P(가짜)를 반환.
        논문 4.4절에 따라 진위 성분 v_j를 사용 (e_clean 아님):
        "분리된 진위 정보를 진위 분류기에 입력해 레이블을 예측."
        """
        f_j, _, _ = self.polarity_dis(e_j)
        return self.veracity_dis.predict_veracity_from_f(f_j)


# ─────────────────────────────────────────────
# 계층적 관심사 모듈
# ─────────────────────────────────────────────


class InterestLearner(nn.Module):
    """
    트랜스포머 기반 관심사 학습기 (논문 4.2.1절, 수식 15-16).
      K̃ = Transformer(K),   Ẽ = Transformer(E)
    고수준(키워드)과 저수준(정제 콘텐츠) 두 스트림 모두에 사용.

    논문 수식 15-16: 출력 K̃ ∈ R^{dim×(t-1)} — 입력 시퀀스 길이(t-1)를
    그대로 유지한다. 별도의 CLS/추가 토큰을 붙이지 않으며, 집계는 이후
    수식 17-18에서 후보 뉴스를 쿼리로 하는 어텐션으로 수행한다.
    """

    def __init__(
        self, embed_dim: int, num_heads: int, num_layers: int = 1, dropout: float = 0.1
    ):
        super().__init__()
        enc_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)

    def forward(
        self, x: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """
        인자:
            x            : [B, S, embed_dim]
            padding_mask : [B, S] bool — True인 위치는 패딩(무시)
        반환:
            [B, S, embed_dim] — 트랜스포머 출력 시퀀스 (수식 15-16의 K̃/Ẽ,
            입력과 동일한 길이 t-1)
        """
        return self.transformer(x, src_key_padding_mask=padding_mask)  # [B, S, D]


class InterestAggregation(nn.Module):
    """
    후보 뉴스를 쿼리로 트랜스포머 출력 시퀀스 전체에 어텐션 (논문 4.2.2절, 수식 17-18).

      α_k = softmax_k( k̃_kᵀ W₁ k_c ),   i_high = Σ_k α_k · k̃_k     (수식 17-18)
      β_k = softmax_k( ẽ_kᵀ W₂ e_c ),   i_low  = Σ_k β_k · ẽ_k
      u   = FC([i_high ; i_low ; u^id])                              (수식 19)

    ※ 수식 19의 사용자 ID 임베딩 u^id는 데이터 파이프라인(사용자 ID 제공)이
      필요하여 현재 미구현. use_user_id=True + user_emb 인자로 활성화 가능.
    """

    def __init__(self, embed_dim: int, user_embed_dim: int = 32, dropout: float = 0.1, use_user_id: bool = False):
        super().__init__()
        # 수식 18의 학습 가능한 이중선형 행렬 W₁, W₂
        self.W1 = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W2 = nn.Linear(embed_dim, embed_dim, bias=False)
        # 수식 19: u = FC([i_high ; i_low (; u^id)])
        fusion_in = embed_dim * 2 + (user_embed_dim if use_user_id else 0)
        self.fusion = nn.Linear(fusion_in, embed_dim)

    def forward(
        self,
        K_tilde: torch.Tensor,  # [B, S, D] 고수준(키워드) 트랜스포머 출력
        E_tilde: torch.Tensor,  # [B, S, D] 저수준(정제콘텐츠) 트랜스포머 출력
        cand_keyword: torch.Tensor,  # [B, D] 후보 키워드 k_c
        cand_clean: torch.Tensor,  # [B, D] 후보 정제콘텐츠 e_c
        mask: torch.Tensor | None = None,  # [B, S] bool — True는 패딩
        user_emb: torch.Tensor | None = None,  # [B, D] 사용자 ID 임베딩 u^id (선택)
    ) -> torch.Tensor:
        """반환: u [B, D] 최종 사용자 표현."""
        # 수식 18: 후보를 쿼리로 하는 이중선형 어텐션 점수 (k̃_kᵀ W₁ k_c)
        qh = self.W1(cand_keyword).unsqueeze(1)  # [B, 1, D] = W₁ k_c
        ql = self.W2(cand_clean).unsqueeze(1)  # [B, 1, D] = W₂ e_c
        score_h = (K_tilde * qh).sum(dim=-1)  # [B, S]
        score_l = (E_tilde * ql).sum(dim=-1)  # [B, S]

        if mask is not None:
            score_h = score_h.masked_fill(mask, float("-inf"))
            score_l = score_l.masked_fill(mask, float("-inf"))

        alpha = torch.softmax(score_h, dim=1).unsqueeze(-1)  # [B, S, 1]
        beta = torch.softmax(score_l, dim=1).unsqueeze(-1)

        # 수식 17: 어텐션 가중합
        i_high = (alpha * K_tilde).sum(dim=1)  # [B, D]
        i_low = (beta * E_tilde).sum(dim=1)  # [B, D]

        # 수식 19: u = FC([i_high ; i_low (; u^id)])
        parts = [i_high, i_low]
        if user_emb is not None:
            parts.append(user_emb)
        u = self.fusion(torch.cat(parts, dim=-1))
        return u


# ─────────────────────────────────────────────
# HDInt 전체 모델
# ─────────────────────────────────────────────


class HDInt(nn.Module):
    """
    HDInt: 편향되지 않은 진실 뉴스 추천을 위한
    계층적 관심사 분리 학습 프레임워크.

    학습 순방향 전파:
        1. 컨텍스트 뉴스 분리 → 정제 임베딩 + 분리 손실
        2. 후보 뉴스 분리     → 정제 임베딩 + 분리 손실
        3. 컨텍스트 키워드로 고수준 관심사 학습
        4. 컨텍스트 정제 콘텐츠로 저수준 관심사 학습
        5. 후보 뉴스 기준으로 관심사 통합
        6. score = sigmoid(u · cand_clean)
        7. L = λ·L_rec(BCE) + γ·pol_loss + ver_loss

    추론 순방향 전파:
        - 동일하지만 편향/진위 레이블 없음 (분리 손실 미계산)
        - is_fake() / predict_veracity()로 가짜뉴스 필터링 가능
    """

    def __init__(
        self,
        content_in_dim: int = 1536,
        keyword_in_dim: int = 2304,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_polarity_classes: int = 3,
        num_transformer_layers: int = 1,
        dropout: float = 0.1,
        num_users: int = 0,
        user_embed_dim: int = 32,
        finetune_bert: bool = False,
        unfreeze_layers: int = 3,
        bert_name: str = "bert-base-uncased",
    ):
        """
        논문 아키텍처 (KDD'24):
          content_in_dim : raw content concat 차원 = title(768) ⊕ desc(768) = 1536
          keyword_in_dim : raw keyword concat 차원 = k1 ⊕ k2 ⊕ k3 = 2304
          embed_dim      : FC 투영 후 작업 차원 c_j, k_j (논문 grid search: 256)

        수식 1 : c_j = FC(c_m_j),  sigmoid 활성화, [content_in_dim] → [embed_dim]
        수식 14: k_j = FC([k1;k2;k3]), 활성화 없음,  [keyword_in_dim] → [embed_dim]
        수식 607: dim(e_j) = dim(k_j) → 두 스트림 모두 embed_dim 으로 정렬

        finetune_bert=True 이면 BERT 를 모델에 편입해 title/desc/키워드를 실시간
        인코딩하고 상위 unfreeze_layers 개 인코더 층만 학습(fine-tuning)한다
        (논문 4.1.1절: "we undergo fine-tuning"). frozen 모드에서는 BERT 를
        만들지 않고 외부에서 미리 계산한 임베딩을 그대로 사용한다.
        """
        super().__init__()

        # ── BERT (fine-tuning 모드에서만 생성) ───────────────────────
        self.finetune_bert = finetune_bert
        self.unfreeze_layers = unfreeze_layers
        if finetune_bert:
            from transformers import BertModel
            # eager 어텐션: 층별 수동 호출(freeze 캐싱)에서 additive mask [B,1,1,L] 를
            # 그대로 사용하기 위함 (SDPA 는 4D mask 형태를 까다롭게 요구).
            self.bert = BertModel.from_pretrained(bert_name)
            self._freeze_bert(unfreeze_layers)

        # 수식 1: 콘텐츠 투영 c_j = FC(c_m_j) + sigmoid.  [1536] → [embed_dim]
        self.content_proj = nn.Linear(content_in_dim, embed_dim)

        # 분리 모듈 (논문: 모든 레이어를 embed_dim 그대로 유지, 차원 축소 없음)
        self.disentangler = DisentanglingModule(
            embed_dim, num_polarity_classes, dropout
        )

        # 수식 14: 키워드 투영 k_j = FC([k¹;k²;k³]) — FC만, 활성화/LayerNorm 없음.
        # [keyword_in_dim=2304] → [embed_dim]
        self.keyword_proj = nn.Linear(keyword_in_dim, embed_dim)

        # High Level 관심사 모듈
        self.high_learner = InterestLearner(
            embed_dim, num_heads, num_transformer_layers, dropout
        )
        # Low Level 관심사 모듈
        self.low_learner = InterestLearner(
            embed_dim, num_heads, num_transformer_layers, dropout
        )

        # 사용자 ID 임베딩 (논문 수식 19, 논문: 32차원)
        self.use_user_id = num_users > 0
        self.user_embed_dim = user_embed_dim
        if self.use_user_id:
            self.user_embedding = nn.Embedding(num_users + 1, user_embed_dim, padding_idx=0)
        self.aggregation = InterestAggregation(embed_dim, user_embed_dim, dropout, use_user_id=self.use_user_id)

        # 점수 온도(temperature): score = sigmoid(scale · cos(u, e_c)) (수식 20)
        # 정규화 안 된 임베딩의 내적이 폭발해 sigmoid가 포화하고 gradient가
        # 발산하는 것을 방지. CLIP 방식의 학습 가능 로그-스케일 (clamp로 상한).
        self.logit_scale = nn.Parameter(torch.log(torch.tensor(10.0)))

    def _proj_content(self, x: torch.Tensor) -> torch.Tensor:
        """수식 1: c_j = FC(c_m_j) with sigmoid.  [..., content_in_dim] → [..., embed_dim]."""
        return torch.sigmoid(self.content_proj(x))

    # ------------------------------------------------------------------
    # BERT fine-tuning (finetune_bert=True 일 때만 사용)
    # ------------------------------------------------------------------

    def _freeze_bert(self, unfreeze_layers: int):
        """임베딩+하위 층 freeze, 상위 unfreeze_layers 개 인코더 층만 학습."""
        for p in self.bert.parameters():
            p.requires_grad = False
        layers = self.bert.encoder.layer            # 총 12층
        if unfreeze_layers > 0:
            for layer in layers[-unfreeze_layers:]:
                for p in layer.parameters():
                    p.requires_grad = True

    def _cls(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        BERT [CLS] 임베딩 → [M, 768].
        mask 가 전부 0 인 행(누락 필드)은 NaN 방지를 위해 [PAD] 하나를 attend 시킨 뒤
        출력을 영벡터로 덮어써 '누락 = 0' 을 보장한다.
        """
        empty = (mask.sum(dim=1) == 0)              # [M] bool
        safe_mask = mask.clone()
        if empty.any():
            safe_mask[empty, 0] = 1                 # 최소 1토큰 attend → softmax NaN 방지
        cls = self.bert(input_ids=ids, attention_mask=safe_mask).last_hidden_state[:, 0, :]
        cls = cls * (~empty).float().unsqueeze(1)   # 누락 행 → 0
        return cls

    def encode_news(self, tok: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """
        토큰 배치 → (content[M,1536], keyword[M,2304]).
          tok: {title_ids,title_mask, desc_ids,desc_mask, k1_ids,k1_mask, k2_.., k3_..}
        수식 1·14 이전의 raw concat 을 생성 (FC 투영은 forward 내부에서 수행).
        """
        title = self._cls(tok["title_ids"], tok["title_mask"])   # [M,768]
        desc  = self._cls(tok["desc_ids"],  tok["desc_mask"])     # [M,768]
        content = torch.cat([title, desc], dim=1)                 # [M,1536]

        ks = [self._cls(tok[f"k{i}_ids"], tok[f"k{i}_mask"]) for i in (1, 2, 3)]
        keyword = torch.cat(ks, dim=1)                            # [M,2304]
        return content, keyword

    # ------------------------------------------------------------------
    # freeze 캐싱: 동결된 하위층 출력을 미리 계산(캐시)하고 학습 땐 상위층만 실행.
    # 수학적으로 full-BERT 와 동일하며, 하위층 재계산을 없애 5~6배 빠름.
    # ------------------------------------------------------------------

    def _score(self, u: torch.Tensor, cand_clean: torch.Tensor) -> torch.Tensor:
        """수식 20: 코사인 유사도 × 온도 → sigmoid. logit을 유계로 유지."""
        u_n = F.normalize(u, dim=-1)
        e_n = F.normalize(cand_clean, dim=-1)
        scale = self.logit_scale.clamp(max=4.6).exp()  # exp(4.6) ≈ 100 상한
        return torch.sigmoid(scale * (u_n * e_n).sum(dim=-1))

    # ------------------------------------------------------------------
    def forward(
        self,
        ctx_content: torch.Tensor,  # [B, S, D]
        ctx_keyword: torch.Tensor,  # [B, S, D]
        cand_content: torch.Tensor,  # [B, D]
        cand_keyword: torch.Tensor,  # [B, D]
        padding_mask: torch.Tensor | None = None,  # [B, S] bool
        ctx_polarity: torch.Tensor | None = None,  # [B, S] long 0/1/2
        ctx_veracity: torch.Tensor | None = None,  # [B, S] long 0/1
        cand_polarity: torch.Tensor | None = None,  # [B]   long
        cand_veracity: torch.Tensor | None = None,  # [B]   long
        user_id: torch.Tensor | None = None,        # [B]   long
    ):
        """
        반환:
            score    : [B]   시그모이드 예측 점수
            pol_ctx  : 스칼라 — 컨텍스트 편향 분리 손실  (l^ctx_P, 논문 4.4절)
            pol_cand : 스칼라 — 후보 편향 분리 손실      (l^cand_P)
            ver_ctx  : 스칼라 — 컨텍스트 진위 분리 손실  (l^ctx_V)
            ver_cand : 스칼라 — 후보 진위 분리 손실      (l^cand_V)

        트레이너 총 손실 (논문 4.4절):
            L = λ·l_rec + γ·(l^ctx_P + l^cand_P) + (l^ctx_V + l^cand_V)
        컨텍스트 손실은 1회만 반영해야 하므로 ctx/cand를 분리해서 반환.
        """
        B, S = ctx_content.shape[0], ctx_content.shape[1]

        # ── 1. 컨텍스트 뉴스 분리 ────────────────────────────────────
        # 수식 1: raw content(1536) → FC(sigmoid) → c_j(embed_dim) 후 분리
        flat_content = self._proj_content(ctx_content.reshape(B * S, -1))  # [B*S, embed_dim]
        flat_polarity = (
            ctx_polarity.reshape(B * S) if ctx_polarity is not None else None
        )
        flat_veracity = (
            ctx_veracity.reshape(B * S) if ctx_veracity is not None else None
        )

        ctx_clean_flat, pol_ctx, ver_ctx = self.disentangler(
            flat_content, flat_polarity, flat_veracity
        )
        ctx_clean = ctx_clean_flat.reshape(B, S, -1)  # [B, S, embed_dim]

        # ── 2. 후보 뉴스 분리 ────────────────────────────────────────
        cand_content_proj = self._proj_content(cand_content)  # [B, embed_dim]
        cand_clean, pol_cand, ver_cand = self.disentangler(
            cand_content_proj, cand_polarity, cand_veracity
        )

        # ── 3. 키워드 투영 ───────────────────────────────────────────
        ctx_kw_proj = self.keyword_proj(ctx_keyword)  # [B, S, D]
        cand_kw_proj = self.keyword_proj(cand_keyword)  # [B, D]

        # ── 4. 계층적 관심사 학습 (수식 15-16): 입력과 동일 길이 출력 ─
        K_tilde = self.high_learner(ctx_kw_proj, padding_mask)  # [B, S, D]
        E_tilde = self.low_learner(ctx_clean, padding_mask)  # [B, S, D]

        # ── 5. 관심사 통합 (수식 17-19) ─────────────────────────────
        user_emb = None
        if self.use_user_id and user_id is not None:
            user_emb = self.user_embedding(user_id)  # [B, user_embed_dim]
        u = self.aggregation(K_tilde, E_tilde, cand_kw_proj, cand_clean, padding_mask, user_emb)  # [B, D]

        # ── 6. 다음 뉴스 예측 점수 계산 (수식 20) ───────────────────
        score = self._score(u, cand_clean)  # [B]

        return score, pol_ctx, pol_cand, ver_ctx, ver_cand

    # ------------------------------------------------------------------
    # 추론 헬퍼 메서드
    # ------------------------------------------------------------------

    @torch.no_grad()
    def encode_all_news(
        self,
        content_emb: torch.Tensor,
        keyword_emb: torch.Tensor,
        batch_size: int = 512,
    ) -> dict:
        """
        모든 뉴스의 정제 임베딩과 투영된 키워드 임베딩을 사전 계산.
        평가 전 한 번 호출해 반복 계산을 방지.
        """
        self.eval()
        N = content_emb.size(0)
        dev = next(self.parameters()).device

        cleans, keywords = [], []
        for start in range(0, N, batch_size):
            c = content_emb[start : start + batch_size].to(dev)  # raw [b, content_in_dim]
            k = keyword_emb[start : start + batch_size].to(dev)  # raw [b, keyword_in_dim]
            e_clean, _, _ = self.disentangler(self._proj_content(c))  # 수식 1 투영 후 분리
            k_proj = self.keyword_proj(k)                             # 수식 14 투영
            cleans.append(e_clean.cpu())
            keywords.append(k_proj.cpu())

        return {
            "clean": torch.cat(cleans, dim=0),
            "keyword": torch.cat(keywords, dim=0),
            "content": content_emb.cpu(),  # predict_veracity용 원본 임베딩
        }

    @torch.no_grad()
    def score_candidates(
        self,
        ctx_content: torch.Tensor,  # [S, D]
        ctx_keyword: torch.Tensor,  # [S, D]
        padding_mask: torch.Tensor,  # [S] bool
        news_cache: dict,
        candidate_ids: torch.Tensor,  # [C]
        user_id: int | None = None,   # 스칼라 유저 ID
    ) -> torch.Tensor:
        """
        단일 사용자에 대해 모든 후보 뉴스의 점수를 계산.
        encode_all_news()로 사전 계산된 news_cache를 사용.
        반환: 점수 [C].
        """
        self.eval()
        dev = next(self.parameters()).device
        C = candidate_ids.size(0)

        cand_clean   = news_cache["clean"][candidate_ids].to(dev)    # [C, D]
        cand_keyword = news_cache["keyword"][candidate_ids].to(dev)  # [C, D]

        # ── 컨텍스트는 모든 후보에 공통 → 1번만 계산 ──────────────
        ctx_c_dev = ctx_content.to(dev)     # [S, content_in_dim] raw
        ctx_k_dev = ctx_keyword.to(dev)     # [S, keyword_in_dim] raw
        mask_1    = padding_mask.to(dev)    # [S]

        # 분리: S개 아이템만 처리 (기존: C*S개). 수식 1·14 투영 후 처리.
        ctx_clean_s, _, _ = self.disentangler(self._proj_content(ctx_c_dev))  # [S, embed_dim]
        ctx_kw_proj_s     = self.keyword_proj(ctx_k_dev)                       # [S, embed_dim]

        # 트랜스포머: 배치 1로 1회 실행 (기존: 배치 C로 1회 = C배 연산)
        K_tilde_1 = self.high_learner(
            ctx_kw_proj_s.unsqueeze(0), mask_1.unsqueeze(0)
        ).squeeze(0)  # [S, D]
        E_tilde_1 = self.low_learner(
            ctx_clean_s.unsqueeze(0), mask_1.unsqueeze(0)
        ).squeeze(0)  # [S, D]

        # 집계: 후보마다 쿼리가 다르므로 C로 확장 (.contiguous()로 메모리 연속 보장)
        K_tilde = K_tilde_1.unsqueeze(0).expand(C, -1, -1).contiguous()  # [C, S, D]
        E_tilde = E_tilde_1.unsqueeze(0).expand(C, -1, -1).contiguous()  # [C, S, D]
        mask    = mask_1.unsqueeze(0).expand(C, -1)                       # [C, S]

        user_emb_expanded = None
        if self.use_user_id and user_id is not None:
            uid_t = torch.tensor([user_id], dtype=torch.long, device=dev)
            user_emb_expanded = self.user_embedding(uid_t).expand(C, -1)  # [C, user_embed_dim]
        u = self.aggregation(K_tilde, E_tilde, cand_keyword, cand_clean, mask, user_emb_expanded)
        scores = self._score(u, cand_clean)  # [C]
        return scores.cpu()

    @torch.no_grad()
    def predict_veracity(self, content_emb: torch.Tensor) -> torch.Tensor:
        """
        raw content 임베딩(content_in_dim)으로 각 뉴스의 P(가짜)를 반환.
        수식 1 투영을 먼저 적용한 뒤 disentangler로 진위 예측.
        """
        return self.disentangler.predict_veracity(self._proj_content(content_emb))

    @torch.no_grad()
    def is_fake(
        self, content_emb: torch.Tensor, threshold: float = 0.5
    ) -> torch.Tensor:
        """가짜뉴스로 예측된 항목에 True인 불 마스크를 반환 (raw content 입력)."""
        return self.predict_veracity(content_emb) >= threshold
