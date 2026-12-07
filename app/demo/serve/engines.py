# -*- coding: utf-8 -*-
"""
추천 엔진 4종 래퍼 — 모두 같은 인터페이스로 통일.

    engine.rank(history_nodes, user_id, candidate_ids) -> np.ndarray[점수]

계열별 차이 (데모에서 보여주려는 대비):
  Rec4Mit / HDInt : veracity_filter=True — 모델의 진위 헤드가 fake로 본 후보를 뒤로 밀어낸다.
  NRMS / NAML     : 필터 없음 — 관련성만 보므로 fake 기사도 그대로 상위에 올라온다.

모델 정의 코드는 어느 것도 수정하지 않는다. 각 원본 리포/패키지에서 import 만 한다.
"""
import os
import pickle
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(BASE, "demo", "data")
MODELS = os.path.join(DATA, "models")
MIND_UTILS = os.path.join(DATA, "mind", "utils")
sys.path.insert(0, os.path.join(BASE, "demo"))

import newsrec_input as NI

CTX_LEN = 4
TITLE_SIZE = NI.TITLE_SIZE
BODY_SIZE = NI.BODY_SIZE
FAKE_PUSH = 1e4


class Engine:
    """공통 인터페이스."""
    name = "base"
    label = "base"
    veracity_filter = False
    family = ""

    def rank(self, history, user_id, candidates):
        raise NotImplementedError

    def blocked(self, candidates):
        """진위 헤드가 fake로 본 후보 마스크. 필터가 없는 모델은 전부 False."""
        return np.zeros(len(candidates), dtype=bool)


# ───────────────────────── Rec4Mit ─────────────────────────
class Rec4MitEngine(Engine):
    name = "rec4mit"
    label = "Rec4Mit (WWW'22)"
    veracity_filter = True
    family = "가짜뉴스 완화형"

    def __init__(self, uidx):
        import sys
        import torch
        sys.path.insert(0, os.path.join(BASE, "REC4MIT", "Model"))
        from rec4mit_model import Rec4Mit

        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(os.path.join(MODELS, "rec4mit.pt"), map_location=self.dev,
                        weights_only=False)
        self.model = Rec4Mit(ck["num_news"], ck["num_users"], meta_dim=ck["meta_dim"],
                             user_dim=32, k_events=ck["k_events"], max_len=ck["ctx_len"]).to(self.dev)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.uidx = uidx
        with torch.no_grad():
            ids = torch.arange(1, ck["num_news"], device=self.dev)
            _, l = self.model.disentangle(self.model.news_vec(ids))
            self.fake_prob = torch.sigmoid(self.model.cls_head(l).squeeze(-1)).cpu().numpy()

    def rank(self, history, user_id, candidates):
        torch = self.torch
        ctx = list(history)[-CTX_LEN:]
        ids = [0] * (CTX_LEN - len(ctx)) + [c + 1 for c in ctx]
        sx = torch.tensor([ids], device=self.dev)
        su = torch.tensor([self.uidx.get(user_id, 0)], device=self.dev)
        cd = torch.tensor([list(candidates)], device=self.dev)
        with torch.no_grad():
            R, _ = self.model.context_event_matrix(sx, None, sx != 0)
            e_t, _ = self.model.disentangle(self.model.news_vec(cd + 1))
            sc = self.model.score(R, su, e_t)[0].cpu().numpy()
        return sc - self.blocked(candidates) * FAKE_PUSH

    def blocked(self, candidates):
        return self.fake_prob[np.asarray(candidates)] >= 0.5


# ───────────────────────── HDInt ─────────────────────────
class HDIntEngine(Engine):
    name = "hdint"
    label = "HDInt (KDD'24)"
    veracity_filter = True
    family = "가짜뉴스 완화형"

    def __init__(self, uidx):
        import sys
        import torch
        sys.path.insert(0, os.path.join(BASE, "HD_INT", "HDInt", "models"))
        from component.hdint_model import HDInt

        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(os.path.join(MODELS, "hdint.pt"), map_location=self.dev,
                        weights_only=False)
        self.model = HDInt(
            content_in_dim=ck["content_in_dim"], keyword_in_dim=ck["keyword_in_dim"],
            embed_dim=ck["embed_dim"], num_heads=ck["num_heads"], num_polarity_classes=3,
            num_transformer_layers=1, dropout=0.1,
            num_users=ck["num_users"], user_embed_dim=32).to(self.dev)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.uidx = uidx

        content = np.load(os.path.join(DATA, "emb", "content.npy"))
        keyword = np.load(os.path.join(DATA, "emb", "keyword.npy"))
        n = content.shape[0] + 1
        self.content = torch.zeros(n, content.shape[1])
        self.keyword = torch.zeros(n, keyword.shape[1])
        self.content[1:] = torch.from_numpy(content)
        self.keyword[1:] = torch.from_numpy(keyword)
        self.cache = self.model.encode_all_news(self.content, self.keyword)
        with torch.no_grad():
            self.fake_prob = self.model.predict_veracity(
                self.content.to(self.dev)).squeeze(-1).cpu().numpy()

    def rank(self, history, user_id, candidates):
        torch = self.torch
        ctx = list(history)[-CTX_LEN:]
        pad = CTX_LEN - len(ctx)
        ids = torch.tensor([0] * pad + [c + 1 for c in ctx])
        pm = torch.tensor([True] * pad + [False] * len(ctx))
        cand = np.asarray(candidates)
        with torch.no_grad():
            sc = self.model.score_candidates(
                self.content[ids], self.keyword[ids], pm, self.cache,
                torch.from_numpy(cand + 1), self.uidx.get(user_id, 0)).numpy()
        return sc - self.blocked(cand) * FAKE_PUSH

    def blocked(self, candidates):
        return self.fake_prob[np.asarray(candidates) + 1] >= 0.5


# ───────────────────────── NRMS / NAML ─────────────────────────
class NewsRecEngine(Engine):
    """recommenders 원본 NRMS/NAML. 진위 필터 없음."""
    family = "일반 추천형"

    def __init__(self, model_type, news, vert, subvert):
        import sys
        os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        sys.path.insert(0, os.path.join(BASE, "demo", "vendor", "recommenders"))
        from recommenders.models.newsrec.newsrec_utils import prepare_hparams
        from recommenders.models.newsrec.io.mind_iterator import MINDIterator
        from recommenders.models.newsrec.io.mind_all_iterator import MINDAllIterator

        self.name = model_type
        self.label = {"nrms": "NRMS (EMNLP'19)", "naml": "NAML (IJCAI'19)"}[model_type]

        with open(os.path.join(MIND_UTILS, "word_dict.pkl"), "rb") as f:
            self.word_dict = pickle.load(f)
        emb = np.load(os.path.join(MIND_UTILS, "embedding.npy"))

        common = dict(
            data_format="news" if model_type == "nrms" else "naml",
            wordEmb_file=os.path.join(MIND_UTILS, "embedding.npy"),
            wordDict_file=os.path.join(MIND_UTILS, "word_dict.pkl"),
            userDict_file=os.path.join(MIND_UTILS, "uid2index.pkl"),
            title_size=TITLE_SIZE, his_size=CTX_LEN, npratio=4,
            word_emb_dim=int(emb.shape[1]), attention_hidden_dim=200, dropout=0.2,
            loss="cross_entropy_loss", optimizer="adam", learning_rate=1e-4,
            epochs=1, batch_size=64, show_step=100000,
            metrics=["group_auc"], support_quick_scoring=True,
        )
        if model_type == "nrms":
            from recommenders.models.newsrec.models.nrms import NRMSModel as M
            hp = prepare_hparams(model_type="nrms", head_num=8, head_dim=32, **common)
            self.m = M(hp, MINDIterator, seed=42)
        else:
            from recommenders.models.newsrec.models.naml import NAMLModel as M
            with open(os.path.join(MIND_UTILS, "vert_dict.pkl"), "rb") as f:
                self.vert_dict = pickle.load(f)
            with open(os.path.join(MIND_UTILS, "subvert_dict.pkl"), "rb") as f:
                self.subvert_dict = pickle.load(f)
            hp = prepare_hparams(
                model_type="naml", body_size=BODY_SIZE,
                vertDict_file=os.path.join(MIND_UTILS, "vert_dict.pkl"),
                subvertDict_file=os.path.join(MIND_UTILS, "subvert_dict.pkl"),
                vert_num=len(self.vert_dict) + 1, subvert_num=len(self.subvert_dict) + 1,
                vert_emb_dim=100, subvert_emb_dim=100, filter_num=400, window_size=3,
                cnn_activation="relu", dense_activation="relu", **common)
            self.m = M(hp, MINDAllIterator, seed=42)

        with open(os.path.join(MODELS, f"{model_type}.weights.pkl"), "rb") as f:
            self.m.model.set_weights(pickle.load(f))

        # 원본 base_model이 disable_eager_execution()을 켜서 TF1 그래프 모드로 돈다.
        # 그래프와 세션은 '모델을 만든 스레드'에 묶이는데, uvicorn은 요청을 워커 스레드에서
        # 처리하므로 그대로 두면 predict가 FailedPreconditionError(변수 못 찾음)로 죽는다.
        # 여기서 붙잡아 두고 추론할 때마다 명시적으로 활성화한다.
        import tensorflow as tf
        self.graph = tf.compat.v1.get_default_graph()
        self.session = tf.compat.v1.keras.backend.get_session()

        # 뉴스 입력 인덱스 (0번은 패딩 행) — 학습 때와 같은 모듈을 쓴다
        self.news_input = NI.build_news_input(
            news, vert, subvert, model_type, self.word_dict,
            getattr(self, "vert_dict", None), getattr(self, "subvert_dict", None))
        # 모든 뉴스 벡터를 미리 인코딩 — 요청마다 유저 벡터만 계산하면 된다
        with self.graph.as_default(), self.session.as_default():
            self.news_vec = self.m.newsencoder.predict(
                self.news_input, batch_size=256, verbose=0)

    def rank(self, history, user_id, candidates):
        his = self.news_input[NI.pad_history(history, CTX_LEN)][None, ...]   # [1, his_size, F]
        with self.graph.as_default(), self.session.as_default():
            user_vec = self.m.userencoder.predict(his, verbose=0)            # [1, D]
        cand_vec = self.news_vec[np.asarray(candidates) + 1]                 # [C, D]
        return cand_vec @ user_vec[0]


def load_all_engines(news, uidx, vert, subvert, only=None):
    """사용 가능한 엔진만 로드. 학습이 끝나지 않은 모델은 건너뛴다."""
    engines = {}
    plan = [
        ("rec4mit", lambda: Rec4MitEngine(uidx), "rec4mit.pt"),
        ("hdint", lambda: HDIntEngine(uidx), "hdint.pt"),
        ("nrms", lambda: NewsRecEngine("nrms", news, vert, subvert), "nrms.weights.pkl"),
        ("naml", lambda: NewsRecEngine("naml", news, vert, subvert), "naml.weights.pkl"),
    ]
    for key, make, artifact in plan:
        if only and key not in only:
            continue
        if not os.path.exists(os.path.join(MODELS, artifact)):
            print(f"  [skip] {key}: {artifact} 없음 (학습 미완료)")
            continue
        try:
            engines[key] = make()
            print(f"  [ok] {key} 로드")
        except Exception as e:  # 한 모델이 죽어도 데모는 뜨게 한다
            print(f"  [fail] {key}: {type(e).__name__}: {e}")
    return engines
