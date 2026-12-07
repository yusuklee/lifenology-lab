# LIFENOLOGY LAB

네이버 뉴스 real 1,000건 + LLM 생성 fake 1,000건 위에서 추천 모델 4종을 갈아끼우며
"추천 결과의 진짜/가짜 구성이 어떻게 달라지는가"를 보여주는 데모.

**Docker 이미지**: [yusuklee/lifenology-lab](https://hub.docker.com/r/yusuklee/lifenology-lab) (모델·데이터 포함, CPU 전용)

```
docker run -p 7860:7860 yusuklee/lifenology-lab:latest
```

→ http://127.0.0.1:7860

| 모델 | 진위 필터 | 추천 상위 5개 중 진짜 비율 (RT@5) |
|---|---|---|
| Rec4Mit (WWW'22) | ON | **1.000** |
| HDInt (KDD'24) | ON | **1.000** |
| NRMS (EMNLP'19) | 없음 | 0.574 |
| NAML (IJCAI'19) | 없음 | 0.563 |

NRMS/NAML은 [recommenders-team/recommenders](https://github.com/recommenders-team/recommenders)
원본 구현을 수정 없이 import 한다.

## 화면

### 1. 모델 비교

한 화면에서 **일반 뉴스추천(NR)** 과 **진짜뉴스 추천(TNR)** 의 결과를 좌우로 나란히 비교한다.

![모델 비교 화면](docs/screens/compare.png)

- 각 열에서 모델을 바꾸면 그 즉시 재추론한다 (왼쪽 NRMS·NAML / 오른쪽 Rec4Mit·HDInt)
- 상단 카테고리 칩 — 질병 · 건강 · 보험 · AI · 기술 · 생활 · 법
- 열 상단의 **Reliability** — 추천 결과 중 진짜뉴스 비율
- 기사 카드 색 띠 — 초록 = REAL, 주황 = FAKE

사용자 1은 가짜뉴스를 주로 읽은 사용자다. 위 화면에서 NRMS는 추천 12건 중 5건이 가짜이고,
Rec4Mit은 0건이다.

### 2. 사용자 열람 구성

우측 상단 사용자 버튼 — THIS WEEK / THIS MONTH / ALL TIME 열람 기록의 진짜·가짜 구성.
Reset User 로 시연 출발 상태로 되돌린다.

![사용자 열람 구성](docs/screens/user.png)

### 3. 기사

기사를 열면 **VERACITY CHECK**(klue/bert-base 탐지기 판정)와, 그 기사를 누른 열의
모델이 추천한 관련 기사가 이어진다.

![기사 화면](docs/screens/article.png)

## 실행

### Docker

```
docker run -p 7860:7860 yusuklee/lifenology-lab:latest
```

직접 빌드: `docker build -t lifenology-lab .`
추론만 하므로 GPU가 필요 없다. 모델 4종을 메모리에 올리는 데 시간이 조금 걸린다.

Hugging Face Spaces 에 올리는 방법은 [DEPLOY.md](DEPLOY.md).

### 폴더

| 폴더 | 내용 |
| --- | --- |
| `app/demo/serve/` | FastAPI 서버 (`app.py`), 추천 엔진 4종 로드·추론 (`engines.py`) |
| `app/demo/web/` | 화면 (비교 화면 · 기사 화면) |
| `app/demo/data/` | 기사 · 임베딩 · 모델 가중치 · 탐지기 판정 |
| `app/demo/vendor/recommenders/` | NRMS / NAML 원본 구현 |
| `app/REC4MIT/`, `app/HD_INT/` | Rec4Mit · HDInt 모델 코드 |
| `build_payload.py` | 서버가 실제로 읽는 파일만 모아 `app/` 을 다시 만든다 |

## 알아둘 한계

- 가짜 기사 본문은 LLM 합성문이다. 탐지기 정확도(out-of-fold 99.9%)는 실세계 허위정보 탐지가
  아니라 "이 생성기의 문체 판별" 성능에 가깝다.
- 사용자 열람 기록과 열람 시각은 합성 데이터다.
- 진짜 기사 본문·이미지는 원문 링크에서 수집했고, 가짜 기사는 합성 본문에 짝이 되는
  진짜 기사의 이미지를 붙였다.

## 출처 · 라이선스

- 추천 모델 **NRMS / NAML** — [recommenders-team/recommenders](https://github.com/recommenders-team/recommenders)
  (MIT License, © Microsoft Corporation). 원본 구현을 수정 없이 사용했고 LICENSE 전문을
  `demo/vendor/recommenders/LICENSE` 에 포함했다.
- **Rec4Mit** — Wang et al., *Veracity-aware and Event-driven Personalized News Recommendation
  for Fake News Mitigation*, WWW 2022. 논문 수식 기반 자체 구현.
- **HDInt** — *A Hierarchical and Disentangling Interest Learning Framework for Unbiased and
  True News Recommendation*, KDD 2024. 자체 구현.
- **가짜뉴스 탐지기** — [klue/bert-base](https://huggingface.co/klue/bert-base) 파인튜닝.
- **문장 임베딩** — [jhgan/ko-sroberta-multitask](https://huggingface.co/jhgan/ko-sroberta-multitask).
- **뉴스 기사 본문·이미지** — 네이버 뉴스 및 각 언론사. **저작권은 각 언론사에 있다.**
  연구·데모 목적의 표시이며 재배포를 허용하지 않는다.
- 가짜 기사 본문은 LLM으로 생성한 합성 텍스트다. 실제 보도가 아니다.
