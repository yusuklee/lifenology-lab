<h1 align="center">LIFENOLOGY LAB</h1>

<h4 align="center">추천 모델을 바꾸면 추천 결과의 진짜·가짜 뉴스 구성이 어떻게 달라지는지, 한 화면에서 나란히 비교하는 데모</h4>

<p align="center">
  <a href="https://hub.docker.com/r/yusuklee/lifenology-lab"><img src="https://img.shields.io/docker/pulls/yusuklee/lifenology-lab" alt="Docker Pulls"></a>
  <a href="https://hub.docker.com/r/yusuklee/lifenology-lab"><img src="https://img.shields.io/docker/image-size/yusuklee/lifenology-lab/latest" alt="Docker Image Size"></a>
  <img src="https://img.shields.io/badge/python-3.11-blue" alt="Python 3.11">
  <img src="https://img.shields.io/badge/FastAPI-PyTorch%20%2B%20TensorFlow-teal" alt="FastAPI, PyTorch, TensorFlow">
</p>

<p align="center">
  <a href="#빠른-실행">빠른 실행</a> •
  <a href="#화면">화면</a> •
  <a href="#동작-방식">동작 방식</a> •
  <a href="#모델과-결과">모델과 결과</a> •
  <a href="#알아둘-한계">한계</a>
</p>

<p align="center">
  <img src="docs/demo.gif" width="860" alt="LIFENOLOGY LAB 데모: 모델 비교 → 모델 바꾸기 → 사용자 열람 구성 → 기사">
</p>

네이버 뉴스 real 1,000건 + LLM 생성 fake 1,000건 위에서 추천 모델 4종을 갈아 끼운다.
같은 사용자에게 **일반 뉴스추천(NRMS · NAML)** 은 가짜 기사를 그대로 올리고,
**진짜뉴스 추천(Rec4Mit · HDInt)** 은 가짜로 본 후보를 뒤로 밀어낸다. 그 차이를 숫자와 카드로 보여 준다.

## 무엇을 볼 수 있나

- **좌우 비교** — 왼쪽 일반 뉴스추천(NR), 오른쪽 진짜뉴스 추천(TNR). 같은 사용자의 추천 결과
- **모델 바꾸기** — 열마다 모델을 누르면 그 자리에서 다시 추론한다 (왼쪽 NRMS · NAML / 오른쪽 Rec4Mit · HDInt)
- **Reliability** — 추천 12건 중 진짜뉴스 비율. 오른쪽 열은 "가짜뉴스 N건이 감지되어 추천에서 제외되었습니다"도 표시
- **카테고리 칩** — 질병 · 건강 · 보험 · AI · 기술 · 생활 · 법
- **사용자 열람 구성** — THIS WEEK / THIS MONTH / ALL TIME 에 읽은 기사의 진짜·가짜 비율
- **VERACITY CHECK** — 기사를 열면 가짜뉴스 탐지기(klue/bert-base)의 판정과 확률

## 빠른 실행

```bash
docker run -p 7860:7860 yusuklee/lifenology-lab:latest
```

그다음 http://localhost:7860 을 연다. 모델과 데이터가 이미지에 들어 있고 GPU 는 필요 없다.
모델 4종을 메모리에 올리느라 첫 화면까지 시간이 조금 걸린다.

직접 빌드하려면:

```bash
git clone https://github.com/yusuklee/lifenology-lab
cd lifenology-lab
docker build -t lifenology-lab .
docker run -p 7860:7860 lifenology-lab
```

## 화면

### 모델 비교

사용자 1은 가짜뉴스를 주로 읽은 사용자다. NRMS 는 추천 12건 중 5건이 가짜이고(Reliability 58%), Rec4Mit 은 0건이다(100%).
기사 카드 위의 색 띠는 초록 = REAL, 주황 = FAKE.

<img src="docs/screens/compare.png" width="860" alt="모델 비교 화면">

### 사용자 열람 구성 · 기사

| 사용자 열람 구성 | 기사 |
|:--:|:--:|
| ![사용자 열람 구성](docs/screens/user.png) | ![기사 화면](docs/screens/article.png) |
| <sup>우측 상단 사용자 버튼. 기간별로 읽은 기사의 진짜·가짜 구성, Reset User 로 시연 출발 상태로 복귀</sup> | <sup>VERACITY CHECK 와 본문. 아래로 그 기사를 누른 열의 모델이 추천한 관련 기사가 이어진다</sup> |

> 화면 그림 속 기사 사진은 저작권 때문에 모자이크했다. 실행하면 원래 그림이 보인다.

## 동작 방식

```mermaid
flowchart LR
    R["네이버 뉴스<br>real 1,000건"] --> N[("기사 2,000건")]
    F["LLM 생성<br>fake 1,000건"] --> N
    U["합성 사용자 열람 기록<br>3,684명"] --> E
    N --> E{"추천 엔진 4종<br>같은 인터페이스"}
    E --> NR["NRMS · NAML<br>관련성만 본다"]
    E --> TNR["Rec4Mit · HDInt<br>진위 헤드가 fake 로 본 후보를<br>뒤로 민다"]
    NR --> W["FastAPI<br>좌우 비교 화면"]
    TNR --> W
    N --> D["klue/bert-base 탐지기<br>기사별 fake 확률"]
    D --> W
```

- **엔진 4종을 한 인터페이스로** — `engine.rank(history, user_id, candidates) → 점수`. 모델 정의 코드는 수정하지 않고 원본 저장소·패키지에서 import 만 한다 (`app/demo/serve/engines.py`)
- **진위 필터** — Rec4Mit · HDInt 는 모델 안의 진위 헤드가 fake 확률 0.5 이상으로 본 후보의 점수를 크게 깎아 뒤로 민다. NRMS · NAML 에는 필터가 없다
- **탐지기는 화면 표시용** — 기사 화면의 VERACITY CHECK 는 따로 학습한 klue/bert-base 탐지기의 out-of-fold 판정을 미리 계산해 둔 값이다
- **서빙** — 추론만 하므로 CPU 로 돈다. 모델 4종을 한 프로세스에 올리고 워커는 1개

## 모델과 결과

공통 테스트 세트 811건(`app/demo/data/eval_common.json`)에서 잰 값이다. RT@k 는 추천 상위 k개 중 진짜뉴스 비율.
모델별 전체 수치는 `app/demo/data/models/*_metrics.json` 에 있다.

| 모델 | 진위 필터 | HR@10 | NDCG@10 | RT@5 | RT@10 |
|---|:--:|--:|--:|--:|--:|
| Rec4Mit (WWW'22) | ON | 0.7312 | 0.4716 | **1.000** | **1.000** |
| HDInt (KDD'24) | ON | 0.3453 | 0.1711 | **1.000** | **1.000** |
| NRMS (EMNLP'19) | 없음 | 0.5906 | 0.3280 | 0.574 | 0.550 |
| NAML (IJCAI'19) | 없음 | 0.6535 | 0.3610 | 0.563 | 0.544 |

가짜뉴스 탐지기(klue/bert-base)는 5-fold, (real, fake) 짝 단위 분할의 out-of-fold 예측으로 정확도 99.9% 다.
이 숫자가 뜻하는 바는 아래 한계에 적었다.

## 기술 스택

- **서버** — FastAPI, Uvicorn
- **추천 모델** — PyTorch(Rec4Mit · HDInt 자체 구현), TensorFlow + tf-keras(NRMS · NAML, [recommenders](https://github.com/recommenders-team/recommenders) 원본 구현)
- **탐지 · 임베딩** — klue/bert-base 파인튜닝, jhgan/ko-sroberta-multitask
- **화면** — HTML · CSS · JavaScript (프레임워크 없음)
- **배포** — Docker(CPU 전용 이미지), Hugging Face Spaces ([DEPLOY.md](DEPLOY.md))

<details>
<summary><b>폴더 구조</b></summary>

| 폴더 | 내용 |
| --- | --- |
| `app/demo/serve/` | FastAPI 서버 (`app.py`), 추천 엔진 4종 로드·추론 (`engines.py`) |
| `app/demo/web/` | 화면 (비교 화면 · 기사 화면) |
| `app/demo/data/` | 기사 · 임베딩 · 모델 가중치 · 탐지기 판정 · 평가 수치 |
| `app/demo/vendor/recommenders/` | NRMS / NAML 원본 구현 |
| `app/REC4MIT/`, `app/HD_INT/` | Rec4Mit · HDInt 모델 코드 |
| `build_payload.py` | 서버가 실제로 읽는 파일만 모아 `app/` 을 다시 만든다 |
| `Dockerfile`, `requirements.txt` | CPU 전용 이미지 정의 |

</details>

## 알아둘 한계

- 가짜 기사 본문은 LLM 합성문이다. 탐지기 정확도(out-of-fold 99.9%)는 실세계 허위정보 탐지가
  아니라 "이 생성기의 문체 판별" 성능에 가깝다.
- 사용자 열람 기록과 열람 시각은 합성 데이터다.
- 진짜 기사 본문·이미지는 원문 링크에서 수집했고, 가짜 기사는 합성 본문에 짝이 되는
  진짜 기사의 이미지를 붙였다.

## 출처 · 라이선스

- 추천 모델 **NRMS / NAML** — [recommenders-team/recommenders](https://github.com/recommenders-team/recommenders)
  (MIT License, © Microsoft Corporation). 원본 구현을 수정 없이 사용했고 LICENSE 전문을
  `app/demo/vendor/recommenders/LICENSE` 에 포함했다.
- **Rec4Mit** — Wang et al., *Veracity-aware and Event-driven Personalized News Recommendation
  for Fake News Mitigation*, WWW 2022. 논문 수식 기반 자체 구현.
- **HDInt** — *A Hierarchical and Disentangling Interest Learning Framework for Unbiased and
  True News Recommendation*, KDD 2024. 자체 구현.
- **가짜뉴스 탐지기** — [klue/bert-base](https://huggingface.co/klue/bert-base) 파인튜닝.
- **문장 임베딩** — [jhgan/ko-sroberta-multitask](https://huggingface.co/jhgan/ko-sroberta-multitask).
- **뉴스 기사 본문·이미지** — 네이버 뉴스 및 각 언론사. **저작권은 각 언론사에 있다.**
  연구·데모 목적의 표시이며 재배포를 허용하지 않는다.
- 가짜 기사 본문은 LLM으로 생성한 합성 텍스트다. 실제 보도가 아니다.
