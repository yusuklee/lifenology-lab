# 배포 — Hugging Face Spaces (무료)

무료 CPU Space는 **16GB RAM / 2 vCPU**다. 이 데모가 모델 4종을 올려 쓰는 1.9GB를 여유 있게 받는다.
코드 수정 없이 지금 상태 그대로 올라간다.

```
deploy/
├── Dockerfile          컨테이너 정의 (torch CPU 휠 + tensorflow-cpu)
├── requirements.txt
├── README.md           Space 설정 (sdk: docker, app_port: 7860)
├── .gitattributes      .pt / .npy / .pkl 은 Git LFS
└── app/                서버가 실제로 읽는 파일만 (113MB)
```

`app/` 은 `python deploy/build_payload.py` 로 다시 만들 수 있다.
학습용 파일(탐지기 체크포인트 443MB, MIND tsv, 폴드 json 189MB)은 전부 빠져 있다.

---

## 1. Space 만들기

https://huggingface.co/new-space

- Owner: 본인 계정
- Space name: `lifenology-lab` (원하는 이름)
- License: 아무거나
- **Space SDK: Docker** → **Blank** 선택
- Hardware: **CPU basic (free)**
- Visibility: Public 또는 Private (무료에서 둘 다 됨)

## 2. 올리기

Git Bash에서:

```bash
cd "C:/Users/USER/Desktop/라이프놀로지데모/deploy"

git init
git lfs install
git add .gitattributes
git add Dockerfile requirements.txt README.md app
git commit -m "LIFENOLOGY LAB 데모"

git remote add origin https://huggingface.co/spaces/<본인계정>/lifenology-lab
git branch -M main
git push -u origin main
```

`git push` 할 때 사용자명은 HF 계정명, 비밀번호는 **Access Token**을 넣는다.
토큰은 https://huggingface.co/settings/tokens 에서 **write** 권한으로 발급한다.

## 3. 확인

푸시하면 Space가 자동으로 이미지를 빌드한다. **첫 빌드 8~15분** (torch·TF 설치 때문).
Space 페이지의 **Logs** 탭에서 진행 상황이 보인다.

```
추천 엔진 로드 ...
  [ok] rec4mit 로드
  [ok] hdint 로드
  [ok] nrms 로드
  [ok] naml 로드
준비 완료 — 엔진 4종
```

이 로그가 나오면 완료다. 주소는 `https://huggingface.co/spaces/<계정>/lifenology-lab`.

---

## 알아둘 점

- **슬립**: 며칠 접속이 없으면 Space가 멈춘다. 다시 열면 부팅에 1~2분.
- **모델 로딩**: 컨테이너 시작 후 엔진 4종을 올리는 데 60~90초 걸린다. 그 사이 요청은 실패한다.
  Dockerfile의 HEALTHCHECK `start-period=180s` 가 이 시간을 감안한 값이다.
- **열람 기록**: 서버 메모리에만 쌓이므로 Space가 재시작되면 초기화된다.
- **이미지**: 기사 썸네일은 각 언론사 서버에서 직접 불러온다. 그쪽이 핫링크를 막으면 회색 자리로 보인다.

## 파일을 다시 만들어야 할 때

모델을 재학습했거나 데이터를 바꿨다면:

```bash
python deploy/build_payload.py     # app/ 다시 조립
cd deploy && git add app && git commit -m "update" && git push
```

---

## 다른 선택지

| 방식 | RAM | 비용 | 판정 |
|---|---|---|---|
| **HF Spaces** | 16GB | 무료 | 지금 상태로 가능 |
| Render Free | 512MB | 무료 | 부족 |
| Render Standard | 2GB | 약 $25/월 | 가능 |
| AWS 프리티어 t2.micro | 1GB | 무료 | 부족 |
| AWS Lightsail | 2GB | $12/월 | 가능 |
| EC2 t3.medium | 4GB | 약 $30/월 | 여유 |
| Fly.io 무료 | 256MB | 무료 | 부족 |

메모리를 200MB 아래로 줄이려면 추천 결과를 미리 계산해 정적 JSON으로 굽는 방법이 있다.
그러면 어디든 무료로 올라가지만, 클릭한 열람 기록이 추천에 반영되지 않는다.
