# -*- coding: utf-8 -*-
"""
배포용 최소 payload 조립.

서버가 실제로 읽는 파일만 deploy/app/ 아래에 원본과 같은 상대 경로로 복사한다.
(engines.py / app.py 가 BASE 기준 상대경로로 파일을 찾으므로 구조를 유지해야 한다)

빼는 것:
  demo/data/detector/model/   443MB — klue/bert 체크포인트. 서빙은 fake_prob.json만 쓴다.
  demo/data/mind/{train,valid,test}/  학습용 tsv. 서빙엔 mind/utils만 필요.
  demo/data/emb/{title,body,word_emb}.npy  학습·분석용. 서빙은 content/keyword만 쓴다.
  REC4MIT/Model/Data_Preparation/  폴드 json 189MB — 학습 전용.
  demo/vendor/recommenders/.git, 예제, 테스트

실행: python deploy/build_payload.py
"""
import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "deploy", "app")

FILES = [
    "demo/data/news.json",
    "demo/data/media.json",
    "demo/data/interactions.json",
    "demo/data/clicks_baseline.json",   # 시연 출발 상태 (Reset User 가 되돌리는 지점)
    "demo/data/demo_users.json",
    "demo/data/user_index.json",
    "demo/data/eval_common.json",
    "demo/data/emb/content.npy",
    "demo/data/emb/keyword.npy",
    "demo/data/emb/category.json",
    "demo/data/emb/keywords.json",
    "demo/data/detector/fake_prob.json",
    "demo/data/detector/metrics.json",
    "demo/data/models/rec4mit.pt",
    "demo/data/models/hdint.pt",
    "demo/data/models/nrms.weights.pkl",
    "demo/data/models/naml.weights.pkl",
    "demo/data/models/rec4mit_metrics.json",
    "demo/data/models/hdint_metrics.json",
    "demo/data/models/nrms_metrics.json",
    "demo/data/models/naml_metrics.json",
    "demo/newsrec_input.py",
    "HD_INT/HDInt/models/component/hdint_model.py",
    "HD_INT/HDInt/models/component/__init__.py",
    # vendoring 한 recommenders 는 MIT — LICENSE 를 같이 배포해야 한다
    "demo/vendor/recommenders/LICENSE",
]

DIRS = [
    ("demo/serve", None),
    ("demo/web", None),
    ("demo/train", lambda p: p.endswith("common.py")),          # engines가 쓰진 않지만 공용 유틸
    # embedding_all.npy 는 embedding.npy 와 동일한 중복본이라 뺀다 (10.6MB 절약)
    ("demo/data/mind/utils", lambda p: not p.endswith("embedding_all.npy")),
    ("REC4MIT/Model", lambda p: p.endswith(".py")),             # 수식 구현 모듈만
    ("demo/vendor/recommenders/recommenders", lambda p: p.endswith(".py")),
]

SKIP_PARTS = {".git", "__pycache__", ".idea", "Data_Preparation", "tests", "examples"}


def copy_file(rel):
    src = os.path.join(BASE, rel)
    if not os.path.exists(src):
        print(f"  [없음] {rel}")
        return 0
    dst = os.path.join(OUT, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return os.path.getsize(src)


def copy_dir(rel, keep):
    total = 0
    root_src = os.path.join(BASE, rel)
    for r, dirs, files in os.walk(root_src):
        dirs[:] = [d for d in dirs if d not in SKIP_PARTS]
        for f in files:
            src = os.path.join(r, f)
            relpath = os.path.relpath(src, BASE).replace("\\", "/")
            if any(part in SKIP_PARTS for part in relpath.split("/")):
                continue
            if keep and not keep(relpath):
                continue
            dst = os.path.join(OUT, relpath)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
            total += os.path.getsize(src)
    return total


def main():
    if os.path.exists(OUT):
        shutil.rmtree(OUT)
    os.makedirs(OUT)

    total = 0
    print("파일 복사")
    for rel in FILES:
        total += copy_file(rel)
    print("디렉터리 복사")
    for rel, keep in DIRS:
        n = copy_dir(rel, keep)
        print(f"  {n/1e6:7.1f} MB  {rel}")
        total += n

    # 컨테이너에서 파이썬 패키지로 인식되도록 빈 __init__ 보강
    for pkg in ["REC4MIT", "REC4MIT/Model", "HD_INT", "HD_INT/HDInt", "HD_INT/HDInt/models"]:
        d = os.path.join(OUT, pkg)
        os.makedirs(d, exist_ok=True)

    print(f"\n합계 {total/1e6:.1f} MB -> {OUT}")
    files = sum(len(fs) for _, _, fs in os.walk(OUT))
    print(f"파일 {files:,}개")


if __name__ == "__main__":
    main()
