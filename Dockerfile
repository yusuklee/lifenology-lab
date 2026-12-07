# LIFENOLOGY LAB 데모 — CPU 전용 이미지
#
# 추론만 하므로 GPU가 필요 없다. torch는 CPU 휠(약 200MB)을,
# TensorFlow는 tensorflow-cpu를 쓴다. NRMS/NAML 원본 코드가 Keras 2 API라
# TF_USE_LEGACY_KERAS=1 로 tf-keras를 물린다.

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TF_USE_LEGACY_KERAS=1 \
    TF_CPP_MIN_LOG_LEVEL=3 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    OMP_NUM_THREADS=2

WORKDIR /srv

RUN apt-get update && apt-get install -y --no-install-recommends \
        curl && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY app/ /srv/

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=180s --retries=5 \
  CMD curl -fsS http://127.0.0.1:7860/api/bootstrap || exit 1

# 모델 4종을 메모리에 올리므로 워커는 1개. 스레드 풀에서 TF 세션을 공유한다.
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", \
     "--app-dir", "/srv/demo/serve", "--workers", "1", "--timeout-keep-alive", "65"]
