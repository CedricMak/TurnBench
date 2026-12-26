FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
COPY requirements.txt requirements-api.txt ./
RUN python -m pip install --no-cache-dir --timeout 120 -r requirements-api.txt
RUN python -m pip install --no-cache-dir --timeout 120 onnx==1.24.0
ARG TURN_BACKEND=ort
COPY requirements-ov.txt ./
RUN case "$TURN_BACKEND" in ov|ov-cls) python -m pip install --no-cache-dir --timeout 120 -r requirements-ov.txt ;; esac
COPY serving_config.py cpu_runtime.py model_assets.py cls_model.py ./
COPY calibration.html corpus_profile.py search.html seed_bundle.py t2_prepare.py engines.py replay_core.py turn_api.py ./
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=30s CMD ["python","-c","import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"]
CMD ["python","-m","uvicorn","turn_api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
