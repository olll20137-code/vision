FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VOXA_VISION_DB_PATH=/app/data/voxa_vision.sqlite3 \
    VOXA_UPLOAD_DIR=/app/data/uploads \
    VOXA_RESULT_DIR=/app/data/results

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY voxa_vision ./voxa_vision

RUN python -m pip install --no-cache-dir . \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" \
    && python -m pip install --no-cache-dir "transformers==4.45.2" "Pillow>=10" "einops>=0.7" "timm>=0.9"

COPY docker/entrypoint.sh /usr/local/bin/voxa-entrypoint
RUN chmod +x /usr/local/bin/voxa-entrypoint

EXPOSE 8000
ENTRYPOINT ["voxa-entrypoint"]
