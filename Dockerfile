FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    VOXA_VISION_DB_PATH=/app/data/voxa_vision.sqlite3 \
    VOXA_UPLOAD_DIR=/app/data/uploads \
    VOXA_RESULT_DIR=/app/data/results \
    NEMO_SPEECH_MODEL_DIR=/app/data/models/nemo-speech

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg bash ca-certificates curl tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus tesseract-ocr-tha fonts-dejavu-core \
    && tesseract --list-langs | grep -Fx eng \
    && tesseract --list-langs | grep -Fx rus \
    && tesseract --list-langs | grep -Fx tha \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY voxa_vision ./voxa_vision

RUN python -m pip install --no-cache-dir . \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu" "torchvision==0.20.1+cpu" \
    && python -m pip install --no-cache-dir "transformers==4.45.2" "Pillow>=10" "einops>=0.7" "timm>=0.9" "pytesseract>=0.3.10" "faster-whisper==1.1.1"

RUN set -eux; \
    archive="nemo-speech-0.4.0-linux-x86_64-cpu.tar.gz"; \
    curl -fsSL --retry 3 "https://github.com/NVIDIA/NeMo-Speech.cpp/releases/download/v0.4.0/${archive}" -o "/tmp/${archive}"; \
    echo "1cb7836283671914dc3148dba30ddf56a213a02309db26441856643fa4e82739  /tmp/${archive}" | sha256sum -c -; \
    mkdir -p /tmp/nemo-speech-extract /opt/nemo-speech; \
    tar -xzf "/tmp/${archive}" -C /tmp/nemo-speech-extract; \
    set -- /tmp/nemo-speech-extract/*; \
    root=/tmp/nemo-speech-extract; \
    if [ "$#" -eq 1 ] && [ -d "$1" ]; then root="$1"; fi; \
    test -x "$root/bin/nemo-speech"; \
    cp -a "$root/." /opt/nemo-speech/; \
    ln -s /opt/nemo-speech/bin/nemo-speech /usr/local/bin/nemo-speech; \
    nemo-speech --version; \
    nemo-speech help diarize >/dev/null; \
    rm -rf /tmp/nemo-speech-extract "/tmp/${archive}"

COPY docker/entrypoint.sh /usr/local/bin/voxa-entrypoint
RUN chmod +x /usr/local/bin/voxa-entrypoint

EXPOSE 8000
ENTRYPOINT ["voxa-entrypoint"]
