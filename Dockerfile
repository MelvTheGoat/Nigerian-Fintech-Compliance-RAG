# API + automatic updater in one image.
#
#   docker build -t ng-compliance .
#   docker run -p 8000:8000 -v ng-data:/app/data --env-file .env ng-compliance
#
# The same image runs the standalone update worker:
#   docker run -v ng-data:/app/data --env-file .env ng-compliance python -m src.cli worker

FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_CACHE_DIR=/app/.cache/models \
    DATA_DIR=/app/data \
    PORT=8000

# Tesseract reads scanned regulator PDFs that have no text layer.
RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# The app runs as an unprivileged user. Directories are created and owned
# before anything large is added, so no later layer has to re-own (and so
# duplicate) the model files.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /app/data "$MODEL_CACHE_DIR" \
    && chown app:app /app /app/data "$MODEL_CACHE_DIR"
USER app

# Bake the embedding and reranking models into the image so a new container
# answers its first question without downloading anything.
ARG PRELOAD_MODELS=1
ARG EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
ARG RERANKER_MODEL=BAAI/bge-reranker-base
RUN if [ "$PRELOAD_MODELS" = "1" ]; then \
      python -c "from fastembed import TextEmbedding; from fastembed.rerank.cross_encoder import TextCrossEncoder; TextEmbedding('$EMBEDDING_MODEL', cache_dir='$MODEL_CACHE_DIR'); TextCrossEncoder('$RERANKER_MODEL', cache_dir='$MODEL_CACHE_DIR')"; \
    fi

COPY --chown=app:app src ./src
COPY --chown=app:app web ./web

VOLUME ["/app/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS "http://127.0.0.1:${PORT}/api/health" || exit 1

CMD ["python", "-m", "src.cli", "serve"]
