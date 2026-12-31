# Multi-stage, non-root, slim. Pin base by digest in prod pipelines.
# Embeddings (sentence-transformers -> torch + CUDA wheels, several GB) are
# opt-in: default image uses the hashing/API embedding providers.
#   docker build --build-arg INSTALL_EMBEDDINGS=true .   # CPU-only torch
FROM python:3.12-slim AS builder
ARG INSTALL_EMBEDDINGS=false
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
COPY evals ./evals
RUN pip install --no-cache-dir --prefix=/install ".[prod]" \
 && if [ "$INSTALL_EMBEDDINGS" = "true" ]; then \
      pip install --no-cache-dir --prefix=/install \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        "sentence-transformers>=3"; \
    fi

FROM python:3.12-slim
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=builder /install /usr/local
COPY data ./data
COPY evals ./evals
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"
CMD ["uvicorn", "multi_agent_rag.api:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
