FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/models
WORKDIR /app
COPY EVA-bot/pyproject.toml ./pyproject.toml
COPY EVA-bot/src ./src
RUN --mount=type=secret,id=docker-build-ca,target=/run/secrets/docker-build-ca \
  export SSL_CERT_FILE=/run/secrets/docker-build-ca REQUESTS_CA_BUNDLE=/run/secrets/docker-build-ca \
  && pip install --no-cache-dir . \
  && cat /run/secrets/docker-build-ca >> "$(python -c 'import certifi;print(certifi.where())')" \
  && (python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/models')" \
      || echo "Embedding model not pre-downloaded; it will be fetched on first start.")
EXPOSE 8001
CMD ["uvicorn", "peoplesphere_ai.main:app", "--host", "0.0.0.0", "--port", "8001"]
