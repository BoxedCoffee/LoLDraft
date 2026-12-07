FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STUDIO_HOST=0.0.0.0 \
    PORT=8080

WORKDIR /app

# Install only the lightweight runtime dependencies required by server.py/engine.py.
# PyTorch is intentionally omitted so the container stays small and fast; the
# engine runs purely on historical match evidence when torch is absent.
RUN pip install --no-cache-dir \
    "numpy>=1.26,<3" \
    "pandas>=2.1" \
    "pyarrow>=14"

COPY lol_collector/draft_analyzer ./lol_collector/draft_analyzer
COPY lol_collector/draft_encoder/data/champion_data.json ./lol_collector/draft_encoder/data/champion_data.json
COPY lol_collector/draft_encoder/data/full_champion_mapping.json ./lol_collector/draft_encoder/data/full_champion_mapping.json
COPY lol_collector/draft_encoder/data/processed_riot/champion_vocab.json ./lol_collector/draft_encoder/data/processed_riot/champion_vocab.json

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8080\")}/healthz', timeout=3)"

CMD ["python", "lol_collector/draft_analyzer/server.py"]
