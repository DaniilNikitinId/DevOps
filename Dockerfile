# Образ с тремя моделями сравнения. Модели и снимки в образ не входят, подключаются томами.
FROM python:3.12.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    MODELS_DIR=/app/models \
    TEST_DIR=/app/test_data \
    RESULTS_DIR=/app/results

WORKDIR /app
COPY requirements.txt .
RUN pip install --root-user-action=ignore -r requirements.txt

COPY app/ app/
COPY tests/ tests/

# запускаем не от root
RUN useradd --create-home --uid 1000 app && mkdir -p /app/results && chown app /app/results
USER app

CMD ["python", "-m", "app"]
