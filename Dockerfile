
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/modelo.onnx \
    PREDICTION_THRESHOLD=0.35 \
    APP_ENV=dev

WORKDIR /app

COPY requirements-api.txt .

RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ app/

# El modelo ONNX lo descarga GitHub Actions antes del docker build.
COPY models/modelo.onnx models/modelo.onnx

RUN useradd -m appuser && chown -R appuser /app

USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

