FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MODEL_PATH=/app/models/modelo.onnx \
    PREDICTION_THRESHOLD=0.35 \
    ENVIRONMENT=dev
WORKDIR /app

COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

COPY app/ app/
# El modelo NO está en el repositorio: el workflow lo descarga del bucket
# a models/modelo.onnx ANTES de ejecutar docker build.
COPY models/modelo.onnx models/modelo.onnx

RUN useradd -m appuser && chown -R appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
