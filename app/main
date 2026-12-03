"""API FastAPI para el modelo ONNX de complicaciones.

GET  /         formulario web (33 variables)
POST /predict  predicción (JSON)
GET  /health   estado del servicio
Swagger UI en /docs.
"""
import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/modelo.onnx"))
THRESHOLD = float(os.getenv("PREDICTION_THRESHOLD", "0.35"))
ENVIRONMENT = os.getenv("ENVIRONMENT", "dev")  # dev | prod
# Registro de predicciones: archivo local y, si hay credenciales, Azure Blob.
LOG_PATH = Path(os.getenv("PREDICTIONS_LOG_PATH", f"predicciones_{ENVIRONMENT}.txt"))
AZURE_CONN = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
AZURE_CONTAINER = os.getenv("AZURE_PREDICTIONS_CONTAINER", "predicciones")

# Orden exacto de las 33 variables de entrenar.py
FEATURES = [
    "EDAD", "ES_MUJER", "CESION", "CANCER_MAMA_FAMILIAR", "CANCER_OTRO_SITIO",
    "CANCER_OTRO_SITIO_FAMILIAR", "CEREBRAL_FAMILIAR", "RIESGOS", "PESO", "TALLA",
    "TSISTOLICA", "TDIASTOLICA", "mes_1", "mes_2", "mes_3", "mes_4", "mes_5", "mes_6",
    "IV_NIVEL", "HOSPI_NO_QUIRURGICA", "URGENCIAS", "HOSPITALIZACION",
    "CITA_ONCOLOGICA", "Biopsias_cancer", "radioterapias_cancer",
    "quimioterapias__cancer", "hormonoterapias__cancer", "cuidado_palitiavo__cancer",
    "inmunoterapias_cancer", "Citas_oncologicas_cancer", "psiquiatria_cancer",
    "psicologia_cancer", "nutricion_cancer",
]
assert len(FEATURES) == 33

log = logging.getLogger("api")
_lock = threading.Lock()


class Paciente(BaseModel):
    """Las 33 variables. PESO, TALLA, TSISTOLICA y TDIASTOLICA pueden ir vacías
    (el modelo las imputa con la mediana, igual que en el entrenamiento)."""
    EDAD: float = Field(ge=0, le=120, description="Años")
    ES_MUJER: int = Field(ge=0, le=1)
    CESION: int = Field(ge=0, le=1)
    CANCER_MAMA_FAMILIAR: int = Field(ge=0, le=1)
    CANCER_OTRO_SITIO: int = Field(ge=0, le=1)
    CANCER_OTRO_SITIO_FAMILIAR: int = Field(ge=0, le=1)
    CEREBRAL_FAMILIAR: int = Field(ge=0, le=1)
    RIESGOS: float = Field(ge=0)
    PESO: Optional[float] = Field(default=None, gt=0, description="kg")
    TALLA: Optional[float] = Field(default=None, gt=0, description="cm")
    TSISTOLICA: Optional[float] = Field(default=None, gt=0)
    TDIASTOLICA: Optional[float] = Field(default=None, gt=0)
    mes_1: float = Field(ge=0)
    mes_2: float = Field(ge=0)
    mes_3: float = Field(ge=0)
    mes_4: float = Field(ge=0)
    mes_5: float = Field(ge=0)
    mes_6: float = Field(ge=0)
    IV_NIVEL: float = Field(ge=0)
    HOSPI_NO_QUIRURGICA: float = Field(ge=0)
    URGENCIAS: float = Field(ge=0)
    HOSPITALIZACION: float = Field(ge=0)
    CITA_ONCOLOGICA: float = Field(ge=0)
    Biopsias_cancer: float = Field(ge=0)
    radioterapias_cancer: float = Field(ge=0)
    quimioterapias__cancer: float = Field(ge=0)
    hormonoterapias__cancer: float = Field(ge=0)
    cuidado_palitiavo__cancer: float = Field(ge=0)
    inmunoterapias_cancer: float = Field(ge=0)
    Citas_oncologicas_cancer: float = Field(ge=0)
    psiquiatria_cancer: float = Field(ge=0)
    psicologia_cancer: float = Field(ge=0)
    nutricion_cancer: float = Field(ge=0)


class Resultado(BaseModel):
    probabilidad: float
    umbral: float
    prediccion: int
    riesgo: str
    ambiente: str


app = FastAPI(title="Predicción de complicaciones (ONNX)", version="1.0.0")
_session = None


def get_session():
    global _session
    if _session is None:
        if not MODEL_PATH.is_file():
            raise HTTPException(503, f"Modelo no encontrado: {MODEL_PATH}")
        _session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    return _session


def registrar(entrada: dict, res: dict) -> None:
    """Agrega una línea al TXT de predicciones. Nunca debe tumbar la predicción."""
    linea = json.dumps(
        {"fecha": datetime.now(timezone.utc).isoformat(), "entrada": entrada, **res},
        ensure_ascii=False,
    )
    try:
        with _lock:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(linea + "\n")
        if AZURE_CONN:
            from azure.storage.blob import BlobServiceClient

            blob = BlobServiceClient.from_connection_string(AZURE_CONN).get_blob_client(
                AZURE_CONTAINER, LOG_PATH.name
            )
            if not blob.exists():
                blob.create_append_blob()
            blob.append_block((linea + "\n").encode("utf-8"))
    except Exception:  # noqa: BLE001
        log.exception("No se pudo registrar la predicción")


@app.get("/", include_in_schema=False)
def formulario():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "ambiente": ENVIRONMENT, "umbral": THRESHOLD,
            "modelo_cargado": MODEL_PATH.is_file()}


@app.post("/predict", response_model=Resultado)
def predict(p: Paciente):
    datos = p.model_dump()
    x = np.array([[np.nan if datos[f] is None else datos[f] for f in FEATURES]],
                 dtype=np.float32)
    s = get_session()
    prob = float(np.asarray(s.run(None, {s.get_inputs()[0].name: x})[1])[0, 1])
    pred = int(prob >= THRESHOLD)
    res = {
        "probabilidad": round(prob, 4),
        "umbral": THRESHOLD,
        "prediccion": pred,
        "riesgo": "Riesgo de complicaciones" if pred else "Sin riesgo de complicaciones",
        "ambiente": ENVIRONMENT,
    }
    registrar(datos, res)
    return res
