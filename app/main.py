
"""API de predicción de complicaciones mediante un modelo ONNX."""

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

# Aceptamos APP_ENV, que es la variable prevista en nuestro pipeline.
ENVIRONMENT = os.getenv(
    "APP_ENV", os.getenv("ENVIRONMENT", "dev")
).lower()

if ENVIRONMENT not in {"dev", "prod"}:
    raise ValueError("APP_ENV debe ser 'dev' o 'prod'")

if not 0 <= THRESHOLD <= 1:
    raise ValueError("PREDICTION_THRESHOLD debe estar entre 0 y 1")

# Configuración del almacenamiento de predicciones.
AZURE_STORAGE_ACCOUNT = os.getenv("AZURE_STORAGE_ACCOUNT")
AZURE_CLIENT_ID = os.getenv("AZURE_CLIENT_ID")
AZURE_CONTAINER = os.getenv(
    "AZURE_PREDICTIONS_CONTAINER", "mlops-predictions"
)

BLOB_NAME = f"predicciones_{ENVIRONMENT}.txt"
LOG_PATH = Path(os.getenv("PREDICTIONS_LOG_PATH", BLOB_NAME))

# Orden exacto de variables utilizado durante el entrenamiento.
FEATURES = [
    "EDAD", "ES_MUJER", "CESION", "CANCER_MAMA_FAMILIAR",
    "CANCER_OTRO_SITIO", "CANCER_OTRO_SITIO_FAMILIAR",
    "CEREBRAL_FAMILIAR", "RIESGOS", "PESO", "TALLA",
    "TSISTOLICA", "TDIASTOLICA",
    "mes_1", "mes_2", "mes_3", "mes_4", "mes_5", "mes_6",
    "IV_NIVEL", "HOSPI_NO_QUIRURGICA", "URGENCIAS",
    "HOSPITALIZACION", "CITA_ONCOLOGICA",
    "Biopsias_cancer", "radioterapias_cancer",
    "quimioterapias__cancer", "hormonoterapias__cancer",
    "cuidado_palitiavo__cancer", "inmunoterapias_cancer",
    "Citas_oncologicas_cancer", "psiquiatria_cancer",
    "psicologia_cancer", "nutricion_cancer",
]

assert len(FEATURES) == 33

log = logging.getLogger("api")
_lock = threading.Lock()


class Paciente(BaseModel):
    """Variables requeridas para la inferencia ONNX."""

    EDAD: float = Field(ge=0, le=120)
    ES_MUJER: int = Field(ge=0, le=1)
    CESION: int = Field(ge=0, le=1)
    CANCER_MAMA_FAMILIAR: int = Field(ge=0, le=1)
    CANCER_OTRO_SITIO: int = Field(ge=0, le=1)
    CANCER_OTRO_SITIO_FAMILIAR: int = Field(ge=0, le=1)
    CEREBRAL_FAMILIAR: int = Field(ge=0, le=1)
    RIESGOS: float = Field(ge=0)

    # Se permite imputación de estas variables por el modelo.
    PESO: Optional[float] = Field(default=None, gt=0)
    TALLA: Optional[float] = Field(default=None, gt=0)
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
    probabilidad_complicacion: float
    umbral: float
    prediccion: int
    riesgo: str
    ambiente: str


app = FastAPI(
    title="Predicción de complicaciones (ONNX)",
    version="1.0.0",
)

_session = None


def get_session():
    """Carga el modelo ONNX una sola vez por proceso."""
    global _session

    if _session is None:
        if not MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Modelo no encontrado: {MODEL_PATH}",
            )

        try:
            with _lock:
                if _session is None:
                    _session = ort.InferenceSession(
                        str(MODEL_PATH),
                        providers=["CPUExecutionProvider"],
                    )
        except Exception as exc:
            log.exception("No fue posible cargar el modelo ONNX")
            raise HTTPException(
                status_code=503,
                detail="Modelo ONNX no disponible",
            ) from exc

    return _session


def registrar(res: dict) -> None:
    """Registra una línea por predicción, sin variables clínicas."""

    registro = {
        "fecha": datetime.now(timezone.utc).isoformat(),
        "ambiente": ENVIRONMENT,
        "probabilidad_complicacion": res[
            "probabilidad_complicacion"
        ],
        "prediccion": res["prediccion"],
        "umbral": res["umbral"],
    }

    linea = json.dumps(registro, ensure_ascii=False) + "\n"

    try:
        if AZURE_STORAGE_ACCOUNT:
            from azure.identity import ManagedIdentityCredential
            from azure.storage.blob import BlobServiceClient
            from azure.core.exceptions import ResourceExistsError

            credential = ManagedIdentityCredential(
                client_id=AZURE_CLIENT_ID
            )

            service = BlobServiceClient(
                account_url=(
                    f"https://{AZURE_STORAGE_ACCOUNT}.blob.core.windows.net"
                ),
                credential=credential,
            )

            blob = service.get_blob_client(
                container=AZURE_CONTAINER,
                blob=BLOB_NAME,
            )

            # El Append Blob se crea al recibir la primera predicción.
            try:
                blob.create_append_blob(if_none_match="*")
            except ResourceExistsError:
                pass

            blob.append_block(linea.encode("utf-8"))

        else:
            # Modo local para desarrollo y pruebas.
            with _lock:
                LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                with LOG_PATH.open("a", encoding="utf-8") as archivo:
                    archivo.write(linea)

    except Exception as exc:
        log.exception("No fue posible registrar la predicción")
        raise HTTPException(
            status_code=503,
            detail="No fue posible registrar la predicción",
        ) from exc


@app.get("/", include_in_schema=False)
def formulario():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    """Comprueba que el modelo ONNX se puede inicializar."""
    session = get_session()

    return {
        "status": "ok",
        "ambiente": ENVIRONMENT,
        "umbral": THRESHOLD,
        "modelo_cargado": session is not None,
    }


@app.post("/predict", response_model=Resultado)
def predict(p: Paciente):
    datos = p.model_dump()

    x = np.array(
        [[
            np.nan if datos[f] is None else datos[f]
            for f in FEATURES
        ]],
        dtype=np.float32,
    )

    session = get_session()

    try:
        salidas = session.run(
            None,
            {session.get_inputs()[0].name: x},
        )
        probabilidad = float(
            np.asarray(salidas[1])[0, 1]
        )
    except Exception as exc:
        log.exception("Error durante la inferencia ONNX")
        raise HTTPException(
            status_code=500,
            detail="Error al ejecutar la predicción",
        ) from exc

    prediccion = int(probabilidad >= THRESHOLD)

    resultado = {
        "probabilidad_complicacion": round(probabilidad, 4),
        "umbral": THRESHOLD,
        "prediccion": prediccion,
        "riesgo": (
            "Riesgo de complicaciones"
            if prediccion
            else "Sin riesgo de complicaciones"
        ),
        "ambiente": ENVIRONMENT,
    }

    registrar(resultado)

    return resultado

