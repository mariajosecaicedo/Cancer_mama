
"""
Pruebas automáticas del modelo ONNX.

GitHub Actions descargará previamente:
- models/modelo.onnx
- data/test.parquet

Ejecutar con:
    python -m pytest tests/test_model.py -v -s
"""

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
)


MODEL_PATH = Path(
    os.getenv("MODEL_PATH", "models/modelo.onnx")
)

TEST_DATA_PATH = Path(
    os.getenv("TEST_DATA_PATH", "data/test.parquet")
)

THRESHOLD = float(
    os.getenv("PREDICTION_THRESHOLD", "0.35")
)

# Orden exacto de las 33 variables de entrenar.py
FEATURES = [
    "EDAD", "ES_MUJER",
    "CESION", "CANCER_MAMA_FAMILIAR",
    "CANCER_OTRO_SITIO",
    "CANCER_OTRO_SITIO_FAMILIAR",
    "CEREBRAL_FAMILIAR",
    "RIESGOS", "PESO", "TALLA",
    "TSISTOLICA", "TDIASTOLICA",
    "mes_1", "mes_2", "mes_3",
    "mes_4", "mes_5", "mes_6",
    "IV_NIVEL", "HOSPI_NO_QUIRURGICA",
    "URGENCIAS", "HOSPITALIZACION",
    "CITA_ONCOLOGICA",
    "Biopsias_cancer",
    "radioterapias_cancer",
    "quimioterapias__cancer",
    "hormonoterapias__cancer",
    "cuidado_palitiavo__cancer",
    "inmunoterapias_cancer",
    "Citas_oncologicas_cancer",
    "psiquiatria_cancer",
    "psicologia_cancer",
    "nutricion_cancer",
]


@pytest.fixture(scope="module")
def datos_inferencia():
    """Carga los artefactos y ejecuta el modelo ONNX."""

    assert MODEL_PATH.is_file(), (
        f"No se encontró el modelo: {MODEL_PATH}"
    )
    assert TEST_DATA_PATH.is_file(), (
        f"No se encontró el dataset: {TEST_DATA_PATH}"
    )

    df = pd.read_parquet(TEST_DATA_PATH)

    assert "Target" in df.columns
    assert set(df.columns) == set(FEATURES + ["Target"])
    assert len(FEATURES) == 33

    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["Target"].to_numpy(dtype=int)

    session = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {input_name: X}
    )

    # Probabilidad de la clase 1: complicación
    y_prob = np.asarray(outputs[1])[:, 1]

    return X, y, y_prob


def test_inferencia_onnx(datos_inferencia):
    """Prueba 1: el modelo genera predicciones válidas."""

    X, y, y_prob = datos_inferencia

    assert X.shape[1] == 33
    assert len(y_prob) == len(y)

    assert np.all(np.isfinite(y_prob))
    assert np.all((y_prob >= 0) & (y_prob <= 1))

    print(
        f"\nInferencia correcta: "
        f"{len(y_prob)} predicciones generadas."
    )


def test_metricas_minimas(datos_inferencia):
    """Prueba 2: el modelo supera los límites de calidad."""

    _, y, y_prob = datos_inferencia

    y_pred = (y_prob >= THRESHOLD).astype(int)

    roc_auc = roc_auc_score(y, y_prob)
    pr_auc = average_precision_score(y, y_prob)
    f1 = f1_score(y, y_pred, zero_division=0)

    print(
        f"\nROC-AUC: {roc_auc:.4f}"
        f"\nPR-AUC: {pr_auc:.4f}"
        f"\nF1-Score: {f1:.4f}"
        f"\nUmbral: {THRESHOLD:.2f}"
    )

    assert roc_auc >= 0.88, "ROC-AUC inferior al mínimo"
    assert pr_auc >= 0.60, "PR-AUC inferior al mínimo"
    assert f1 >= 0.58, "F1-Score inferior al mínimo"
