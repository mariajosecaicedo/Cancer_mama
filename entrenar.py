"""Entrena un clasificador con df_train.parquet y lo exporta a ONNX.

Uso: python entrenar.py df_train.parquet
Genera en salida/ (nada de esto se sube a GitHub):
  modelo.onnx, test.parquet (sin ID) y metricas.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import to_onnx
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BANDERAS = ["CESION", "CANCER_MAMA_FAMILIAR", "CANCER_OTRO_SITIO",
            "CANCER_OTRO_SITIO_FAMILIAR", "CEREBRAL_FAMILIAR"]
# Se excluyen: fechas, CODIGO_SEDE, ESTADO_CIVIL, MULTI_CANCER (91% vacía),
# valor_servicio (suma de mes_1..mes_6) y atencion_nutricion (repite nutricion_cancer).
FEATURES = ["EDAD", "ES_MUJER", *BANDERAS, "RIESGOS", "PESO", "TALLA",
            "TSISTOLICA", "TDIASTOLICA", *[f"mes_{i}" for i in range(1, 7)],
            "IV_NIVEL", "HOSPI_NO_QUIRURGICA", "URGENCIAS", "HOSPITALIZACION",
            "CITA_ONCOLOGICA", "Biopsias_cancer", "radioterapias_cancer",
            "quimioterapias__cancer", "hormonoterapias__cancer",
            "cuidado_palitiavo__cancer", "inmunoterapias_cancer",
            "Citas_oncologicas_cancer", "psiquiatria_cancer",
            "psicologia_cancer", "nutricion_cancer"]


def preparar(df):
    X = df.copy()
    X["EDAD"] = (X["Fecha_cero"] - X["FECHA_NACIMIENTO"]).dt.days / 365.25
    X["ES_MUJER"] = X["GENERO"] == "F"
    for c in BANDERAS:
        X[c] = X[c].astype(int)
    return X[FEATURES].astype(np.float32)


df = pd.read_parquet(sys.argv[1])
X, y = preparar(df), df["Target"].astype(int)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

candidatos = {
    "logistica": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               LogisticRegression(max_iter=5000)),
    "random_forest": make_pipeline(SimpleImputer(strategy="median"),
                                   RandomForestClassifier(300, min_samples_leaf=5, random_state=42)),
}
cv = StratifiedKFold(5, shuffle=True, random_state=42)
auc_cv = {n: cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc").mean()
          for n, m in candidatos.items()}
nombre = max(auc_cv, key=auc_cv.get)
modelo = candidatos[nombre].fit(X_tr, y_tr)

onx = to_onnx(modelo, X_tr.values[:1], options={"zipmap": False}, target_opset=17)
salida = Path("salida")
salida.mkdir(exist_ok=True)
(salida / "modelo.onnx").write_bytes(onx.SerializeToString())

sesion = ort.InferenceSession(str(salida / "modelo.onnx"), providers=["CPUExecutionProvider"])
p_onnx = sesion.run(None, {sesion.get_inputs()[0].name: X_te.values})[1][:, 1]
p_skl = modelo.predict_proba(X_te.values if not hasattr(modelo, "feature_names_in_") else X_te)[:, 1]
test = X_te.reset_index(drop=True).assign(Target=y_te.values)  # sin el índice ID
test.to_parquet(salida / "test.parquet", index=False)

metricas = {"modelo": nombre, "auc_cv": {k: round(v, 4) for k, v in auc_cv.items()},
            "auc_test": round(roc_auc_score(y_te, p_onnx), 4),
            "pr_auc_test": round(average_precision_score(y_te, p_onnx), 4),
            "auc_solo_costo": round(roc_auc_score(y_te, df.loc[X_te.index, "valor_servicio"]), 4),
            "max_diferencia_onnx_sklearn": float(np.abs(p_onnx - p_skl).max()),
            "filas_test": len(test), "positivos_test": int(y_te.sum()),
            "n_features": len(FEATURES),
            "kb_modelo": round((salida / "modelo.onnx").stat().st_size / 1024)}
(salida / "metricas.json").write_text(json.dumps(metricas, indent=2))
print(json.dumps(metricas, indent=2))
