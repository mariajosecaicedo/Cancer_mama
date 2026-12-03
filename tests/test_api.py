
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import main


# Paciente sintético para las pruebas.
PACIENTE = {f: 0 for f in main.FEATURES}

PACIENTE.update(
    EDAD=55,
    ES_MUJER=1,
    PESO=65,
    TALLA=156,
    TSISTOLICA=120,
    TDIASTOLICA=74,
    mes_1=500000,
)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    # Las pruebas no deben escribir en Azure Blob Storage.
    monkeypatch.setattr(main, "AZURE_STORAGE_ACCOUNT", None)

    # Cada prueba utiliza un archivo temporal independiente.
    monkeypatch.setattr(
        main, "LOG_PATH", tmp_path / "predicciones_test.txt"
    )

    return TestClient(main.app)


def test_health(client):
    """El endpoint debe comprobar que el modelo ONNX carga."""
    respuesta = client.get("/health")

    assert respuesta.status_code == 200

    datos = respuesta.json()

    assert datos["status"] == "ok"
    assert datos["modelo_cargado"] is True
    assert datos["ambiente"] == main.ENVIRONMENT


def test_formulario_tiene_33_campos(client):
    """La interfaz debe contener todas las variables."""
    respuesta = client.get("/")

    assert respuesta.status_code == 200

    for variable in main.FEATURES:
        assert f'name="{variable}"' in respuesta.text


def test_formulario_tiene_boton_ejemplo(client):
    """Verifica la presencia del botón de ejemplo."""
    respuesta = client.get("/")

    assert respuesta.status_code == 200
    assert 'id="cargar-ejemplo"' in respuesta.text


def test_predict(client):
    """Verifica la estructura de la respuesta."""
    respuesta = client.post("/predict", json=PACIENTE)

    assert respuesta.status_code == 200

    datos = respuesta.json()

    assert "probabilidad_complicacion" in datos
    assert "prediccion" in datos
    assert "umbral" in datos
    assert "riesgo" in datos
    assert "ambiente" in datos

    probabilidad = datos["probabilidad_complicacion"]

    assert 0 <= probabilidad <= 1
    assert datos["prediccion"] in (0, 1)
    assert datos["umbral"] == pytest.approx(main.THRESHOLD)


def test_inferencia_coincide_con_onnx(client):
    """Compara la API con una inferencia ONNX directa."""
    respuesta = client.post("/predict", json=PACIENTE)

    assert respuesta.status_code == 200

    session = main.get_session()

    x = np.array(
        [[PACIENTE[f] for f in main.FEATURES]],
        dtype=np.float32,
    )

    salidas = session.run(
        None,
        {session.get_inputs()[0].name: x},
    )

    probabilidad_onnx = float(
        np.asarray(salidas[1])[0, 1]
    )

    probabilidad_api = respuesta.json()[
        "probabilidad_complicacion"
    ]

    # La API redondea su resultado a cuatro decimales.
    assert probabilidad_api == pytest.approx(
        probabilidad_onnx,
        abs=0.00005,
    )


def test_registro_txt(client):
    """Cada predicción debe producir una línea en el TXT."""
    for _ in range(2):
        respuesta = client.post("/predict", json=PACIENTE)
        assert respuesta.status_code == 200

    lineas = main.LOG_PATH.read_text(
        encoding="utf-8"
    ).splitlines()

    assert len(lineas) == 2

    for linea in lineas:
        registro = json.loads(linea)

        assert "fecha" in registro
        assert "probabilidad_complicacion" in registro
        assert "prediccion" in registro
        assert "umbral" in registro
        assert "ambiente" in registro

        # No guardar las variables clínicas del paciente.
        assert "entrada" not in registro
        assert "EDAD" not in registro
        assert "PESO" not in registro


def test_campos_opcionales_vacios(client):
    """El modelo debe aceptar las variables imputables vacías."""
    paciente = {
        **PACIENTE,
        "PESO": None,
        "TALLA": None,
        "TSISTOLICA": None,
        "TDIASTOLICA": None,
    }

    respuesta = client.post("/predict", json=paciente)

    assert respuesta.status_code == 200


def test_umbral_configurable(client, monkeypatch):
    """La clasificación debe respetar el umbral configurado."""
    monkeypatch.setattr(main, "THRESHOLD", 0.0)

    respuesta = client.post("/predict", json=PACIENTE)

    assert respuesta.status_code == 200
    assert respuesta.json()["prediccion"] == 1

    monkeypatch.setattr(main, "THRESHOLD", 1.0)

    respuesta = client.post("/predict", json=PACIENTE)

    assert respuesta.status_code == 200
    assert respuesta.json()["prediccion"] == 0


def test_validacion_campos_obligatorios(client):
    """La API debe rechazar registros incompletos."""
    paciente = dict(PACIENTE)
    paciente.pop("EDAD")

    respuesta = client.post("/predict", json=paciente)

    assert respuesta.status_code == 422


def test_validacion_valores_invalidos(client):
    """La API debe rechazar valores fuera de los rangos."""
    paciente = {
        **PACIENTE,
        "EDAD": -10,
    }

    respuesta = client.post("/predict", json=paciente)

    assert respuesta.status_code == 422

