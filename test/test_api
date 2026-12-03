import pytest
from fastapi.testclient import TestClient

from app import main

PACIENTE = {f: 0 for f in main.FEATURES}
PACIENTE.update(EDAD=55, ES_MUJER=1, PESO=65, TALLA=156, TSISTOLICA=120,
                TDIASTOLICA=74, mes_1=500000, valor=0)
PACIENTE.pop("valor")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "LOG_PATH", tmp_path / "pred.txt")
    monkeypatch.setattr(main, "AZURE_CONN", None)
    return TestClient(main.app)


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_formulario_tiene_33_campos(client):
    r = client.get("/")
    assert r.status_code == 200
    assert all(f'name="{f}"' in r.text for f in main.FEATURES)


def test_predict_y_registro(client):
    r = client.post("/predict", json=PACIENTE)
    assert r.status_code == 200
    d = r.json()
    assert 0 <= d["probabilidad"] <= 1
    assert d["prediccion"] == int(d["probabilidad"] >= d["umbral"])
    client.post("/predict", json=PACIENTE)
    assert len(main.LOG_PATH.read_text().splitlines()) == 2


def test_campos_opcionales_vacios(client):
    p = {**PACIENTE, "PESO": None, "TALLA": None, "TSISTOLICA": None, "TDIASTOLICA": None}
    assert client.post("/predict", json=p).status_code == 200


def test_umbral_configurable(client, monkeypatch):
    monkeypatch.setattr(main, "THRESHOLD", 0.0)
    assert client.post("/predict", json=PACIENTE).json()["prediccion"] == 1
    monkeypatch.setattr(main, "THRESHOLD", 1.01)
    assert client.post("/predict", json=PACIENTE).json()["prediccion"] == 0


def test_validacion(client):
    p = dict(PACIENTE); p.pop("EDAD")
    assert client.post("/predict", json=p).status_code == 422
