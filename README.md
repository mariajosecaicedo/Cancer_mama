# MLOps – Predicción de complicaciones en pacientes con cáncer de mama

Proyecto final de **Sistemas de Despliegue Automático**.

## 1. Descripción del proyecto

Implementación de un flujo CI/CD para validar y desplegar un modelo de Machine Learning que estima la probabilidad de que una paciente diagnosticada con cáncer de mama presente complicaciones durante los siguientes seis meses.

El modelo fue desarrollado con **Random Forest** y exportado a formato **ONNX**. Recibe 33 variables de entrada y devuelve una probabilidad de complicación y una clasificación binaria.

El objetivo del proyecto es automatizar las pruebas, la construcción y el despliegue de una aplicación de inferencia en entornos DEV y PROD.

## 2. Arquitectura de la solución

**Pipeline CI/CD**

![Arquitectura CI/CD](docs/images/Arquitectura.png)

El pipeline se ejecuta automáticamente ante cambios en las ramas dev o prod. Tras superar las pruebas, construye y publica la imagen Docker y actualiza únicamente el entorno correspondiente a la rama modificada.

**Flujo de predicción**

![Flujo de inferencia](docs/images/Flujo%20predic.png)

La solución utiliza:

- **GitHub:** repositorio de código y gestión de ramas.
- **GitHub Actions:** pruebas automatizadas, construcción y despliegue.
- **Azure Blob Storage:** almacenamiento externo del ONNX, datos de prueba y registros de predicción.
- **GitHub Container Registry (GHCR):** registro de imágenes Docker.
- **Azure Container Apps:** ejecución de la aplicación en DEV y PROD.
- **FastAPI y HTML:** API de inferencia e interfaz para los usuarios.

## 3. Infraestructura Azure

| Recurso | Configuración |
|---|---|
| Grupo de recursos | `rg-mlops-finalncus` |
| Región | North Central US |
| Storage Account | `stmlopsfinal2026` |
| Contenedor de artefactos | `mlops-artifacts` |
| Contenedor de predicciones | `mlops-predictions` |
| Container Apps Environment | `cae-mlops-cancer` |
| Aplicación DEV | `ca-cancer-dev` |
| Aplicación PROD | `ca-cancer-prod` |

Los artefactos del modelo se almacenan fuera del repositorio:

- `mlops-artifacts/models/v1/modelo.onnx`
- `mlops-artifacts/test-data/test.parquet`

La aplicación registrará las predicciones en dos archivos independientes:

- `mlops-predictions/predicciones_dev.txt`
- `mlops-predictions/predicciones_prod.txt`

## 4. Pipeline CI/CD

El workflow `.github/workflows/cicd.yml` se activa automáticamente mediante un push a las ramas `dev` o `prod`.

**Etapa Test — Implementada y validada**

1. Autenticación con Azure mediante Microsoft Entra ID y OIDC.
2. Descarga del modelo ONNX y los datos de prueba desde Azure Blob Storage.
3. Verificación de inferencia sobre 791 registros.
4. Evaluación de ROC-AUC, PR-AUC y F1-Score.
5. Bloqueo del pipeline si las pruebas no cumplen los criterios mínimos.

Resultados de la validación:

| Métrica | Resultado | Criterio mínimo |
|---|---:|---:|
| ROC-AUC | 0,9036 | 0,88 |
| PR-AUC | 0,6543 | 0,60 |
| F1-Score | 0,6211 | 0,58 |

Umbral de clasificación: **0,35**.

Los criterios mínimos son valores técnicos definidos para el ejercicio de CI/CD, no umbrales de validación clínica.

**Etapa Build/Promote — Preparada, pendiente de validación**

Una vez superadas las pruebas, el pipeline deberá:

1. Descargar el ONNX desde Azure.
2. Construir la imagen Docker con FastAPI y el modelo.
3. Publicar la imagen en GHCR.
4. Actualizar la Container App correspondiente a la rama:
   - `dev` → `ca-cancer-dev`
   - `prod` → `ca-cancer-prod`

## 5. Seguridad y autenticación

- **GitHub Actions:** autenticación OIDC mediante la aplicación `github-mlops-cancer-mama`.
- **Lectura de artefactos:** rol `Storage Blob Data Reader`.
- **Permisos de despliegue:** rol `Container Apps Contributor` asignado sobre las aplicaciones DEV y PROD.
- **Registro de predicciones:** identidades administradas `id-cancer-dev` e `id-cancer-prod`, con permisos `Storage Blob Data Contributor` sobre `mlops-predictions`.

No se almacenan claves de acceso de Azure en el código fuente.

## 6. Aplicación de inferencia

**Pendiente de integración y validación.**

La aplicación estará desarrollada con FastAPI y ofrecerá:

- `GET /`: formulario HTML para ingresar las 33 variables.
- `POST /predict`: cálculo de probabilidad y clasificación.
- `GET /health`: verificación del estado de la API y del modelo.
- `GET /docs`: documentación interactiva mediante Swagger UI.

Cada predicción deberá generar una nueva línea en el archivo TXT del entorno correspondiente mediante Azure Append Blob.

**Estado del despliegue:** Validación inicial del entorno DEV.


