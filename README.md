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

**Etapa Build/Promote — Implementada y validada**

Una vez superadas las pruebas, el pipeline ejecuta automáticamente los siguientes pasos:

1. Descarga el modelo ONNX desde Azure Blob Storage.
2. Construye una imagen Docker que contiene FastAPI, la interfaz HTML y el modelo ONNX.
3. Publica la imagen en GitHub Container Registry (GHCR), identificándola con el SHA del commit.
4. Identifica la rama que activó el pipeline y selecciona el ambiente correspondiente:
   - `dev` → `ca-cancer-dev`
   - `prod` → `ca-cancer-prod`
5. Actualiza automáticamente la imagen Docker y la configuración de la aplicación en Azure Container Apps.

El despliegue se realiza únicamente cuando las pruebas automatizadas finalizan correctamente.

Los ambientes DEV y PROD utilizan el mismo workflow de GitHub Actions, pero cuentan con endpoints y archivos de predicciones independientes.

**Estado:** Construcción, publicación y despliegue automático validados en DEV y PROD.


## 5. Seguridad y autenticación

- **GitHub Actions:** autenticación OIDC mediante la aplicación `github-mlops-cancer-mama`.
- **Lectura de artefactos:** rol `Storage Blob Data Reader`.
- **Permisos de despliegue:** rol `Container Apps Contributor` asignado sobre las aplicaciones DEV y PROD.
- **Registro de predicciones:** identidades administradas `id-cancer-dev` e `id-cancer-prod`, con permisos `Storage Blob Data Contributor` sobre `mlops-predictions`.

No se almacenan claves de acceso de Azure en el código fuente.

6. Aplicación de inferencia

La aplicación fue desarrollada con FastAPI y cuenta con una interfaz HTML que permite ingresar las 33 variables requeridas por el modelo ONNX.

La solución dispone de los siguientes endpoints:

GET /: presenta el formulario HTML para ingresar los datos de una paciente.

POST /predict: ejecuta la inferencia del modelo ONNX y devuelve la probabilidad de complicaciones, la clasificación binaria, el umbral utilizado y el ambiente de ejecución.

GET /health: comprueba la disponibilidad de la API y la carga del modelo.

GET /docs: permite consultar y probar la API mediante Swagger UI.

La aplicación utiliza un umbral de clasificación de 0,35. Este resultado corresponde a una demostración académica y no debe interpretarse como una evaluación clínica.

Registro de predicciones

Cada solicitud de predicción se registra automáticamente en Azure Blob Storage mediante un archivo de tipo Append Blob.

Los archivos utilizados son:

DEV: mlops-predictions/predicciones_dev.txt

PROD: mlops-predictions/predicciones_prod.txt

Cada registro contiene la fecha y hora, el ambiente, la probabilidad de complicación, la predicción binaria y el umbral utilizado.

El mecanismo Append Blob permite incorporar cada nueva predicción como una línea adicional sin sobrescribir los registros anteriores. El acceso al almacenamiento se realiza mediante identidades administradas de Azure.

Estado: Aplicación desplegada y validada en ambos ambientes, DEV y PROD.

## 7. Validación de la solución

Se realizaron pruebas funcionales del sistema de CI/CD y de la aplicación desplegada en Azure.

Las validaciones incluyeron:

- Ejecución automática de GitHub Actions ante cambios en las ramas `dev` y `prod`.
- Ejecución exitosa de las etapas Test y Build/Promote.
- Descarga del modelo ONNX y de los datos de prueba desde Azure Blob Storage.
- Validación de inferencia y de métricas de desempeño del modelo.
- Construcción y publicación de imágenes Docker en GHCR.
- Actualización automática de los endpoints en Azure Container Apps.
- Ejecución de predicciones desde la interfaz HTML.
- Almacenamiento de predicciones en archivos TXT independientes para cada ambiente.
- Verificación de que los nuevos registros se agregan sin sobrescribir los anteriores.

La solución implementa un flujo automatizado de validación, empaquetado y despliegue de modelos ONNX, con separación entre los ambientes de desarrollo y producción.


**Repositorio:** https://github.com/mariajosecaicedo/Cancer_mama

..
...
