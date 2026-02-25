# Asistente RAG

Es una API de chatbot con recuperación aumentada por generación (RAG). Combina búsqueda semántica por vectores (pgvector), un grafo de agente (LangGraph) y un proveedor de LLM configurable para responder preguntas sobre el contenido de los documentos. Lee los documentos desde un CMS.

## Stack tecnológico

| Componente | Tecnología |
|---|---|
| Framework web | FastAPI |
| Grafo de agente | LangGraph |
| LLM / embeddings | Azure OpenAI (configurable) |
| Vector store | PostgreSQL + pgvector (langchain-postgres) |
| Observabilidad | Langfuse |
| Fuente de content | CMS |
| Base de datos ORM | SQLAlchemy 2 (async) |
| Migraciones | Alembic |

---

## Requisitos previos

- Python 3.12+
- Docker (para la base de datos en desarrollo)
- Tesseract OCR (sistema) — requerido para indexación de imágenes y PDFs escaneados (ver [Dependencias del sistema](#dependencias-del-sistema))
- Acceso a los servicios externos requeridos (ver [Configuración de entorno](#configuración-de-entorno))

---

## Instalación del entorno

```bash
# 1. Clonar el repositorio
git clone <repo-url>
cd rag-api

# 2. Crear y activar el entorno virtual
python -m venv venv
source venv/Scripts/activate   # Windows (Git Bash / MSYS2)
source venv/bin/activate      # Linux / macOS

# 3. Instalar dependencias de producción
pip install -r requirements.txt
```

### Configuración de entorno

```bash
cp .env.example .env
```

Editar `.env` con los valores reales:

| Variable | Descripción |
|---|---|
| `ENV` | `development` o `testing` expone OpenAPI docs; `production` las oculta |
| `AI_SERVICE_API_KEY` | API key de Azure OpenAI |
| `AI_SERVICE_ENDPOINT` | Endpoint de Azure OpenAI |
| `AI_SERVICE_CHAT_DEPLOYMENT_NAME` | Nombre del deployment del modelo de chat (ej. `gpt-4o-mini`) |
| `AI_SERVICE_CHAT_API_VERSION` | Versión de API del modelo de chat |
| `AI_SERVICE_CHAT_MODEL_VERSION` | Versión del modelo (para cálculo de costos) |
| `AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME` | Nombre del deployment del modelo de embeddings |
| `AI_SERVICE_EMBEDDING_API_VERSION` | Versión de API del modelo de embeddings |
| `LANGFUSE_PUBLIC_KEY` | Public key de Langfuse |
| `LANGFUSE_SECRET_KEY` | Secret key de Langfuse |
| `LANGFUSE_HOST` | Host de Langfuse (ej. `https://cloud.langfuse.com`) |
| `CMS_URL` | URL base del CMS |
| `CMS_API_TOKEN` | Token de API de CMS |
| `CMS_WEBHOOK_SECRET` | Secreto del webhook de CMS (debe coincidir con el configurado en CMS > Settings > Webhooks) |
| `POSTGRES_HOST` | Host de PostgreSQL (ej. `localhost`) |
| `POSTGRES_PORT` | Puerto de PostgreSQL (ej. `5432`) |
| `POSTGRES_USER` | Usuario de PostgreSQL |
| `POSTGRES_PASSWORD` | Contraseña de PostgreSQL |
| `POSTGRES_DB` | Nombre de la base de datos |
| `BACKEND_CORS_ORIGINS` | Lista JSON de orígenes CORS permitidos |
| `API_PORT` | Puerto de la API (default: `8000`) |
| `M2M_API_KEYS` | Claves separadas por coma para acceso máquina a máquina (generar con `openssl rand -hex 32`) |

---

## Base de datos

### Levantar PostgreSQL con Docker

```bash
docker run \
  -e POSTGRES_USER=postgres \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=rag_api \
  --name my_postgres \
  -p 5432:5432 \
  -d pgvector/pgvector
```

Los valores deben coincidir con las variables `POSTGRES_*` del `.env`.

### Ejecutar las migraciones

Las migraciones Alembic crean **todas** las tablas necesarias, incluyendo la extensión pgvector y las tablas del vector store:

```bash
alembic upgrade head
```

Cadena de migraciones:

| Revisión | Content |
|---|---|
| `0000` | Extensión `vector` (pgvector) |
| `0001` | Tablas `users`, `conversations` |
| `0002` | Tablas `embedding_models`, `document_sources`, `document_chunks`, `indexing_queue` |
| `0003` | Tabla `feedback` |

> **Nota:** No es necesario ejecutar `CREATE EXTENSION vector` manualmente. La migración `0000` lo hace con `CREATE EXTENSION IF NOT EXISTS vector`.

### Tablas adicionales (creadas en el arranque de la app)

Al iniciar la aplicación, LangGraph crea automáticamente sus tablas de checkpointing:
`checkpoints`, `checkpoint_blobs`, `checkpoint_writes`, `store`.

### Revertir migraciones

```bash
# Revertir una revisión
alembic downgrade -1

# Revertir todo
alembic downgrade base
```

---

## Iniciar el servidor

### Modo desarrollo (con auto-reload)

```bash
source venv/Scripts/activate
python rag_api/main.py
# o directamente con uvicorn:
uvicorn rag_api.main:app --host 0.0.0.0 --port 8000 --reload
```

Con `ENV="development"` la documentación interactiva está available en:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Verificar que el servicio está activo

```bash
curl http://localhost:8000/
# {"service": "OK", "time": 1234567890.0}
```

---

## Endpoints de la API

Todos los endpoints están prefijados con `/v{major}` (ej. `/v1` para la versión `1.x.x`).

| Método | Ruta | Descripción |
|---|---|---|
| `POST` | `/v1/chat/completion/` | Enviar mensaje, obtener respuesta RAG |
| `POST` | `/v1/chat/completion/stream` | Respuesta en streaming (SSE) |
| `GET` | `/v1/chat/completion/` | Listar IDs de sesiones de chat |
| `GET` | `/v1/chat/completion/{thread_id}` | Obtener mensaje por hilo |
| `POST` | `/v1/feedback/` | Enviar feedback (👍/👎) sobre una respuesta |
| `GET` | `/v1/feedback/{message_id}` | Consultar feedback por mensaje |
| `GET` | `/v1/contents/{document_id}` | Obtener documento por UUID |
| `GET` | `/v1/contents/findByCMS` | Buscar documentos por ID de CMS |
| `POST` | `/v1/indexing/webhook` | Webhook de CMS (encola indexación) |
| `POST` | `/v1/indexing/enqueue` | Encolar documento manualmente |
| `GET` | `/v1/indexing/queue` | Listar cola de indexación |

---

## Autenticación

### Endpoints de usuario (JWT de CMS)

Los endpoints de chat y feedback requieren un token JWT emitido por CMS:

```
Authorization: Bearer <cms-jwt>
```

### Endpoints máquina a máquina (API key)

Los endpoints de contents e indexación (excepto el webhook) usan autenticación por API key estática:

```
X-API-Key: <api-key>
```

Las claves se configuran en `M2M_API_KEYS` (separadas por coma). Para generar una clave segura:

```bash
openssl rand -hex 32
```

### Webhook de CMS (firma HMAC)

`POST /v1/indexing/webhook` verifica la firma del payload usando SHA-512:

```
X-CMS-Signature: <sha512-hex>
```

Configurar el secreto en CMS > Settings > Webhooks y asignarlo a `CMS_WEBHOOK_SECRET`.

### Modo desarrollo

Con `ENV="development"` y `AUTH_DISABLED=True` se omiten todas las verificaciones de autenticación.

---

## Pruebas

### Instalar dependencias de desarrollo

```bash
pip install -r requirements-dev.txt
```

### Marcadores de prueba

| Marcador | Descripción | Servicios externos requeridos |
|---|---|---|
| `unit` | Pruebas unitarias con todos los servicios mockeados | Ninguno |
| `integration` | Flujos de integración del grafo y LangGraph | Ninguno (mocks) |
| `e2e` | Pruebas de extremo a extremo contra el servidor real | API + DB + LLM |
| `evaluation` | Evaluación de calidad RAG con métricas (RAGAS, ROUGE, BERTScore) | LLM service |

### Comandos

```bash
# Todas las pruebas
python -m pytest

# Solo pruebas unitarias (sin servicios externos, las más rápidas)
python -m pytest -m unit

# Pruebas de integración
python -m pytest -m integration

# Pruebas de evaluación de calidad RAG
python -m pytest -m evaluation

# Pruebas e2e (requiere servidor y base de datos activos)
python -m pytest -m e2e

# Sin reporte de cobertura (más rápido)
python -m pytest --no-cov -q

# Un archivo específico
python -m pytest tests/unit/test_generation.py

# Una prueba específica
python -m pytest tests/unit/test_generation.py::TestChatSessionResponseParsing::test_ask_returns_ai_message_and_sources
```

El reporte de cobertura HTML se genera en `htmlcov/index.html`.

---

## Despliegue en producción

### Dependencias del sistema

El servicio de indexación usa Tesseract OCR para extraer texto de imágenes (`.jpg`, `.png`, `.tiff`, etc.) y de PDFs escaneados. Tesseract es una dependencia del sistema operativo, no de Python.

#### En Docker (recomendado)

Agregar al `Dockerfile` antes de instalar dependencias de Python:

```dockerfile
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-spa \
    && rm -rf /var/lib/apt/lists/*
```

`tesseract-ocr-spa` instala el modelo de idioma español. Agregar otros paquetes de idioma según el content a indexar (ej. `tesseract-ocr-eng` para inglés).

#### En desarrollo local (Linux/macOS)

```bash
# Debian/Ubuntu
sudo apt-get install tesseract-ocr tesseract-ocr-spa

# macOS (Homebrew)
brew install tesseract
```

#### En desarrollo local (Windows)

Descargar el instalador desde [UB Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) y agregar el directorio de instalación al `PATH`.

> **Nota:** Sin Tesseract instalado, la indexación de archivos de imagen fallará con un error en tiempo de ejecución. Los documentos de texto (PDF con texto nativo, DOCX, HTML) siguen funcionando sin él.

---

### Variables de entorno recomendadas

```bash
ENV="production"          # Oculta OpenAPI docs
BACKEND_CORS_ORIGINS='["https://tu-dominio.com"]'
RAG_THRESHOLD_SCORE=0.5     # Umbral de relevancia para recuperación
```

### Iniciar sin auto-reload

```bash
uvicorn rag_api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

> Con múltiples workers, el `MemorySaver` de LangGraph no comparte estado entre procesos. En producción, el checkpointer usa PostgreSQL (`AsyncPostgresSaver`) que sí es compartido.

### Orden de despliegue recomendado

1. Levantar la base de datos PostgreSQL con la imagen `pgvector/pgvector`
2. Ejecutar `alembic upgrade head`
3. Iniciar la aplicación (crea las tablas de LangGraph automáticamente)
4. Verificar con `GET /`

### Índice IVFFlat

El índice IVFFlat creado en la migración `0000` usa `lists=100`, apropiado para hasta ~1 M de vectores. Luego de ingestas masivas, reconstruir con:

```sql
-- Ajustar probes según precisión/velocidad deseada (default: 1)
SET ivfflat.probes = 10;

-- Reindexar si se cambió el valor de lists
REINDEX INDEX ix_<collection_name>_ivfflat;
```
