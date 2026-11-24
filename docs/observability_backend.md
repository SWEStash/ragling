# Developer Guide: Adding a New Observability Backend

## 1. Overview

`ObservabilityBackend` is a Python `Protocol` (structural subtyping) defined in
`rag_api/services/feedback.py`. It decouples the feedback router from any specific
observability tool: the router calls a single async task, that task calls the protocol
method, and the concrete implementation decides where the score actually goes.

Three implementations exist:

| Class | Role |
|---|---|
| `LangfuseBackend` | Production backend. Activated when all three `LANGFUSE_*` env vars are set. |
| `NullBackend` | Silent no-op. Used in test/dev environments where no credentials are configured. |
| _(your class)_ | Follows the same pattern — see steps below. |

---

## 2. How the Current Pattern Works

### Key locations

| Concern | File | Symbol |
|---|---|---|
| Protocol definition | `rag_api/services/feedback.py:53` | `ObservabilityBackend` |
| `LangfuseBackend` impl | `rag_api/services/feedback.py:65` | `LangfuseBackend` |
| `NullBackend` impl | `rag_api/services/feedback.py:94` | `NullBackend` |
| Factory / auto-selection | `rag_api/services/feedback.py:109` | `get_observability_backend()` |
| Background task (caller) | `rag_api/services/feedback.py:120` | `post_observability_score()` |
| Credentials / feature flag | `rag_api/config.py:109-116` | `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` |
| Environment tag on scores | `rag_api/config.py:116` | `LANGFUSE_TRACING_ENVIRONMENT` (defaults to `ENV`) |
| Persisted score reference | `rag_api/models/db.py:372` | `Feedback.ext_score_id` |

### Call flow

```
POST /api/v1/feedback/
  → rag_api/routers/feedback.py
      → commit Feedback row to DB
      → if trace_id: BackgroundTasks.add_task(post_observability_score)
           → get_observability_backend(settings)   # picks concrete impl
               → backend.post_score(trace_id, score, comment, idempotency_key)
                   → returns ext_id (str) or None
           → if ext_id: persist to Feedback.ext_score_id
```

The router (`rag_api/routers/feedback.py:34-40`) only knows about
`post_observability_score`. It is completely unaware of which backend is active.

### Factory selection logic

`get_observability_backend()` (`feedback.py:109`) checks settings in order:

```python
if (
    settings.LANGFUSE_PUBLIC_KEY
    and settings.LANGFUSE_SECRET_KEY
    and settings.LANGFUSE_HOST
):
    return LangfuseBackend(settings)
return NullBackend()
```

All three Langfuse vars must be non-empty strings → `LangfuseBackend`.
Anything else → `NullBackend`.

---

## 3. Step-by-Step: Adding a New Backend (MLflow Example)

### Step 1 — Add credentials to `rag_api/config.py`

Inside the `Settings` class, after the existing Langfuse block (`config.py:109-116`), add:

```python
# MLflow config (all optional — NullBackend is used when unset)
MLFLOW_TRACKING_URI: Optional[str] = Field(None)
MLFLOW_EXPERIMENT_NAME: Optional[str] = Field(None)
```

Always use `Optional[str] = Field(None)`. Making any field required would break every
environment that does not use this backend. The factory pattern is the feature flag —
credentials present means backend active, credentials absent means `NullBackend`.

### Step 2 — Add the dependency to `pyproject.toml`

Under `[project.dependencies]`:

```toml
"mlflow>=2.0",
```

**Import it lazily** inside `__init__` of the new class (see Step 3). Do not add a
top-level `import mlflow`. This matches the `LangfuseBackend` pattern (`feedback.py:67`,
`from langfuse import Langfuse` inside `__init__`) and avoids `ImportError` in
environments where the package is not installed.

### Step 3 — Implement the new class in `rag_api/services/feedback.py`

Add the class after `NullBackend` (after line 70), before `get_observability_backend`:

```python
class MLflowBackend:
    def __init__(self, settings: Settings) -> None:
        import mlflow  # lazy import — only needed when this backend is selected

        mlflow.set_tracking_uri(settings.MLFLOW_TRACKING_URI)
        mlflow.set_experiment(settings.MLFLOW_EXPERIMENT_NAME or "rag-feedback")
        self._mlflow = mlflow

    def post_score(
        self,
        trace_id: str,
        score: int,
        comment: Optional[str],
        idempotency_key: str,
    ) -> Optional[str]:
        with self._mlflow.start_run(run_name=f"feedback-{idempotency_key}") as run:
            self._mlflow.log_metric("user_feedback_score", float(score))
            if comment:
                self._mlflow.log_param("comment", comment[:500])
            self._mlflow.log_param("trace_id", trace_id)
            return run.info.run_id  # persisted to Feedback.ext_score_id
```

The method signature must match the protocol exactly (`feedback.py:54-62`):

```python
def post_score(
    self,
    trace_id: str,
    score: int,
    comment: Optional[str],
    idempotency_key: str,
) -> Optional[str]:
```

Return the external ID as a string so it can be stored in `Feedback.ext_score_id`.
Return `None` if the tool has no persistent score ID concept (as `NullBackend` does).

### Step 4 — Update the factory in the same file

Add an `elif` branch inside `get_observability_backend()` (`feedback.py:109`):

```python
def get_observability_backend(settings: Settings) -> ObservabilityBackend:
    if (
        settings.LANGFUSE_PUBLIC_KEY
        and settings.LANGFUSE_SECRET_KEY
        and settings.LANGFUSE_HOST
    ):
        return LangfuseBackend(settings)
    elif settings.MLFLOW_TRACKING_URI and settings.MLFLOW_EXPERIMENT_NAME:
        return MLflowBackend(settings)
    return NullBackend()
```

**Order matters.** If a deployment has both Langfuse and MLflow credentials set,
the first matching branch wins and Langfuse is used. Adjust the order deliberately
if you want a different priority. Never remove the final `return NullBackend()` — it
is the safe fallback for all unconfigured environments.

### Step 5 — Add credentials to `.env.example`

After the existing Langfuse block in `.env.example`:

```bash
# MLflow config (optional — leave unset to use NullBackend)
# MLFLOW_TRACKING_URI=<MLflow tracking server URI, e.g. http://localhost:5000>
# MLFLOW_EXPERIMENT_NAME=<MLflow experiment name>
```

Keeping entries commented-out signals that the backend is optional.

### Step 6 — No DB migration needed

`Feedback.ext_score_id` (`rag_api/models/db.py:372`) is already a generic
`String(255)` column with no backend-specific constraints. Any string ID returned by
any backend fits. No Alembic migration is required.

### Step 7 — Test the new backend

**Unit test** — mock the factory, assert `post_score` is called correctly:

```python
from unittest.mock import AsyncMock, MagicMock, patch


@pytest.mark.unit
async def test_post_observability_score_mlflow(mock_settings):
    mock_backend = MagicMock()
    mock_backend.post_score.return_value = "mlflow-run-abc123"

    with patch(
        "rag_api.services.feedback.get_observability_backend",
        return_value=mock_backend,
    ):
        # call post_observability_score with a known feedback_id ...
        mock_backend.post_score.assert_called_once_with(
            trace_id="some-trace-id",
            score=1,
            comment=None,
            idempotency_key=str(feedback_id),
        )
```

**NullBackend regression** — the existing test pattern (assert `ext_score_id` is `None`
when backend returns `None`) remains valid for the `NullBackend` and does not need
changes when you add a new backend.

---

## 4. What NOT to Change

| File | Why |
|---|---|
| `rag_api/routers/feedback.py` | The router calls `post_observability_score` — it is backend-agnostic by design. Do not add any backend-specific logic here. |
| `rag_api/models/db.py` | `ext_score_id` is already provider-neutral (`String(255)`). |
| `rag_api/models/feedback.py` | The Pydantic request/response models carry `trace_id` and `ext_score_id` as plain strings — no backend knowledge needed. |

---

## 5. Checklist

Copy this into your PR description or code review:

- [ ] New `Optional[str] = Field(None)` fields added to `Settings` in `rag_api/config.py`
- [ ] New package added under `[project.dependencies]` in `pyproject.toml`
- [ ] New backend class added in `rag_api/services/feedback.py` (after `NullBackend`, before `get_observability_backend`)
- [ ] Package imported **lazily** inside `__init__`, not at module top-level
- [ ] `post_score` signature matches `ObservabilityBackend` protocol exactly
- [ ] `elif` branch added to `get_observability_backend()` before the final `return NullBackend()`
- [ ] New env vars added (commented out) to `.env.example`
- [ ] No Alembic migration created (not needed)
- [ ] Unit test added: mock factory, assert `post_score` called with correct args
- [ ] App starts and uses `NullBackend` when new credentials are unset
- [ ] `uv run pytest -m unit --no-cov` passes with no new failures
