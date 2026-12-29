"""App-level behaviour: headers, log redaction and rejecting requests early."""

import io
import logging

import pytest

pytestmark = pytest.mark.unit


async def test_api_docs_can_load_their_scripts(async_client):
    page = await async_client.get("/docs")
    assert page.status_code == 200
    assert "Content-Security-Policy" not in page.headers
    api = await async_client.get("/api/v1/config/")
    assert api.headers["Content-Security-Policy"] == "default-src 'self'"


def test_credentials_are_redacted_in_module_loggers():
    from rag_api.main import redact_credentials

    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        redact_credentials()
        logging.getLogger("rag_api.some_module").error("X-API-Key: %s", "s3cret")
        logging.getLogger("rag_api.some_module").error("sent X-API-Key: s3cret")
    finally:
        root.removeHandler(handler)
    assert "s3cret" not in stream.getvalue()
    assert stream.getvalue().count("[REDACTED]") == 2


@pytest.mark.parametrize("path", ["/api/v1/documents", "/api/v1/documents/some-id"])
async def test_body_is_not_read_without_a_valid_key(
    async_client, fake_settings, monkeypatch, path
):
    """Otherwise anyone could fill the disk with uploads that end in a 401."""
    from rag_api import dependencies

    settings = fake_settings(OVERRIDE_AUTH_DISABLED=False, M2M_API_KEYS="right-key")
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    read = 0

    async def body():
        nonlocal read
        for _ in range(100):
            read += 1
            yield b"x" * 1000

    response = await async_client.request(
        "POST" if path.endswith("documents") else "PATCH",
        path,
        content=body(),
        headers={
            "X-API-Key": "wrong-key",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    assert response.status_code == 401
    assert read <= 1


async def test_body_is_not_read_without_the_permission(
    async_client, fake_settings, monkeypatch
):
    """A user's own token must not be enough to upload documents."""
    from unittest.mock import AsyncMock

    from rag_api import dependencies
    from rag_api.auth import Identity
    from rag_api.main import app

    settings = fake_settings(OVERRIDE_AUTH_DISABLED=False, AUTH_CONTENT_SCOPE="docs")
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    authenticate = AsyncMock(return_value=Identity(user_id="ada"))
    monkeypatch.setattr(app.state, "authenticate", authenticate, raising=False)
    read = 0

    async def body():
        nonlocal read
        for _ in range(100):
            read += 1
            yield b"x" * 1000

    response = await async_client.post(
        "/api/v1/documents",
        content=body(),
        headers={
            "Authorization": "Bearer token",
            "Content-Type": "application/x-www-form-urlencoded",
        },
    )
    assert response.status_code == 403
    assert read <= 1


def test_library_warnings_do_not_print_content(recwarn):
    """Two libraries put whole passages and answers in their warnings."""
    import warnings

    from rag_api.main import silence_warnings_with_content

    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        silence_warnings_with_content()
        warnings.warn("Relevance scores must be between 0 and 1, got [secret]")
        warnings.warn("Pydantic serializer warnings:\n  input_value=secret")
        warnings.warn("something else")
    assert [str(w.message) for w in shown] == ["something else"]
