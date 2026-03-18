"""
Unit tests for Settings computed fields and validators.

All tests use direct Settings instantiation — no real .env file needed,
pure Pydantic validation and computed-field logic.
"""

import pytest

pytestmark = pytest.mark.unit

# Minimal required fields to instantiate Settings without a real .env file.
# Mirrors _TEST_ENV from conftest.py (copied here so this file is self-contained).
_TEST_ENV = {
    "AI_SERVICE_API_KEY": "test-key",
    "AI_SERVICE_ENDPOINT": "https://test.openai.azure.com/",
    "AI_SERVICE_CHAT_DEPLOYMENT_NAME": "gpt-4o-mini",
    "AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME": "text-embedding-3-small",
    "LANGFUSE_PUBLIC_KEY": "test-public-key",
    "LANGFUSE_SECRET_KEY": "test-secret-key",
    "LANGFUSE_HOST": "http://localhost:3000",
    "CMS_URL": "http://localhost:1400",
    "CMS_API_TOKEN": "test-token",
    "POSTGRES_HOST": "localhost",
    "POSTGRES_PORT": "5432",
    "POSTGRES_USER": "postgres",
    "POSTGRES_PASSWORD": "postgres",
    "POSTGRES_DB": "rag_unit_test",
    "API_PORT": "8000",
    "RAG_THRESHOLD_SCORE": "0.3",
    "RAG_ASSISTANT_NAME": "Asistente",
    "ENV": "testing",
}


def fake_settings(**overrides):
    """Return a Settings instance merging _TEST_ENV with the given overrides."""
    from rag_api.config import Settings

    return Settings(**{**_TEST_ENV, **overrides})


class TestCORSOriginsValidator:
    def test_json_array_string_parsed(self, monkeypatch):
        # pydantic_settings JSON-parses list fields from env vars before the validator runs
        monkeypatch.setenv("BACKEND_CORS_ORIGINS", '["http://a.com","http://b.com"]')
        from rag_api.config import Settings

        s = Settings()
        assert len(s.BACKEND_CORS_ORIGINS) == 2

    def test_csv_string_parsed(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com,http://b.com")
        assert len(s.BACKEND_CORS_ORIGINS) == 2

    def test_csv_with_whitespace_stripped(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com , http://b.com")
        origins = [str(o) for o in s.BACKEND_CORS_ORIGINS]
        assert all(" " not in o for o in origins)

    def test_list_passthrough(self):
        s = fake_settings(BACKEND_CORS_ORIGINS=["http://a.com", "http://b.com"])
        assert len(s.BACKEND_CORS_ORIGINS) == 2

    def test_single_origin_string(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com")
        assert len(s.BACKEND_CORS_ORIGINS) == 1


class TestComputedFields:
    def test_is_production_true_when_env_production(self):
        s = fake_settings(ENV="production")
        assert s.IS_PRODUCTION is True

    def test_is_production_false_when_env_testing(self):
        s = fake_settings(ENV="testing")
        assert s.IS_PRODUCTION is False

    @pytest.mark.parametrize(
        "env,override,expected",
        [
            ("production", None, False),
            ("testing", None, True),
            ("production", True, True),
            ("testing", False, False),
        ],
    )
    def test_auth_disabled_logic(self, env, override, expected):
        kwargs = {"ENV": env}
        if override is not None:
            kwargs["OVERRIDE_AUTH_DISABLED"] = override
        s = fake_settings(**kwargs)
        assert s.AUTH_DISABLED is expected

    def test_database_uri_format(self):
        s = fake_settings()
        uri = str(s.DATABASE_URI)
        assert uri.startswith("postgresql+psycopg://")
        assert "localhost" in uri
        assert "rag_unit_test" in uri

    def test_pg_conninfo_format(self):
        s = fake_settings()
        conninfo = s.PG_CONNINFO
        assert "host=" in conninfo
        assert "port=" in conninfo
        assert "dbname=" in conninfo
        assert "user=" in conninfo
        assert "password=" in conninfo

    def test_database_uri_special_chars_in_password(self):
        s = fake_settings(POSTGRES_PASSWORD="p@ss#word")
        uri = str(s.DATABASE_URI)
        assert "localhost" in uri


class TestGetSettingsCache:
    def test_get_settings_returns_same_instance(self):
        from rag_api.config import get_settings

        a = get_settings()
        b = get_settings()
        assert a is b

    def test_cache_clears_after_cache_clear(self):
        from rag_api.config import get_settings

        first = get_settings()
        get_settings.cache_clear()
        try:
            second = get_settings()
            assert second is not first
        finally:
            get_settings.cache_clear()
