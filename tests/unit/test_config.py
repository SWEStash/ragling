"""
Unit tests for Settings computed fields and validators.

All tests use direct Settings instantiation — no real .env file needed,
pure Pydantic validation and computed-field logic.
"""

import pytest

pytestmark = pytest.mark.unit


def fake_settings(**overrides):
    """Return a Settings instance with explicit overrides; base values come from .env."""
    from rag_api.config import Settings

    return Settings(**overrides)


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


class TestChatModelTierResolution:
    """Fallback chain: mini → general, nano → mini → general, eval → mini → general."""

    def test_all_unset_falls_back_to_general(self):
        s = fake_settings(
            AI_SERVICE_CHAT_DEPLOYMENT_NAME="gpt-general",
            AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME=None,
            AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME=None,
            AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME=None,
        )
        assert s.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME == "gpt-general"
        assert s.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME == "gpt-general"
        assert s.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME == "gpt-general"

    def test_mini_set_cascades_to_nano_and_eval(self):
        s = fake_settings(
            AI_SERVICE_CHAT_DEPLOYMENT_NAME="gpt-general",
            AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME="gpt-mini",
            AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME=None,
            AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME=None,
        )
        assert s.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME == "gpt-mini"
        assert s.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME == "gpt-mini"
        assert s.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME == "gpt-mini"

    def test_all_tiers_set_explicitly(self):
        s = fake_settings(
            AI_SERVICE_CHAT_DEPLOYMENT_NAME="gpt-general",
            AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME="gpt-mini",
            AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME="gpt-nano",
            AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME="gpt-eval",
        )
        assert s.AI_SERVICE_CHAT_DEPLOYMENT_NAME == "gpt-general"
        assert s.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME == "gpt-mini"
        assert s.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME == "gpt-nano"
        assert s.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME == "gpt-eval"

    def test_nano_set_but_mini_unset_uses_general_for_mini(self):
        s = fake_settings(
            AI_SERVICE_CHAT_DEPLOYMENT_NAME="gpt-general",
            AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME=None,
            AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME="gpt-nano",
            AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME=None,
        )
        assert s.AI_SERVICE_CHAT_MINI_DEPLOYMENT_NAME == "gpt-general"
        assert s.AI_SERVICE_CHAT_NANO_DEPLOYMENT_NAME == "gpt-nano"
        # eval falls through mini → general
        assert s.AI_SERVICE_CHAT_EVAL_DEPLOYMENT_NAME == "gpt-general"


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
            ("development", None, False),
            ("development", False, False),
            ("development", True, True),
            ("testing", None, False),
            ("testing", False, False),
            ("testing", True, True),
            ("production", None, False),
            ("production", False, False),
            ("production", True, False),
        ],
    )
    def test_auth_disabled_logic(self, env, override, expected):
        kwargs = {"ENV": env}
        # ensure OVERRIDE_AUTH_DISABLED is not set even if is set in the .env, to avoid confusion in this test
        kwargs["OVERRIDE_AUTH_DISABLED"] = override
        s = fake_settings(**kwargs)
        assert s.AUTH_DISABLED is expected

    def test_database_uri_format(self):
        s = fake_settings(POSTGRES_DB="mydb", POSTGRES_HOST="localhost")
        uri = str(s.DATABASE_URI)
        assert uri.startswith("postgresql+psycopg://")
        assert "localhost" in uri
        assert "mydb" in uri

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


class TestMinContentChars:
    def test_is_positive(self):
        assert fake_settings().INDEXING_MIN_CONTENT_CHARS > 0


class TestIndexingChunkSettings:
    def test_chunk_size_is_positive(self):
        assert fake_settings().INDEXING_CHUNK_SIZE > 0

    def test_chunk_overlap_is_non_negative(self):
        assert fake_settings().INDEXING_CHUNK_OVERLAP >= 0

    def test_chunk_overlap_is_less_than_chunk_size(self):
        s = fake_settings()
        assert s.INDEXING_CHUNK_OVERLAP < s.INDEXING_CHUNK_SIZE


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
