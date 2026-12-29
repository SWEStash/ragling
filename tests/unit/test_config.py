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
    def test_csv_string_parsed(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com,http://b.com")
        assert len(s.cors_origins) == 2

    def test_csv_with_whitespace_stripped(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com , http://b.com")
        assert all(" " not in o for o in s.cors_origins)

    def test_single_origin_string(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com")
        assert len(s.cors_origins) == 1

    def test_backend_cors_origins_remains_string(self):
        s = fake_settings(BACKEND_CORS_ORIGINS="http://a.com,http://b.com")
        assert isinstance(s.BACKEND_CORS_ORIGINS, str)


class TestLangfuseTracingEnvironment:
    """LANGFUSE_TRACING_ENVIRONMENT falls back to ENV when not explicitly set.

    The falsy (rather than `is None`) check matters: deployments pass this
    through as ${LANGFUSE_TRACING_ENVIRONMENT:-}, so an unset variable arrives
    as an empty string. Langfuse resolves environment="" back to None, which
    would drop every trace and score into the "default" environment.
    """

    def test_unset_falls_back_to_env(self):
        s = fake_settings(ENV="development", LANGFUSE_TRACING_ENVIRONMENT=None)
        assert s.LANGFUSE_TRACING_ENVIRONMENT == "development"

    def test_empty_string_falls_back_to_env(self):
        s = fake_settings(ENV="testing", LANGFUSE_TRACING_ENVIRONMENT="")
        assert s.LANGFUSE_TRACING_ENVIRONMENT == "testing"

    def test_explicit_value_is_preserved(self):
        s = fake_settings(ENV="development", LANGFUSE_TRACING_ENVIRONMENT="staging")
        assert s.LANGFUSE_TRACING_ENVIRONMENT == "staging"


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


_PROD_SECRETS = {
    "POSTGRES_PASSWORD": "x" * 32,
    "ASSISTANT_JWT_SECRET": "x" * 32,
    "M2M_API_KEYS": "x" * 32,
    "BACKEND_CORS_ORIGINS": "https://example.com",
}


class TestComputedFields:
    def test_is_production_true_when_env_production(self):
        s = fake_settings(ENV="production", **_PROD_SECRETS)
        assert s.IS_PRODUCTION is True

    def test_unknown_env_is_treated_as_production(self):
        """A typo must not switch the production checks off."""
        assert fake_settings(ENV="prod", **_PROD_SECRETS).IS_PRODUCTION is True
        with pytest.raises(ValueError, match="Insecure production config"):
            fake_settings(ENV="prod", **{**_PROD_SECRETS, "M2M_API_KEYS": "short"})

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
        if env == "production":
            kwargs.update(_PROD_SECRETS)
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


class TestProductionSecretValidation:
    """Production env must reject weak/missing secrets."""

    _strong = "x" * 32

    def _prod_base(self):
        return dict(
            ENV="production",
            POSTGRES_PASSWORD=self._strong,
            ASSISTANT_JWT_SECRET=self._strong,
            M2M_API_KEYS=self._strong,
            BACKEND_CORS_ORIGINS="https://example.com",
        )

    def test_production_with_strong_secrets_ok(self):
        s = fake_settings(**self._prod_base())
        assert s.IS_PRODUCTION is True

    @pytest.mark.parametrize(
        "field",
        ["POSTGRES_PASSWORD", "ASSISTANT_JWT_SECRET", "M2M_API_KEYS"],
    )
    def test_production_rejects_default_value(self, field):
        kwargs = self._prod_base()
        kwargs[field] = "postgres"
        with pytest.raises(ValueError, match="weak/default|chars in production"):
            fake_settings(**kwargs)

    @pytest.mark.parametrize(
        "field",
        ["POSTGRES_PASSWORD", "ASSISTANT_JWT_SECRET"],
    )
    def test_production_rejects_short_secret(self, field):
        kwargs = self._prod_base()
        kwargs[field] = "short"
        with pytest.raises(ValueError, match="chars in production"):
            fake_settings(**kwargs)

    def test_production_rejects_missing_jwt_secret(self):
        kwargs = self._prod_base()
        kwargs["ASSISTANT_JWT_SECRET"] = None
        with pytest.raises(ValueError, match="ASSISTANT_JWT_SECRET"):
            fake_settings(**kwargs)

    def test_production_rejects_missing_m2m_keys(self):
        kwargs = self._prod_base()
        kwargs["M2M_API_KEYS"] = None
        with pytest.raises(ValueError, match="M2M_API_KEYS"):
            fake_settings(**kwargs)

    @pytest.mark.parametrize(
        "alternative",
        [{"AUTH_PROVIDER": "oidc"}, {"TRUSTED_SERVICE_KEY": "x" * 32}],
        ids=str,
    )
    def test_shared_secret_is_optional_with_another_way_in(self, alternative):
        kwargs = {**self._prod_base(), "ASSISTANT_JWT_SECRET": None, **alternative}
        assert fake_settings(**kwargs).IS_PRODUCTION

    def test_api_keys_are_optional_when_tokens_can_manage_content(self):
        kwargs = {**self._prod_base(), "M2M_API_KEYS": None}
        assert fake_settings(**kwargs, AUTH_CONTENT_SCOPE="docs").IS_PRODUCTION

    @pytest.mark.parametrize("scope", ["openid", "profile", "docs write"])
    def test_content_scope_cannot_be_one_everybody_has(self, scope):
        with pytest.raises(ValueError, match="AUTH_CONTENT_SCOPE"):
            fake_settings(AUTH_CONTENT_SCOPE=scope)

    def test_empty_auth_settings_mean_unset(self):
        s = fake_settings(AUTH_PROVIDER="", AUTH_CONTENT_SCOPE="")
        assert (s.AUTH_PROVIDER, s.AUTH_CONTENT_SCOPE) == ("shared_secret", None)

    def test_oidc_settings_without_choosing_it_are_an_error(self):
        with pytest.raises(ValueError, match="AUTH_PROVIDER=oidc"):
            fake_settings(AUTH_OIDC_ISSUER="https://id.example.org")

    def test_production_rejects_weak_token_in_csv(self):
        kwargs = self._prod_base()
        kwargs["M2M_API_KEYS"] = f"{self._strong},postgres"
        with pytest.raises(ValueError, match="weak/default|chars in production"):
            fake_settings(**kwargs)

    def test_non_production_allows_weak_secrets(self):
        # dev/testing keep the trivial-creds workflow
        s = fake_settings(ENV="development", POSTGRES_PASSWORD="postgres")
        assert s.POSTGRES_PASSWORD == "postgres"


class TestAuthDisabledFailClosed:
    """OVERRIDE_AUTH_DISABLED=True outside dev/testing has no effect."""

    def test_dev_allows_auth_disabled(self):
        s = fake_settings(ENV="development", OVERRIDE_AUTH_DISABLED=True)
        assert s.AUTH_DISABLED is True

    def test_testing_allows_auth_disabled(self):
        s = fake_settings(ENV="testing", OVERRIDE_AUTH_DISABLED=True)
        assert s.AUTH_DISABLED is True

    def test_staging_ignores_auth_disabled(self):
        s = fake_settings(ENV="staging", OVERRIDE_AUTH_DISABLED=True, **_PROD_SECRETS)
        assert s.AUTH_DISABLED is False

    def test_production_silently_forces_auth_enabled(self):
        # production computed_field forces AUTH_DISABLED=False before the validator
        # runs, so the validator does not raise — auth is simply on.
        s = fake_settings(
            ENV="production",
            OVERRIDE_AUTH_DISABLED=True,
            **_PROD_SECRETS,
        )
        assert s.AUTH_DISABLED is False


class TestCORSHardening:
    """Reject '*' anywhere; require https in production (empty list allowed)."""

    def test_wildcard_rejected_in_dev(self):
        with pytest.raises(ValueError, match=r"\*"):
            fake_settings(ENV="development", BACKEND_CORS_ORIGINS="*")

    def test_wildcard_rejected_in_production(self):
        kwargs = dict(_PROD_SECRETS)
        kwargs["BACKEND_CORS_ORIGINS"] = "*"
        with pytest.raises(ValueError, match=r"\*"):
            fake_settings(ENV="production", **kwargs)

    def test_production_rejects_http_origin(self):
        kwargs = dict(_PROD_SECRETS)
        kwargs["BACKEND_CORS_ORIGINS"] = "http://x.com"
        with pytest.raises(ValueError, match="https"):
            fake_settings(ENV="production", **kwargs)

    def test_production_allows_empty_origins(self):
        kwargs = dict(_PROD_SECRETS)
        kwargs["BACKEND_CORS_ORIGINS"] = ""
        s = fake_settings(ENV="production", **kwargs)
        assert s.cors_origins == []

    def test_production_accepts_https_origin(self):
        kwargs = dict(_PROD_SECRETS)
        kwargs["BACKEND_CORS_ORIGINS"] = "https://a.com,https://b.com"
        s = fake_settings(ENV="production", **kwargs)
        assert s.cors_origins == ["https://a.com", "https://b.com"]

    def test_dev_still_allows_http_localhost(self):
        s = fake_settings(
            ENV="development", BACKEND_CORS_ORIGINS="http://localhost:3000"
        )
        assert s.cors_origins == ["http://localhost:3000"]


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


def test_chat_options_are_read_as_json(monkeypatch):
    from rag_api.config import Settings

    monkeypatch.setenv(
        "AI_SERVICE_CHAT_NANO_OPTIONS", '{"reasoning_effort": "minimal"}'
    )
    settings = Settings()
    assert settings.AI_SERVICE_CHAT_NANO_OPTIONS == {"reasoning_effort": "minimal"}
    assert settings.AI_SERVICE_CHAT_OPTIONS == {}


@pytest.mark.unit
def test_startup_errors_do_not_show_secrets(fake_settings):
    """The message goes to the log, and Pydantic adds the settings it was given."""
    with pytest.raises(ValueError) as error:
        fake_settings(ENV="production", TRUSTED_SERVICE_KEY="s3cret")
    assert "TRUSTED_SERVICE_KEY must be at least" in str(error.value)
    assert "s3cret" not in str(error.value)
