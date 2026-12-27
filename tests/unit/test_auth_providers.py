"""How bearer tokens are verified: OpenID Connect, shared secret and plugins."""

import json
import time

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, rsa

from rag_api import auth
from rag_api.auth import AuthConfigError, AuthSpec, AuthUnavailable, InvalidToken
from rag_api.auth.oidc import OidcAuthenticator

pytestmark = pytest.mark.unit

ISSUER = "https://id.example.org/realms/main"
AUDIENCE = "ragling"
JWKS_URI = f"{ISSUER}/keys"


def _rsa():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


KEY, OTHER_KEY, EC_KEY = _rsa(), _rsa(), ec.generate_private_key(ec.SECP256R1())


def _jwk(key, kid, **extra):
    algorithm = (
        jwt.algorithms.ECAlgorithm
        if isinstance(key, ec.EllipticCurvePrivateKey)
        else jwt.algorithms.RSAAlgorithm
    )
    return {**algorithm.to_jwk(key.public_key(), as_dict=True), "kid": kid, **extra}


def _claims(**changes):
    claims = {
        "iss": ISSUER,
        "aud": AUDIENCE,
        "sub": "user-1",
        "exp": int(time.time()) + 300,
        **changes,
    }
    return {k: v for k, v in claims.items() if v is not None}


def _token(key=KEY, kid="k1", algorithm="RS256", **changes):
    headers = {"kid": kid} if kid else {}
    return jwt.encode(_claims(**changes), key, algorithm=algorithm, headers=headers)


class Idp:
    """A provider that publishes its keys and counts how often they are asked for."""

    def __init__(self, *keys, discovered_issuer=ISSUER, jwks_uri=JWKS_URI):
        self.keys = list(keys) or [_jwk(KEY, "k1", use="sig", alg="RS256")]
        self.metadata = {"issuer": discovered_issuer, "jwks_uri": jwks_uri}
        self.down = False
        self.key_requests = 0
        self.urls = []

    def __call__(self, request):
        self.urls.append(str(request.url))
        if self.down:
            raise httpx.ConnectError("down")
        if str(request.url).endswith("/.well-known/openid-configuration"):
            return httpx.Response(200, json=self.metadata)
        self.key_requests += 1
        return httpx.Response(200, json={"keys": self.keys})


def _authenticator(idp, **options):
    return OidcAuthenticator(
        **{"issuer": ISSUER, "audiences": [AUDIENCE], **options},
        transport=httpx.MockTransport(idp),
    )


class TestOidc:
    async def test_valid_token_identifies_the_user(self):
        identity = await _authenticator(Idp())(_token(name="Ada", scope="a b"))
        assert (identity.user_id, identity.name) == ("user-1", "Ada")
        assert identity.scopes == {"a", "b"}

    async def test_elliptic_curve_keys_work(self):
        authenticate = _authenticator(Idp(_jwk(EC_KEY, "e1")))
        token = _token(EC_KEY, kid="e1", algorithm="ES256")
        assert (await authenticate(token)).user_id == "user-1"

    @pytest.mark.parametrize(
        "changes",
        [
            {"exp": int(time.time()) - 3600},
            {"exp": None},
            {"nbf": int(time.time()) + 3600},
            {"iss": "https://evil.example.org"},
            {"iss": None},
            {"aud": "another-app"},
            {"aud": None},
            {"sub": None},
            {"sub": ""},
        ],
        ids=str,
    )
    async def test_wrong_claims_are_refused(self, changes):
        with pytest.raises(InvalidToken):
            await _authenticator(Idp())(_token(**changes))

    async def test_signature_from_another_key_is_refused(self):
        with pytest.raises(InvalidToken):
            await _authenticator(Idp())(_token(OTHER_KEY))

    async def test_unsigned_token_is_refused(self):
        token = jwt.encode(_claims(), None, algorithm="none", headers={"kid": "k1"})
        with pytest.raises(InvalidToken):
            await _authenticator(Idp())(token)

    async def test_public_key_used_as_a_shared_secret_is_refused(self):
        """The classic confusion: HS256 signed with the published RSA key."""
        import base64
        import hashlib
        import hmac

        pem = KEY.public_key().public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo,
        )

        def b64(data):
            return base64.urlsafe_b64encode(data).rstrip(b"=")

        body = b".".join(
            b64(json.dumps(part).encode())
            for part in ({"alg": "HS256", "kid": "k1"}, _claims())
        )
        signature = b64(hmac.new(pem, body, hashlib.sha256).digest())
        with pytest.raises(InvalidToken):
            await _authenticator(Idp())((body + b"." + signature).decode())

    async def test_symmetric_and_encryption_keys_are_ignored(self):
        secret = "s" * 32
        oct_key = {"kty": "oct", "kid": "k1", "alg": "HS256", "k": "c3Nz" * 11}
        idp = Idp(oct_key, _jwk(KEY, "enc", use="enc"))
        for token in (
            jwt.encode(_claims(), secret, "HS256", headers={"kid": "k1"}),
            _token(kid="enc"),
        ):
            with pytest.raises((InvalidToken, AuthUnavailable)):
                await _authenticator(idp)(token)

    @pytest.mark.parametrize("token", ["", "abc", "a.b.c", "é.é.é"])
    async def test_garbage_is_refused_without_asking_the_provider(self, token):
        idp = Idp()
        with pytest.raises(InvalidToken):
            await _authenticator(idp)(token)
        assert idp.urls == []

    async def test_several_audiences(self):
        authenticate = _authenticator(Idp(), audiences=["web", "bot"])
        assert await authenticate(_token(aud=["bot", "other"]))

    async def test_user_claim_can_be_changed(self):
        authenticate = _authenticator(Idp(), user_claim="employee_id")
        assert (await authenticate(_token(employee_id="e7"))).user_id == "e7"
        with pytest.raises(InvalidToken):
            await authenticate(_token())

    @pytest.mark.parametrize("claim", [["x"], 7, True])
    async def test_user_id_must_be_text(self, claim):
        with pytest.raises(InvalidToken):
            await _authenticator(Idp(), user_claim="uid")(_token(uid=claim))

    @pytest.mark.parametrize(
        "claims",
        [
            {"scope": "docs other"},
            {"scp": "docs other"},
            {"scp": ["docs", "other"]},
            {"permissions": ["docs", "other"]},
        ],
        ids=str,
    )
    async def test_scopes_from_the_usual_claims(self, claims):
        identity = await _authenticator(Idp())(_token(**claims))
        assert identity.scopes == {"docs", "other"}

    async def test_keys_are_fetched_once(self):
        idp = Idp()
        authenticate = _authenticator(idp)
        for _ in range(5):
            await authenticate(_token())
        assert idp.key_requests == 1

    async def test_made_up_key_ids_do_not_flood_the_provider(self):
        idp = Idp()
        authenticate = _authenticator(idp)
        await authenticate(_token())
        for n in range(20):
            with pytest.raises(InvalidToken):
                await authenticate(_token(OTHER_KEY, kid=f"made-up-{n}"))
        assert idp.key_requests == 1

    async def test_new_key_is_picked_up(self, monkeypatch):
        idp = Idp()
        authenticate = _authenticator(idp)
        await authenticate(_token())
        idp.keys = [_jwk(OTHER_KEY, "k2")]
        now = time.monotonic()
        monkeypatch.setattr("rag_api.auth.oidc._now", lambda: now + 60)
        assert await authenticate(_token(OTHER_KEY, kid="k2"))
        with pytest.raises(InvalidToken):
            await authenticate(_token())

    async def test_known_keys_outlive_a_provider_outage(self, monkeypatch):
        idp = Idp()
        authenticate = _authenticator(idp)
        await authenticate(_token())
        idp.down = True
        now = time.monotonic()
        monkeypatch.setattr("rag_api.auth.oidc._now", lambda: now + 7200)
        assert await authenticate(_token())

    async def test_unreachable_provider_is_not_the_users_fault(self, monkeypatch):
        idp = Idp()
        idp.down = True
        authenticate = _authenticator(idp)
        for _ in range(3):
            with pytest.raises(AuthUnavailable):
                await authenticate(_token())
        assert len(idp.urls) == 1
        idp.down = False
        now = time.monotonic()
        monkeypatch.setattr("rag_api.auth.oidc._now", lambda: now + 60)
        assert await authenticate(_token())

    @pytest.mark.parametrize(
        "idp",
        [
            Idp(discovered_issuer="https://evil.example.org"),
            Idp(jwks_uri="http://id.example.org/keys"),
        ],
        ids=["other issuer", "keys without TLS"],
    )
    async def test_untrustworthy_metadata_is_refused(self, idp):
        with pytest.raises(AuthUnavailable):
            await _authenticator(idp)(_token())
        assert idp.key_requests == 0

    async def test_keys_url_skips_discovery(self):
        idp = Idp()
        url = "http://keycloak:8080/keys"
        await _authenticator(idp, jwks_url=url)(_token())
        assert idp.urls == [url]


class TestSelection:
    @pytest.fixture(autouse=True)
    def _fresh_registry(self):
        auth.available_authenticators.cache_clear()
        yield
        auth.available_authenticators.cache_clear()

    async def test_shared_secret_is_the_default(self, fake_settings):
        secret = "s" * 32
        authenticate = auth.build_authenticator(
            fake_settings(ASSISTANT_JWT_SECRET=secret)
        )
        token = jwt.encode(
            {"sub": "42", "name": "Ada", "exp": time.time() + 60}, secret, "HS256"
        )
        assert (await authenticate(token)).user_id == "42"

    async def test_shared_secret_not_set(self, fake_settings):
        authenticate = auth.build_authenticator(
            fake_settings(ASSISTANT_JWT_SECRET=None)
        )
        with pytest.raises(AuthUnavailable):
            await authenticate("x")

    def test_oidc_from_settings(self, fake_settings):
        built = auth.build_authenticator(
            fake_settings(
                AUTH_PROVIDER="oidc",
                AUTH_OIDC_ISSUER=ISSUER,
                AUTH_OIDC_AUDIENCE="web, bot",
            )
        )
        assert built.audiences == ["web", "bot"]

    @pytest.mark.parametrize("missing", ["AUTH_OIDC_ISSUER", "AUTH_OIDC_AUDIENCE"])
    def test_oidc_names_the_missing_setting(self, fake_settings, missing):
        values = {"AUTH_OIDC_ISSUER": ISSUER, "AUTH_OIDC_AUDIENCE": AUDIENCE}
        with pytest.raises(AuthConfigError, match=missing):
            auth.build_authenticator(
                fake_settings(AUTH_PROVIDER="oidc", **{**values, missing: " "})
            )

    def test_unknown_provider_lists_the_available_ones(self, fake_settings):
        with pytest.raises(AuthConfigError, match="oidc, shared_secret"):
            auth.build_authenticator(fake_settings(AUTH_PROVIDER="nope"))

    def _plugin(self, monkeypatch, name):
        async def authenticate(token):
            return auth.Identity(user_id=token)

        spec = AuthSpec(name=name, build=lambda settings: authenticate)
        entry_point = type("EntryPoint", (), {"load": lambda self: spec})()
        monkeypatch.setattr(auth, "entry_points", lambda group: [entry_point])
        return authenticate

    def test_plugin_is_discovered(self, monkeypatch, fake_settings):
        plugin = self._plugin(monkeypatch, "custom")
        assert auth.build_authenticator(fake_settings(AUTH_PROVIDER="custom")) is plugin

    def test_plugin_cannot_replace_a_builtin(self, monkeypatch, fake_settings):
        plugin = self._plugin(monkeypatch, "shared_secret")
        assert auth.build_authenticator(fake_settings()) is not plugin
