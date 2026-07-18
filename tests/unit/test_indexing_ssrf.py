"""
Unit tests for SSRF protection in the indexing pipeline.

Covers:
- _validate_url: scheme checks, DNS resolution, private/public IP gating,
  allow_loopback dev mode, and return value (resolved IP string).
- _PinnedIPTransport: URL host rewriting, Host header, sni_hostname extension.
- _load_source: confirmed that resolved_ip / hostname flow through to fetch helpers.
"""

import socket
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

pytestmark = pytest.mark.unit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _addrinfo(ip: str):
    """Minimal socket.getaddrinfo return value for a single IPv4 address."""
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]


def _make_settings(**overrides):
    from rag_api.config import Settings

    return Settings(CMS_API_TOKEN="test-token", **overrides)


# ---------------------------------------------------------------------------
# _validate_url
# ---------------------------------------------------------------------------


class TestValidateUrl:
    def setup_method(self):
        from rag_api.services.indexing import _validate_url

        self.validate = _validate_url

    def test_returns_resolved_ip_for_public_address(self):
        with patch("socket.getaddrinfo", return_value=_addrinfo("93.184.216.34")):
            ip = self.validate("https://example.com/path", ["https"])
        assert ip == "93.184.216.34"

    def test_rejects_bad_scheme(self):
        with pytest.raises(ValueError, match="scheme"):
            self.validate("ftp://example.com", ["http", "https"])

    def test_rejects_missing_hostname(self):
        with pytest.raises(ValueError, match="hostname"):
            self.validate("https://", ["https"])

    def test_rejects_unresolvable_hostname(self):
        with patch("socket.getaddrinfo", side_effect=socket.gaierror("NXDOMAIN")):
            with pytest.raises(ValueError, match="Cannot resolve"):
                self.validate("https://does-not-exist.invalid", ["https"])

    def test_rejects_loopback_by_default(self):
        with patch("socket.getaddrinfo", return_value=_addrinfo("127.0.0.1")):
            with pytest.raises(ValueError, match="private/reserved"):
                self.validate("http://localhost:8080/", ["http", "https"])

    def test_allows_loopback_when_flag_set(self):
        with patch("socket.getaddrinfo", return_value=_addrinfo("127.0.0.1")):
            ip = self.validate(
                "http://localhost:8080/", ["http", "https"], allow_loopback=True
            )
        assert ip == "127.0.0.1"

    def test_rejects_rfc1918_private(self):
        for private_ip in ("10.0.0.1", "172.16.0.1", "192.168.1.1"):
            with patch("socket.getaddrinfo", return_value=_addrinfo(private_ip)):
                with pytest.raises(ValueError, match="private/reserved"):
                    self.validate(
                        f"http://internal.corp/", ["http", "https"]
                    )

    def test_rejects_link_local_metadata_ip(self):
        # 169.254.169.254 is the cloud metadata endpoint
        with patch("socket.getaddrinfo", return_value=_addrinfo("169.254.169.254")):
            with pytest.raises(ValueError, match="private/reserved"):
                self.validate("http://metadata.internal/", ["http", "https"])

    def test_rejects_ipv6_loopback(self):
        addrinfo_v6 = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0))]
        with patch("socket.getaddrinfo", return_value=addrinfo_v6):
            with pytest.raises(ValueError, match="private/reserved"):
                self.validate("http://ip6-localhost/", ["http"])

    def test_allows_ipv6_loopback_when_flag_set(self):
        addrinfo_v6 = [(socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 0, 0, 0))]
        with patch("socket.getaddrinfo", return_value=addrinfo_v6):
            ip = self.validate("http://ip6-localhost/", ["http"], allow_loopback=True)
        assert ip == "::1"


# ---------------------------------------------------------------------------
# _PinnedIPTransport
# ---------------------------------------------------------------------------


class TestPinnedIPTransport:
    def setup_method(self):
        from rag_api.services.indexing import _PinnedIPTransport

        self.Transport = _PinnedIPTransport

    @pytest.mark.asyncio
    async def test_rewrites_url_host_to_resolved_ip(self):
        captured: list[httpx.Request] = []

        async def fake_super(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, content=b"ok")

        transport = self.Transport("example.com", "93.184.216.34")
        original = httpx.Request("GET", "https://example.com/path?q=1")

        with patch.object(
            transport.__class__.__bases__[0],
            "handle_async_request",
            new=AsyncMock(side_effect=fake_super),
        ):
            await transport.handle_async_request(original)

        assert captured, "super().handle_async_request was not called"
        sent = captured[0]
        assert sent.url.host == "93.184.216.34", "URL host not rewritten to resolved IP"
        assert sent.url.path == "/path"
        assert sent.url.params["q"] == "1"

    @pytest.mark.asyncio
    async def test_sets_host_header_to_original_hostname(self):
        captured: list[httpx.Request] = []

        async def fake_super(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, content=b"ok")

        transport = self.Transport("example.com", "93.184.216.34")
        original = httpx.Request("GET", "https://example.com/")

        with patch.object(
            transport.__class__.__bases__[0],
            "handle_async_request",
            new=AsyncMock(side_effect=fake_super),
        ):
            await transport.handle_async_request(original)

        sent = captured[0]
        assert sent.headers.get("host") == "example.com"

    @pytest.mark.asyncio
    async def test_sets_sni_hostname_extension(self):
        captured: list[httpx.Request] = []

        async def fake_super(request: httpx.Request) -> httpx.Response:
            captured.append(request)
            return httpx.Response(200, content=b"ok")

        transport = self.Transport("example.com", "93.184.216.34")
        original = httpx.Request("GET", "https://example.com/")

        with patch.object(
            transport.__class__.__bases__[0],
            "handle_async_request",
            new=AsyncMock(side_effect=fake_super),
        ):
            await transport.handle_async_request(original)

        sent = captured[0]
        assert sent.extensions.get("sni_hostname") == b"example.com"


# ---------------------------------------------------------------------------
# _load_source — propagation of resolved IP
# ---------------------------------------------------------------------------


class TestLoadSourcePropagatesResolvedIp:
    """Verify that _load_source passes hostname+resolved_ip through to fetch helpers."""

    @pytest.mark.asyncio
    async def test_plain_text_receives_resolved_ip(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings(
            CMS_URL="https://cms.example.com",
            INDEXING_ALLOWED_URL_SCHEMES=["http", "https"],
        )

        with (
            patch("rag_api.services.indexing._validate_url", return_value="1.2.3.4") as mock_val,
            patch(
                "rag_api.services.indexing._load_plain_text",
                new=AsyncMock(
                    return_value=[MagicMock(page_content="hello", metadata={})]
                ),
            ) as mock_load,
        ):
            await _load_source("https://external.example.com/doc.txt", settings)

        mock_val.assert_called_once()
        call_kwargs = mock_load.call_args
        assert call_kwargs.kwargs.get("hostname") == "external.example.com"
        assert call_kwargs.kwargs.get("resolved_ip") == "1.2.3.4"

    @pytest.mark.asyncio
    async def test_compressed_receives_resolved_ip(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings(
            CMS_URL="https://cms.example.com",
            INDEXING_ALLOWED_URL_SCHEMES=["http", "https"],
        )

        with (
            patch("rag_api.services.indexing._validate_url", return_value="1.2.3.4"),
            patch(
                "rag_api.services.indexing._load_compressed",
                new=AsyncMock(
                    return_value=[MagicMock(page_content="archive", metadata={})]
                ),
            ) as mock_compressed,
        ):
            await _load_source("https://external.example.com/archive.zip", settings)

        call_kwargs = mock_compressed.call_args
        assert call_kwargs.kwargs.get("hostname") == "external.example.com"
        assert call_kwargs.kwargs.get("resolved_ip") == "1.2.3.4"

    @pytest.mark.asyncio
    async def test_validate_url_receives_allow_loopback_false_in_production(self):
        from rag_api.services.indexing import _load_source

        # Use a MagicMock for settings to avoid requiring full production secret
        # config — we only care about the ENV value here.
        settings = MagicMock()
        settings.ENV = "production"
        settings.CMS_URL = "https://cms.example.com"
        settings.INDEXING_ALLOWED_URL_SCHEMES = ["http", "https"]

        with (
            patch("rag_api.services.indexing._validate_url", return_value="1.2.3.4") as mock_val,
            patch(
                "rag_api.services.indexing._load_plain_text",
                new=AsyncMock(
                    return_value=[MagicMock(page_content="x", metadata={})]
                ),
            ),
        ):
            await _load_source("https://external.example.com/doc.txt", settings)

        _call = mock_val.call_args
        assert _call.kwargs.get("allow_loopback") is False

    @pytest.mark.asyncio
    async def test_validate_url_receives_allow_loopback_true_in_development(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings(
            ENV="development",
            CMS_URL="https://cms.example.com",
            INDEXING_ALLOWED_URL_SCHEMES=["http", "https"],
        )

        with (
            patch("rag_api.services.indexing._validate_url", return_value="127.0.0.1") as mock_val,
            patch(
                "rag_api.services.indexing._load_plain_text",
                new=AsyncMock(
                    return_value=[MagicMock(page_content="x", metadata={})]
                ),
            ),
        ):
            await _load_source("http://localhost:8000/doc.txt", settings)

        _call = mock_val.call_args
        assert _call.kwargs.get("allow_loopback") is True

    @pytest.mark.asyncio
    async def test_cms_url_skips_validation(self):
        from rag_api.services.indexing import _load_source

        settings = _make_settings(
            CMS_URL="https://cms.example.com",
            INDEXING_ALLOWED_URL_SCHEMES=["http", "https"],
        )

        with (
            patch("rag_api.services.indexing._validate_url") as mock_val,
            patch(
                "rag_api.services.indexing._load_cms_file",
                new=AsyncMock(
                    return_value=[MagicMock(page_content="cms", metadata={})]
                ),
            ),
        ):
            await _load_source(
                "https://cms.example.com/uploads/file.pdf", settings
            )

        mock_val.assert_not_called()
