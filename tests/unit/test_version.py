"""One version, in pyproject.toml, which does not decide the addresses of the API."""

import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
def test_the_api_shows_the_version_of_the_package(
    mock_chat_model, mock_embedding_model
):
    from rag_api.main import app

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert app.openapi()["info"]["version"] == project["project"]["version"]


@pytest.mark.unit
def test_a_release_does_not_move_the_endpoints(mock_chat_model, mock_embedding_model):
    from rag_api.main import app

    paths = set(app.openapi()["paths"]) - {"/"}
    assert paths
    assert all(path.startswith("/api/v1/") for path in paths)


@pytest.mark.unit
def test_compose_downloads_the_image_of_this_version():
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    compose = (REPO_ROOT / "compose.yaml").read_text("utf-8")
    image = f"image: ghcr.io/swestash/ragling:{project['project']['version']} # x-rel"
    assert image in compose
