"""
End-to-end tests for the long-term memory feature.

Tests memory CRUD endpoints and verifies that seeded memories influence
real LLM responses. NO mocks — all services are real.

Assertions are keyword-based to handle non-deterministic LLM output.

Prerequisites:
    make generate-samples
    make seed-e2e-db
    uv run pytest -m e2e
"""

import pytest

pytestmark = [pytest.mark.e2e, pytest.mark.slow]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chat_prefix(e2e_settings) -> str:
    v = e2e_settings.API_VERSION.split(".")[0]
    return f"/api/v{v}/chat"


_MEMORY_ITEMS = [
    ("name", "The user's name is Sam", "identity"),
    ("field", "Works with sensor data", "identity"),
    ("interest", "Is interested in decision trees", "preference"),
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
async def e2e_memory_cleanup(e2e_client, e2e_settings):
    """Cleanup: delete all test memories after each test."""
    yield
    prefix = _chat_prefix(e2e_settings)
    # List and delete all memories
    resp = await e2e_client.get(f"{prefix}/memory/")
    if resp.status_code == 200:
        for item in resp.json().get("items", []):
            await e2e_client.delete(f"{prefix}/memory/{item['key']}")


# ---------------------------------------------------------------------------
# 1. Memory CRUD endpoints
# ---------------------------------------------------------------------------


class TestMemoryCRUDEndpoints:
    """Real HTTP CRUD against the running app."""

    async def test_put_and_list_memories(
        self, e2e_client, e2e_settings, e2e_memory_cleanup
    ):
        prefix = _chat_prefix(e2e_settings)

        for key, content, category in _MEMORY_ITEMS:
            resp = await e2e_client.put(
                f"{prefix}/memory/{key}",
                json={"key": key, "content": content, "category": category},
            )
            assert resp.status_code == 200, f"PUT {key} failed: {resp.text}"
            data = resp.json()
            assert data["key"] == key
            assert data["content"] == content

        resp = await e2e_client.get(f"{prefix}/memory/")
        assert resp.status_code == 200
        items = resp.json()["items"]
        assert len(items) == 3
        keys = {item["key"] for item in items}
        assert keys == {"name", "field", "interest"}

    async def test_upsert_overwrites_content(
        self, e2e_client, e2e_settings, e2e_memory_cleanup
    ):
        prefix = _chat_prefix(e2e_settings)

        await e2e_client.put(
            f"{prefix}/memory/name",
            json={
                "key": "name",
                "content": "Their name is Sam",
                "category": "identity",
            },
        )
        await e2e_client.put(
            f"{prefix}/memory/name",
            json={"key": "name", "content": "Se llama Pedro", "category": "identity"},
        )

        resp = await e2e_client.get(f"{prefix}/memory/")
        items = resp.json()["items"]
        name_items = [i for i in items if i["key"] == "name"]
        assert len(name_items) == 1
        assert name_items[0]["content"] == "Se llama Pedro"

    async def test_delete_memory(self, e2e_client, e2e_settings, e2e_memory_cleanup):
        prefix = _chat_prefix(e2e_settings)

        await e2e_client.put(
            f"{prefix}/memory/name",
            json={
                "key": "name",
                "content": "Their name is Sam",
                "category": "identity",
            },
        )
        resp = await e2e_client.delete(f"{prefix}/memory/name")
        assert resp.status_code == 204

        resp = await e2e_client.get(f"{prefix}/memory/")
        keys = {item["key"] for item in resp.json()["items"]}
        assert "name" not in keys


# ---------------------------------------------------------------------------
# 2. Memory influences LLM responses
# ---------------------------------------------------------------------------


class TestMemoryInfluencesResponse:
    """Seeded memories should influence real LLM output."""

    async def test_greeting_uses_user_name(
        self, e2e_client, e2e_settings, e2e_memory_cleanup
    ):
        """Seed user name → greet → LLM should mention the name."""
        prefix = _chat_prefix(e2e_settings)

        await e2e_client.put(
            f"{prefix}/memory/name",
            json={
                "key": "name",
                "content": "The user's name is Sam",
                "category": "identity",
            },
        )

        resp = await e2e_client.post(
            f"{prefix}/responses/",
            json={"input": "Hello! How are you?"},
        )
        assert resp.status_code == 200
        answer = resp.json()["output_text"].lower()
        assert "sam" in answer, (
            f"Expected 'Sam' in greeting response, got: {resp.json()['output_text'][:200]}"
        )

    @pytest.mark.parametrize(
        "question",
        [
            "Can you give me an example of data leakage in my line of work?",
            "Give me an example of overfitting in my field.",
        ],
    )
    async def test_field_of_work_aware_response(
        self, e2e_client, e2e_settings, e2e_memory_cleanup, question
    ):
        """Seed the field of work → ask for an example → the answer should use it."""
        prefix = _chat_prefix(e2e_settings)

        await e2e_client.put(
            f"{prefix}/memory/field",
            json={
                "key": "field",
                "content": "The user works with data from industrial sensors",
                "category": "identity",
            },
        )

        resp = await e2e_client.post(
            f"{prefix}/responses/",
            json={"input": question},
        )
        assert resp.status_code == 200
        answer = resp.json()["output_text"].lower()
        field_keywords = ["sensor", "industr", "machine", "equipment", "maintenance"]
        assert any(kw in answer for kw in field_keywords), (
            f"Expected a reference to the field of work in answer, got: {resp.json()['output_text'][:300]}"
        )
