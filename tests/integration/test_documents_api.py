"""Content API against a real database: API → queue → worker → vector store.

Only the AI models and Docling are replaced.
"""

import asyncio
import io
import zipfile
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_api.models.db import (
    DocumentChunk,
    DocumentSource,
    EmbeddingModel,
    IndexingJobStatus,
    IndexingOperation,
    IndexingQueue,
)
from rag_api.services.ai import SummaryWithLanguage
from rag_api.services.indexing import IndexingService, seed_active_embedding_model

pytestmark = pytest.mark.integration

BODY = "Gradient descent updates parameters against the gradient of the loss. " * 5
SUMMARIZE = "rag_api.services.indexing.generate_summary_with_language"


class Harness:
    """The API plus a worker that runs when told to."""

    def __init__(self, client, factory, vector_store, settings):
        self.client = client
        self.factory = factory
        self.vector_store = vector_store
        self.settings = settings
        self.prefix = f"it-{uuid4().hex[:8]}-"

    def service(self, session):
        return IndexingService(
            db=session, vector_store=self.vector_store, settings=self.settings
        )

    async def submit(self, name="doc", files=None, **data):
        data.setdefault("external_id", self.prefix + name)
        if not files and "urls" not in data:
            data.setdefault("text", BODY)
        response = await self.client.post("/documents", data=data, files=files)
        assert response.status_code == 202, response.text
        return response.json()

    async def work(self) -> int:
        """Run every due job, like the worker loop does. Returns how many ran."""
        ran = 0
        while True:
            async with self.factory() as session:
                svc = self.service(session)
                job = await svc.claim_next_job()
                if job is None:
                    return ran
                await svc.process_job(job)
                ran += 1

    async def read(self, document_id):
        return (await self.client.get(f"/documents/{document_id}")).json()

    async def chunks(self, document_id):
        return (await self.client.get(f"/documents/{document_id}/chunks")).json()

    async def job(self, job_id):
        async with self.factory() as session:
            return await session.get(IndexingQueue, job_id)

    async def vector_count(self, external_id):
        table = self.vector_store.get_table_name()
        async with self.factory() as session:
            return await session.scalar(
                text(
                    f"SELECT count(*) FROM {table} "
                    "WHERE langchain_metadata->>'document_id' = :id"
                ),
                {"id": external_id},
            )


@pytest.fixture
async def api(
    pg_async_engine,
    create_custom_schema,
    indexing_vector_store,
    fake_settings,
    tmp_path,
):
    from rag_api import dependencies as deps
    from rag_api.routers.documents import router

    settings = fake_settings(
        UPLOAD_DIR=tmp_path,
        PUBLIC_CONTENT_BASE_URL=None,
        OVERRIDE_AUTH_DISABLED=False,
        M2M_API_KEYS="test-key",
    )
    factory = async_sessionmaker(bind=pg_async_engine, expire_on_commit=False)

    async def get_db():
        async with factory() as session:
            yield session

    app = FastAPI()
    app.include_router(router, prefix="/documents")
    app.dependency_overrides |= {
        deps.get_async_db: get_db,
        deps.get_vector_store: lambda: indexing_vector_store,
        deps.get_settings: lambda: settings,
        deps.check_m2m_rate_limit: lambda: None,
        deps.get_indexing_service: None,
    }
    del app.dependency_overrides[deps.get_indexing_service]
    transport = ASGITransport(app=app)
    summary = SummaryWithLanguage(summary="About optimization.", language="en")
    async with AsyncClient(
        transport=transport, base_url="http://test", headers={"X-API-Key": "test-key"}
    ) as client:
        harness = Harness(client, factory, indexing_vector_store, settings)
        with (
            patch(SUMMARIZE, AsyncMock(return_value=summary)) as harness.summarize,
            patch("rag_api.dependencies.get_settings", lambda: settings),
        ):
            yield harness
    async with factory() as session, session.begin():
        params = {"prefix": harness.prefix + "%"}
        await session.execute(
            text(
                f"DELETE FROM {indexing_vector_store.get_table_name()} "
                "WHERE langchain_metadata->>'document_id' LIKE :prefix"
            ),
            params,
        )
        for table in ("indexing_queue", "document_sources"):
            await session.execute(
                text(f"DELETE FROM {table} WHERE source_id LIKE :prefix"), params
            )


class TestSubmit:
    async def test_text_alone_is_enough(self, api):
        accepted = await api.submit()
        assert accepted["document"]["status"] == "pending"
        assert await api.work() == 1

        doc = await api.read(accepted["document"]["id"])
        assert doc["status"] == "indexed"
        assert doc["language"] == "en"
        assert doc["summary"] == "About optimization."
        assert doc["chunk_count"] >= 1
        chunks = await api.chunks(doc["id"])
        assert "Gradient descent" in chunks[0]["content"]
        assert "[Summary: About optimization.]" in chunks[0]["content"]

    async def test_metadata_reaches_what_is_embedded(self, api):
        accepted = await api.submit(
            title="Optimizers",
            authors=["José Núñez", "Ana Example"],
            tags=["training"],
            published_at="2024-05-01",
            public_url="https://example.org/optimizers",
        )
        await api.work()
        [chunk, *_] = await api.chunks(accepted["document"]["id"])
        assert chunk["content"].startswith(
            "[Metadata: Title: Optimizers | Authors: José Núñez, Ana Example"
            " | Tags: training | Date: 2024-05-01]"
        )
        assert chunk["metadata"]["public_url"] == "https://example.org/optimizers"

    async def test_files_of_several_kinds(self, api):
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as zf:
            zf.writestr("inside.md", "Zipped notes on regularization. " * 10)
        accepted = await api.submit(
            files=[
                ("files", ("notes.txt", BODY.encode())),
                ("files", ("pack.zip", archive.getvalue())),
            ]
        )
        with patch(
            "rag_api.services.indexing.generate_summary", AsyncMock(return_value="s")
        ):
            await api.work()
        assert accepted["document"]["title"] == "notes"
        content = " ".join(
            c["content"] for c in await api.chunks(accepted["document"]["id"])
        )
        assert "Gradient descent" in content and "Zipped notes" in content

    async def test_generated_id_when_none_is_given(self, api):
        response = await api.client.post("/documents", data={"text": BODY})
        doc = response.json()["document"]
        assert doc["external_id"] == doc["id"]
        await api.client.delete(f"/documents/{doc['id']}")
        await api.work()

    @pytest.mark.parametrize(
        ("data", "files", "expected"),
        [
            ({}, None, 422),
            ({"text": "   "}, None, 422),
            ({}, [("files", ("run.exe", b"MZ"))], 415),
            ({"urls": "file:///etc/passwd"}, None, 422),
            ({"text": "x", "public_url": "javascript:alert(1)"}, None, 422),
            ({"text": "x", "language": "not a language"}, None, 422),
            ({"text": "x", "published_at": "yesterday"}, None, 422),
        ],
    )
    async def test_rejects(self, api, data, files, expected):
        response = await api.client.post("/documents", data=data, files=files)
        assert response.status_code == expected, response.text

    async def test_oversized_upload_leaves_nothing_behind(self, api):
        with patch.object(
            type(api.settings), "INDEXING_MAX_DOWNLOAD_BYTES", property(lambda s: 100)
        ):
            response = await api.client.post(
                "/documents", files=[("files", ("a.txt", b"x" * 101))]
            )
        assert response.status_code == 413
        assert not [p for p in api.settings.UPLOAD_DIR.rglob("*") if p.is_file()]

    async def test_file_name_is_never_a_path(self, api):
        await api.submit(files=[("files", ("../../evil.txt", BODY.encode()))])
        [stored] = [p for p in api.settings.UPLOAD_DIR.rglob("*") if p.is_file()]
        assert stored.resolve().is_relative_to(api.settings.UPLOAD_DIR.resolve())
        assert "evil" not in stored.name


class TestReplace:
    async def test_same_external_id_replaces_content_and_files(self, api):
        first = await api.submit(text="Old content about kernels. " * 10)
        await api.work()
        second = await api.submit(text="New content about attention. " * 10)
        assert second["document"]["id"] == first["document"]["id"]
        await api.work()

        chunks = await api.chunks(first["document"]["id"])
        assert all("attention" in c["content"] for c in chunks)
        assert await api.vector_count(api.prefix + "doc") == len(chunks)
        assert len([p for p in api.settings.UPLOAD_DIR.rglob("*") if p.is_file()]) == 1

    async def test_unchanged_document_costs_nothing(self, api):
        await api.submit()
        await api.work()
        api.summarize.reset_mock()
        await api.submit()
        await api.work()
        api.summarize.assert_not_awaited()

    async def test_metadata_change_is_embedded_again(self, api):
        await api.submit(title="Before")
        await api.work()
        accepted = await api.submit(title="After")
        await api.work()
        [chunk, *_] = await api.chunks(accepted["document"]["id"])
        assert "Title: After" in chunk["content"]

    async def test_two_quick_submissions_share_one_job(self, api):
        first, second = await api.submit(), await api.submit()
        assert first["job_id"] == second["job_id"]
        assert await api.work() == 1

    async def test_failed_embedding_keeps_previous_version(self, api):
        accepted = await api.submit()
        await api.work()
        before = await api.chunks(accepted["document"]["id"])
        await api.submit(text="Replacement. " * 30)
        with patch.object(
            api.vector_store, "aadd_documents", AsyncMock(side_effect=RuntimeError("x"))
        ):
            await api.work()
        assert await api.chunks(accepted["document"]["id"]) == before
        assert (await api.read(accepted["document"]["id"]))["status"] == "indexed"

    async def test_failed_swap_removes_the_new_vectors(self, api):
        accepted = await api.submit()
        await api.work()
        before = await api.chunks(accepted["document"]["id"])
        await api.submit(text="Replacement. " * 30)
        with patch.object(
            IndexingService,
            "_insert_document_chunks",
            AsyncMock(side_effect=RuntimeError("x")),
        ):
            await api.work()
        assert await api.chunks(accepted["document"]["id"]) == before
        assert await api.vector_count(api.prefix + "doc") == len(before)

    async def test_edit_made_while_indexing_survives(self, api):
        accepted = await api.submit(title="First")

        async def edit_midway(**_):
            await api.client.patch(
                f"/documents/{accepted['document']['id']}", json={"tags": ["late"]}
            )
            api.summarize.side_effect = None
            return SummaryWithLanguage(summary="s", language="en")

        api.summarize.side_effect = edit_midway
        assert await api.work() == 2
        assert (await api.read(accepted["document"]["id"]))["tags"] == ["late"]
        [chunk, *_] = await api.chunks(accepted["document"]["id"])
        assert "Tags: late" in chunk["content"]


class TestPatchAndDelete:
    async def test_hide_and_show_without_reindexing(self, api):
        accepted = await api.submit()
        await api.work()
        url = f"/documents/{accepted['document']['id']}"
        for value in (False, True):
            result = (await api.client.patch(url, json={"available": value})).json()
            assert result["job_id"] is None
            assert result["document"]["available"] is value
        assert await api.work() == 0
        assert await api.chunks(accepted["document"]["id"])

    async def test_patch_changes_only_what_is_sent(self, api):
        accepted = await api.submit(title="Keep", tags=["a"])
        await api.work()
        url = f"/documents/{accepted['document']['id']}"
        doc = (await api.client.patch(url, json={"authors": ["New"]})).json()[
            "document"
        ]
        assert (doc["title"], doc["tags"], doc["authors"]) == ("Keep", ["a"], ["New"])

    async def test_delete_removes_everything(self, api):
        accepted = await api.submit()
        await api.work()
        url = f"/documents/{accepted['document']['id']}"
        assert (await api.client.delete(url)).status_code == 202
        await api.work()
        assert (await api.client.get(url)).status_code == 404
        assert await api.vector_count(api.prefix + "doc") == 0
        assert not [p for p in api.settings.UPLOAD_DIR.rglob("*") if p.is_file()]

    async def test_submitting_after_delete_brings_it_back(self, api):
        accepted = await api.submit()
        await api.work()
        await api.client.delete(f"/documents/{accepted['document']['id']}")
        await api.submit()
        await api.work()
        doc = await api.read(accepted["document"]["id"])
        assert (doc["status"], doc["available"]) == ("indexed", True)

    async def test_submission_during_a_running_delete_wins(self, api):
        accepted = await api.submit()
        await api.work()
        await api.client.delete(f"/documents/{accepted['document']['id']}")
        async with api.factory() as session:
            svc = api.service(session)
            job = await svc.claim_next_job()
            assert job.operation == IndexingOperation.DELETE
            await api.submit(text="Submitted again. " * 20)
            await svc.process_job(job)
        await api.work()
        [chunk, *_] = await api.chunks(accepted["document"]["id"])
        assert "Submitted again" in chunk["content"]


class TestQueue:
    async def test_failure_retries_later_then_gives_up(self, api):
        accepted = await api.submit(urls="https://example.invalid/x", text="")
        for attempt in (1, 2, 3):
            await api.work()
            job = await api.job(accepted["job_id"])
            assert job.attempts == attempt
            if attempt < 3:
                assert job.status == IndexingJobStatus.PENDING
                wait = (job.scheduled_at - datetime.now(UTC)).total_seconds()
                assert wait == pytest.approx(5**attempt * 60, abs=30)
                async with api.factory() as session, session.begin():
                    row = await session.get(IndexingQueue, job.id)
                    row.scheduled_at = datetime.now(UTC)
        assert job.status == IndexingJobStatus.FAILED
        assert "example.invalid" in job.error_message
        assert (await api.read(accepted["document"]["id"]))["status"] == "error"

    async def test_one_bad_input_does_not_sink_the_rest(self, api):
        accepted = await api.submit(text=BODY, urls="https://example.invalid/x")
        await api.work()
        doc = await api.read(accepted["document"]["id"])
        assert doc["status"] == "indexed"
        assert doc["failed_inputs"] == ["https://example.invalid/x"]

    async def _strand(self, api, attempts):
        accepted = await api.submit()
        async with api.factory() as session, session.begin():
            job = await session.get(IndexingQueue, accepted["job_id"])
            job.status = IndexingJobStatus.PROCESSING
            job.attempts = attempts
            job.started_at = datetime.now(UTC) - timedelta(days=1)
        return accepted

    async def test_job_lost_to_a_crash_is_reclaimed(self, api):
        accepted = await self._strand(api, attempts=1)
        assert await api.work() == 1
        assert (await api.read(accepted["document"]["id"]))["status"] == "indexed"

    async def test_job_that_keeps_crashing_is_abandoned(self, api):
        accepted = await self._strand(api, attempts=3)
        assert await api.work() == 0
        assert (await api.job(accepted["job_id"])).status == IndexingJobStatus.FAILED

    async def test_one_document_is_never_processed_twice_at_once(self, api):
        await api.submit()
        async with api.factory() as one, api.factory() as two:
            assert await api.service(one).claim_next_job() is not None
            await api.submit(text="Changed. " * 30)
            assert await api.service(two).claim_next_job() is None

    async def test_two_workers_claim_different_documents(self, api):
        await api.submit("a")
        await api.submit("b")
        async with api.factory() as one, api.factory() as two:
            jobs = await asyncio.gather(
                api.service(one).claim_next_job(), api.service(two).claim_next_job()
            )
        assert len({j.source_id for j in jobs if j}) == len([j for j in jobs if j]) > 0


class TestLanguage:
    async def test_declared_language_beats_detection(self, api):
        accepted = await api.submit(language="es")
        await api.work()
        async with api.factory() as session:
            doc = await session.get(DocumentSource, accepted["document"]["id"])
            assert doc.metadata_["content_language"] == "es"

    async def test_keyword_index_ignores_diacritics(self, api):
        """Queries are unaccented, so the indexed text has to be as well."""
        accepted = await api.submit(text="El diseño del señuelo. " * 20, language="es")
        await api.work()
        async with api.factory() as session:
            found = await session.scalar(
                select(DocumentChunk.id)
                .where(
                    DocumentChunk.document_source_id == accepted["document"]["id"],
                    text(
                        "content_tsv @@ websearch_to_tsquery('spanish', unaccent('diseño'))"
                    ),
                )
                .limit(1)
            )
        assert found

    async def test_indexing_works_without_summaries(self, api):
        api.settings.INDEXING_SUMMARIES_ENABLED = False
        accepted = await api.submit()
        await api.work()
        api.summarize.assert_not_awaited()
        [chunk, *_] = await api.chunks(accepted["document"]["id"])
        assert "[Summary:" not in chunk["content"]


class TestKeywordSearch:
    """The keyword channel over documents indexed through the API."""

    async def _search(self, api, query, k=5, lang="en"):
        from rag_api.services.chat import RAGAssistant

        assistant = RAGAssistant(
            chat_model=MagicMock(),
            vector_store=api.vector_store,
            db_session_factory=api.factory,
        )
        found = await assistant._bm25_search(query, k=k, lang=lang)
        return [
            (doc.metadata["document_id"].removeprefix(api.prefix), score)
            for doc, score in found
            if doc.metadata["document_id"].startswith(api.prefix)
        ]

    async def test_term_found_in_a_single_document(self, api):
        await api.submit("only", text="The zyxglorp constant equals four.")
        await api.work()
        [(name, score)] = await self._search(api, "zyxglorp")
        assert name == "only" and score > 0

    async def test_query_without_accents_scores_accented_text(self, api):
        await api.submit("es", text="El ñandúzyx corre.", language="es")
        await api.work()
        [(_, score)] = await self._search(api, "nanduzyx", lang="es")
        assert score > 0

    @pytest.mark.parametrize(
        ("lang", "text", "query"),
        [
            ("en", "Zyx models are running faster.", "run"),
            ("es", "Zyx: las redes aprendieron rápido.", "aprender"),
            ("fr", "Zyx : les modèles sont rapides.", "modèle"),
            ("de", "Zyx: die Modelle sind schnell.", "Modell"),
            ("pt", "Zyx: as redes aprenderam rápido.", "aprender"),
            ("ru", "Зикс: модели обучаются быстро.", "модель"),
            ("pl", "Zyx: sieci uczą się szybko.", "szybko"),
        ],
    )
    async def test_other_forms_of_a_word_are_found(self, api, lang, text, query):
        await api.submit(lang, text=text, language=lang)
        await api.work()
        [(name, score)] = await self._search(api, query, lang=lang)
        assert name == lang and score > 0

    async def test_best_match_survives_the_candidate_cut(self, api):
        api.settings.INDEXING_SUMMARIES_ENABLED = False
        for i in range(12):
            await api.submit(f"weak{i}", text=f"Filler {i} mentions qwxcommon once.")
        await api.submit("best", text="qwxrare qwxcommon qwxrare qwxcommon together.")
        await api.work()
        found = await self._search(api, "qwxcommon qwxrare", k=1)
        assert found[0][0] == "best"


class TestOpenConversation:
    """What a conversation remembers follows the documents as they change."""

    async def _next_prompt(self, api, change) -> str:
        """Ask about a document, change it, ask again without a new search."""
        from langchain_core.messages import AIMessage

        from rag_api.models.chat import RouterOutput
        from rag_api.services.chat import RAGAssistant

        accepted = await api.submit(text="The limit is OLDVALUE.", language="en")
        await api.work()

        router, chat = MagicMock(), MagicMock()
        router.with_structured_output.return_value.ainvoke = AsyncMock(
            side_effect=[
                RouterOutput(
                    decision="retrieve", reasoning="", retrieval_query="OLDVALUE"
                ),
                RouterOutput(decision="sufficient", reasoning=""),
            ]
        )
        chat.ainvoke = AsyncMock(
            side_effect=lambda *a, **k: AIMessage(content="x", id=uuid4().hex)
        )
        assistant = RAGAssistant(
            vector_store=api.vector_store,
            db_session_factory=api.factory,
            chat_model=chat,
            router_model=router,
        )
        config = {"configurable": {"thread_id": uuid4().hex}}
        await assistant.invoke("What is the limit?", config=config)
        assert "OLDVALUE" in str(chat.ainvoke.await_args.args[0])

        await change(accepted["document"])
        await api.work()
        await assistant.invoke("Say that again", config=config)
        return str(chat.ainvoke.await_args.args[0])

    async def test_unchanged_document_stays(self, api):
        assert "OLDVALUE" in await self._next_prompt(api, AsyncMock())

    async def test_replaced_text_is_forgotten(self, api):
        async def update(_):
            await api.submit(text="The limit is NEWVALUE.", language="en")

        assert "OLDVALUE" not in await self._next_prompt(api, update)

    async def test_hidden_document_is_forgotten(self, api):
        async def hide(document):
            response = await api.client.patch(
                f"/documents/{document['id']}", json={"available": False}
            )
            assert response.is_success

        assert "OLDVALUE" not in await self._next_prompt(api, hide)

    async def test_deleted_document_is_forgotten(self, api):
        async def delete(document):
            response = await api.client.delete(f"/documents/{document['id']}")
            assert response.is_success

        assert "OLDVALUE" not in await self._next_prompt(api, delete)


class TestEmbeddingModelChange:
    async def test_switching_model_activates_the_new_one(self, api):
        async with api.factory() as session:
            previous = await session.scalar(
                select(EmbeddingModel).where(EmbeddingModel.is_active)
            )
            name = f"model-{uuid4().hex[:8]}"
            api.settings.AI_SERVICE_EMBEDDING_DEPLOYMENT_NAME = name
            try:
                active = await seed_active_embedding_model(session, api.settings)
                assert active.model_name == name
                again = await seed_active_embedding_model(session, api.settings)
                assert again.id == active.id
            finally:
                active.is_active = False
                await session.flush()
                await session.delete(active)
                if previous:
                    previous.is_active = True
                    previous.deprecated_at = None
                await session.commit()
