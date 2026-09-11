.PHONY: run-eval-adversarial generate-samples seed-eval-db seed-eval-db-clean generate-eval-data generate-multiturn-data eval-prepare run-eval run-eval-csv run-eval-langfuse run-eval-csv-langfuse run-eval-cached run-eval-csv-cached upload-eval-langfuse seed-e2e-db seed-e2e-db-clean run-e2e seed-user-content-eval-db seed-user-content-eval-db-clean generate-user-content-eval-data generate-user-content-eval-data-rebuild run-user-content-eval run-user-content-eval-csv run-user-content-eval-langfuse run-user-content-eval-mt run-user-content-eval-mt-csv run-user-content-eval-full reindex-all reindex-all-dry-run reconcile-availability reconcile-availability-apply

generate-samples:
	uv run python tests/samples/generate.py

# Re-index every DocumentSource: clears content_hash and enqueues a fresh
# index job per source. Use after deploying changes that alter embedded
# chunk text or the indexed metadata signal (e.g. migration 0007).
reindex-all:
	uv run python scripts/reindex_all.py

reindex-all-dry-run:
	uv run python scripts/reindex_all.py --dry-run

# Compare CMS `available` against the vector store and hide anything the CMS
# has deactivated. Closes the gap left by a lost indexing webhook, which no
# retrieval-side filter can detect. Safe to run repeatedly.
reconcile-availability:
	uv run python scripts/reconcile_availability.py

reconcile-availability-apply:
	uv run python scripts/reconcile_availability.py --apply

seed-eval-db:
	uv run python scripts/seed_eval_database.py

seed-eval-db-clean:
	uv run python scripts/seed_eval_database.py --clean

generate-eval-data:
	uv run python scripts/generate_eval_dataset.py

generate-multiturn-data:
	uv run python scripts/generate_multiturn_dataset.py

eval-prepare: generate-samples seed-eval-db generate-eval-data generate-multiturn-data

run-eval-adversarial:
	uv run pytest tests/evaluation/test_adversarial_routing.py -m evaluation -v -p no:randomly

run-eval:
	uv run pytest -m evaluation -v --log-cli-level=INFO

run-eval-csv:
	EVAL_EXPORT_CSV=1 uv run pytest -m evaluation -v --log-cli-level=INFO

run-eval-langfuse:
	EVAL_LANGFUSE=1 uv run pytest -m evaluation -v --log-cli-level=INFO

run-eval-csv-langfuse:
	EVAL_EXPORT_CSV=1 EVAL_LANGFUSE=1 uv run pytest -m evaluation -v --log-cli-level=INFO

run-eval-cached:
	EVAL_USE_CACHE=1 uv run pytest -m evaluation -v --log-cli-level=INFO

upload-eval-langfuse:
	uv run python scripts/upload_eval_dataset_to_langfuse.py

seed-e2e-db:
	uv run python scripts/seed_e2e_database.py

seed-e2e-db-clean:
	uv run python scripts/seed_e2e_database.py --clean

run-e2e:
	uv run pytest -m e2e -v

# User content eval - your own documents (requires tests/fixtures/user_content/*.pdf)
seed-user-content-eval-db:
	uv run python scripts/seed_user_content_eval.py

seed-user-content-eval-db-clean:
	uv run python scripts/seed_user_content_eval.py --clean

generate-user-content-eval-data:
	uv run python scripts/generate_user_content_dataset.py

generate-user-content-eval-data-rebuild:
	uv run python scripts/generate_user_content_dataset.py --rebuild-kg

run-user-content-eval:
	EVAL_DATASET_FILE=eval_dataset_user_content.json \
	EVAL_CACHE_FILE=user_content_responses.json \
	EVAL_MT_DATASET_FILE=eval_dataset_user_content_mt.json \
	EVAL_MT_CACHE_FILE=mt_responses_user_content.json \
	uv run pytest -m evaluation -v --log-cli-level=INFO

run-user-content-eval-csv:
	EVAL_DATASET_FILE=eval_dataset_user_content.json \
	EVAL_CACHE_FILE=user_content_responses.json \
	EVAL_MT_DATASET_FILE=eval_dataset_user_content_mt.json \
	EVAL_MT_CACHE_FILE=mt_responses_user_content.json \
	EVAL_EXPORT_CSV=1 \
	uv run pytest -m evaluation -v --log-cli-level=INFO

run-user-content-eval-langfuse:
	EVAL_DATASET_FILE=eval_dataset_user_content.json \
	EVAL_CACHE_FILE=user_content_responses.json \
	EVAL_MT_DATASET_FILE=eval_dataset_user_content_mt.json \
	EVAL_MT_CACHE_FILE=mt_responses_user_content.json \
	EVAL_LANGFUSE=1 \
	uv run pytest -m evaluation -v --log-cli-level=INFO

run-user-content-eval-csv-langfuse:
	EVAL_DATASET_FILE=eval_dataset_user_content.json \
	EVAL_CACHE_FILE=user_content_responses.json \
	EVAL_MT_DATASET_FILE=eval_dataset_user_content_mt.json \
	EVAL_MT_CACHE_FILE=mt_responses_user_content.json \
	EVAL_EXPORT_CSV=1 \
	EVAL_LANGFUSE=1 \
	uv run pytest -m evaluation -v --log-cli-level=INFO