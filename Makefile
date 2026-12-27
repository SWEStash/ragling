.PHONY: help setup dev test test-unit test-integration lint generate-samples \
	reindex-all reindex-all-dry-run seed-e2e-db run-e2e seed-eval-db \
	generate-eval-data generate-multiturn-data check-eval-data run-eval run-eval-csv \
	run-eval-cached run-eval-langfuse run-eval-adversarial measure-cost upload-eval-langfuse \
	check-benchmark seed-benchmark run-benchmark-search run-benchmark-answers \
	seed-own-eval-db generate-own-eval-data run-own-eval \
	docs docs-serve api-docs

help: ## Show this list
	@grep -hE '^[a-z0-9-]+:.*##' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-26s %s\n", $$1, $$2}'

setup: ## Install dependencies
	uv sync --group dev

dev: ## Run the API with auto-reload
	uv run uvicorn rag_api.main:app --reload --port 8000

lint: ## Check style and common errors
	uv run ruff check .
	uv run ruff format --check .

test-unit: ## Tests that need nothing running
	uv run pytest -m unit --no-cov

test-integration: ## Tests that need PostgreSQL with pgvector
	uv run pytest -m integration --no-cov

test: test-unit test-integration ## Both of the above

docs: ## Check the documentation and build its website in site/
	uv run python scripts/build_docs.py

docs-serve: docs ## The same, and show it at http://localhost:8001
	python3 -m http.server 8001 --bind 127.0.0.1 --directory site

api-docs: ## Write docs/api.md again after changing an endpoint
	uv run python scripts/generate_api_docs.py

generate-samples: ## Rebuild the sample documents from tests/samples/content
	uv run python tests/samples/generate.py

reindex-all: ## Queue every document again, e.g. after changing the embedding model
	uv run python scripts/reindex_all.py

reindex-all-dry-run: ## Count what reindex-all would queue
	uv run python scripts/reindex_all.py --dry-run

# --- Everything below calls the configured AI provider and costs money ---

seed-e2e-db: ## Index the samples for the end-to-end tests
	uv run python scripts/seed_database.py e2e --clean

run-e2e: ## End-to-end tests
	uv run pytest -m e2e -v --no-cov

seed-eval-db: ## Index the samples for evaluation
	uv run python scripts/seed_database.py eval --clean

generate-eval-data: ## Write single-turn questions with Ragas
	uv run python scripts/generate_eval_dataset.py

generate-multiturn-data: ## Write multi-turn conversations
	uv run python scripts/generate_multiturn_dataset.py

check-eval-data: ## Check that the evaluation questions match the samples (free)
	uv run python scripts/check_eval_datasets.py

run-eval: ## Score answers against the evaluation datasets
	uv run pytest -m evaluation -v --no-cov --log-cli-level=INFO

run-eval-csv: ## Same, and write the scores to reports/
	EVAL_EXPORT_CSV=1 $(MAKE) run-eval

run-eval-cached: ## Same, reusing the answers of the previous run
	EVAL_USE_CACHE=1 $(MAKE) run-eval

run-eval-langfuse: ## Same, and send the scores to Langfuse
	EVAL_LANGFUSE=1 $(MAKE) run-eval

run-eval-adversarial: ## Only the prompt-injection and refusal cases
	uv run pytest tests/evaluation/test_adversarial_routing.py -m evaluation -v --no-cov

check-benchmark: ## Check that the benchmark quotes match its documents (free)
	uv run python scripts/check_benchmark.py

seed-benchmark: ## Index the benchmark documents
	uv run python scripts/seed_database.py benchmark --clean

run-benchmark-search: ## Is the evidence found, and with how many tokens?
	uv run python scripts/benchmark_retrieval.py $(ARGS)

run-benchmark-answers: ## Answer and grade the benchmark: ARGS="--out reports/answers.json"
	uv run python scripts/benchmark_answers.py $(ARGS)

measure-cost: ## Tokens and cost by step: ARGS="--general 0.15 0.60"
	uv run python scripts/measure_cost.py $(ARGS)

upload-eval-langfuse: ## Upload the questions to Langfuse for review
	uv run python scripts/upload_eval_dataset_to_langfuse.py

# Evaluate on your own documents: make seed-own-eval-db FILES=~/my-documents
seed-own-eval-db: ## Index your own folder: FILES=path
	uv run python scripts/seed_database.py own --clean --files $(FILES)

generate-own-eval-data: ## Write questions about your own documents
	uv run python scripts/generate_eval_dataset.py --target own --language $(or $(LANGUAGE),english)

run-own-eval: ## Score answers about your own documents
	EVAL_MANIFEST_FILE=own_db_manifest.json EVAL_DATASET_FILE=eval_dataset_own.json \
	EVAL_CACHE_FILE=own_responses.json \
	uv run pytest tests/evaluation/test_ragas_metrics.py -m evaluation -v --no-cov --log-cli-level=INFO
