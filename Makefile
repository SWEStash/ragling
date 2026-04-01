.PHONY: generate-samples seed-eval-db seed-eval-db-clean generate-eval-data generate-multiturn-data run-eval run-eval-multiturn upload-eval-langfuse seed-e2e-db seed-e2e-db-clean run-e2e

generate-samples:
	uv run python tests/samples/generate.py

seed-eval-db:
	uv run python scripts/seed_eval_database.py

seed-eval-db-clean:
	uv run python scripts/seed_eval_database.py --clean

generate-eval-data:
	uv run python scripts/generate_eval_dataset.py

generate-multiturn-data:
	uv run python scripts/generate_multiturn_dataset.py

run-eval:
	uv run pytest -m evaluation -v

run-eval-multiturn:
	uv run pytest tests/evaluation/test_multiturn_metrics.py -m evaluation -v

upload-eval-langfuse:
	uv run python scripts/upload_eval_dataset_to_langfuse.py

seed-e2e-db:
	uv run python scripts/seed_e2e_database.py

seed-e2e-db-clean:
	uv run python scripts/seed_e2e_database.py --clean

run-e2e:
	uv run pytest -m e2e -v
