# Contributing

Bug reports, reports on how a provider or language works for you, and pull requests are all
welcome. For a large change, open an issue first.

```bash
make setup
make lint
make test-unit
make test-integration   # needs PostgreSQL, see docs/testing.md
```

- A bug fix needs a test that fails without it.
- Code and comments are in English. Conventional commit messages (`fix:`, `feat:`, `docs:`).
- Changes to prompts or retrieval should come with scores from before and after
  (`docs/evaluation.md`).
- Run `make lint` before pushing.
- Do not commit real documents, conversations or keys. Test data must be written for this
  project or be under a license compatible with MIT.
- A new dependency must have a license compatible with MIT and a good reason to exist.

Contributions are released under the [MIT license](LICENSE).
