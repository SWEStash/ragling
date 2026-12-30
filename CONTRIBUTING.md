# Contributing

Bug reports, reports on how a provider or language works for you, and pull requests are all
welcome. For a large change, open an issue first.

[Working on Ragling](docs/developers/README.md) has the setup and a map of the code. In short:

```bash
make setup
make lint
make test-unit
make test-integration   # needs PostgreSQL, see docs/developers/README.md#tests
```

- A bug fix needs a test that fails without it.
- Code and comments are in English. Conventional commit messages (`fix:`, `feat:`, `docs:`).
- Diagrams are written in Mermaid, which GitHub and the website both draw, or in C4-PlantUML.
  Plain text is only for very simple ones, such as a folder tree.
- Changes to prompts or retrieval should come with scores from before and after
  ([how](docs/developers/evaluation.md)).
- Run `make lint` before pushing, and `make docs` if you changed the documentation.
- The titles of `fix:`, `feat:` and `perf:` commits become the changelog, so write them for the
  people who use Ragling. Add `!` if they have to do something when they upgrade.
- Do not commit real documents, conversations or keys. Test data must be written for this
  project or be under a license compatible with MIT.
- A new dependency must have a license compatible with MIT and a good reason to exist.

Contributions are released under the [MIT license](LICENSE).
