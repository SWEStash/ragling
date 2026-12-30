# Ragling documentation

Ragling is a self-hosted service that answers questions about your own documents and cites its
sources. It is an API: you connect it to your website, app or chat bot.

**New here?** Do the [tutorial](getting-started.md). It takes about 10 minutes.

## User guide

For people who install it, load documents and connect it to something.

- [Getting started](getting-started.md): from nothing to your first cited answer
- [How it works](how-it-works.md): the ideas and words the rest of the guide uses, and its limits
- [Installing and running](operations.md): production, backups, upgrades, prompts and troubleshooting
- [Managing documents](documents.md): adding, updating, hiding and removing content
- [Asking questions](asking.md): answers, sources, streaming, conversations and ratings
- [Authentication](authentication.md): how your users and scripts identify themselves
- [AI providers](providers.md): choosing, mixing and running models locally
- [Data and privacy](privacy.md): what is stored, what is sent out and how to delete it

## Reference

- [Settings](configuration.md): every environment variable and its default
- [API](api.md): every endpoint and field

## Developer guide

For people who change the code.

- [Working on Ragling](developers/README.md): setup, map of the code, common changes and tests
- [Architecture](developers/architecture.md): how a question becomes an answer
- [Indexing](developers/indexing.md): how a document becomes searchable
- [Extending](developers/extending.md): providers, login methods, languages, file types
- [Security](developers/security.md): how each protection works and what it does not cover
- [Evaluation](developers/evaluation.md): measuring answers, also on your own documents
- [Results](developers/results.md): how good the answers are and what they cost, by model
- [Decisions](developers/decisions.md): why it works this way, with the measurements behind each choice

What changed in each version is in the [changelog](../CHANGELOG.md).
