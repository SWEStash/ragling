"""Write docs/api.md from the API's own OpenAPI description.

    uv run python scripts/generate_api_docs.py

A unit test fails when the page no longer matches the code.
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

PAGE = REPO_ROOT / "docs" / "api.md"
CONTENT, USER = "Content", "User"
# Tag: (heading, who may call, introduction)
SECTIONS = {
    "documents": ("Documents", CONTENT, "[Managing documents](documents.md)"),
    "indexing": ("Indexing queue", CONTENT, "[Managing documents](documents.md)"),
    "responses": ("Answers", USER, "[Asking questions](asking.md)"),
    "conversations": ("Conversations", USER, "[Asking questions](asking.md)"),
    "memory": ("Memories", USER, "[Asking questions](asking.md)"),
    "feedback": ("Ratings", USER, "[Asking questions](asking.md)"),
    "config": ("Assistant", None, ""),
}
CREDENTIALS = {
    CONTENT: "Needs an [API key, or a token with permission]"
    "(authentication.md#managing-content).",
    USER: "Needs a [user's token, or the service key](authentication.md).",
    None: "Needs no credentials.",
}
HEADER = """# API

Every endpoint and field. To learn how to use them, start with [managing documents](documents.md)
and [asking questions](asking.md). A running service with `ENV=development` also lets you try them
at `/docs`, and describes them for tools at `/openapi.json`.

Addresses are written as they have to be called: some end in `/`. Requests and answers are JSON,
except when adding a document. Fields in **bold** are required.

This page is generated from the code by `scripts/generate_api_docs.py`.
"""


def _type(schema: dict) -> str:
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        return f"[{_title(name)}](#{_title(name).lower()})"
    options = schema.get("anyOf") or schema.get("oneOf")
    if options:
        return " or ".join(dict.fromkeys(_type(o) for o in options))
    if "enum" in schema:
        return " or ".join(f"`{v}`" for v in schema["enum"])
    if "const" in schema:
        return f"`{schema['const']}`"
    kind = schema.get("type", "any")
    if kind == "array":
        return f"list of {_type(schema.get('items', {}))}"
    if schema.get("contentMediaType") or schema.get("format") == "binary":
        return "file"
    return {"date-time": "date and time", "date": "date", "uuid": "UUID"}.get(
        schema.get("format"),
        {"string": "text", "boolean": "true/false"}.get(kind, kind),
    )


def _title(name: str) -> str:
    # Generic models get names such as ListResponse_ConversationObject_
    if name.startswith("ListResponse_Annotated"):
        return "ListResponse-ConversationItem"
    return name.strip("_").replace("_", "-")


def _limits(schema: dict) -> str:
    notes = []
    for part in [schema, *schema.get("anyOf", [])]:
        if "maxLength" in part:
            notes.append(f"up to {part['maxLength']:,} characters")
        if "maxItems" in part:
            notes.append(f"up to {part['maxItems']}")
        if "maximum" in part:
            notes.append(f"up to {part['maximum']}")
    default = schema.get("default")
    if default not in (None, "", []) and "const" not in schema:
        shown = default if isinstance(default, str) else str(default).lower()
        notes.append(f"`{shown}` by default")
    text = "; ".join(dict.fromkeys(notes))
    return text[:1].upper() + text[1:]


def _row(name: str, schema: dict, required: bool, description: str = "") -> str:
    name = f"**`{name}`**" if required else f"`{name}`"
    description = description or schema.get("description", "")
    notes = [n.rstrip(".") for n in (description, _limits(schema)) if n]
    notes = ". ".join(notes)
    return f"| {name} | {_type(schema)} | {notes} |"


def _fields(schema: dict) -> list[str]:
    required = schema.get("required", [])
    rows = [_row(n, s, n in required) for n, s in schema.get("properties", {}).items()]
    return ["| Field | Type | Notes |", "|---|---|---|", *rows]


def _used(schema, schemas: dict, found: dict) -> None:
    """Collect the named schemas *schema* refers to, in order of appearance."""
    if isinstance(schema, list):
        for item in schema:
            _used(item, schemas, found)
    if not isinstance(schema, dict):
        return
    if "$ref" in schema:
        name = schema["$ref"].rsplit("/", 1)[-1]
        if name not in found:
            found[name] = schemas[name]
            _used(schemas[name], schemas, found)
    for key, value in schema.items():
        if key != "$ref":
            _used(value, schemas, found)


def _operation(method: str, path: str, op: dict, schemas: dict) -> list[str]:
    lines = [f"### `{method.upper()} {path}`", ""]
    if text := op.get("description"):
        # Docstrings are wrapped; one paragraph is enough here.
        lines += [re.sub(r"\s+", " ", text).strip(), ""]
    if params := op.get("parameters"):
        lines += ["| Parameter | Type | Notes |", "|---|---|---|"]
        lines += [
            _row(p["name"], p["schema"], p.get("required", False)) for p in params
        ]
        lines += [""]
    content = op.get("requestBody", {}).get("content", {})
    if "multipart/form-data" in content:
        name = content["multipart/form-data"]["schema"]["$ref"].rsplit("/", 1)[-1]
        lines += ["Send a form (`multipart/form-data`):", "", *_fields(schemas[name])]
        lines += [""]
    elif "application/json" in content:
        lines += [f"Send: {_type(content['application/json']['schema'])}", ""]
    code, answer = next(
        (c, r) for c, r in sorted(op["responses"].items()) if c.startswith("2")
    )
    schema = answer.get("content", {}).get("application/json", {}).get("schema")
    if path.endswith("/stream"):
        lines += [f"Answers `{code}` with [events](asking.md#stream-the-answer).", ""]
    elif schema and (schema.keys() & {"$ref", "items"}):
        lines += [f"Answers `{code}` with: {_type(schema)}", ""]
    else:
        lines += [f"Answers `{code}`.", ""]
    return lines


def _with_plain_enums(value, schemas: dict):
    """Put the values of an enum where it is used, instead of a link to it."""
    if isinstance(value, list):
        return [_with_plain_enums(item, schemas) for item in value]
    if not isinstance(value, dict):
        return value
    target = schemas.get(str(value.get("$ref", "")).rsplit("/", 1)[-1], {})
    if "enum" in target:
        return {"enum": target["enum"]}
    return {key: _with_plain_enums(item, schemas) for key, item in value.items()}


def render(spec: dict) -> str:
    spec = _with_plain_enums(spec, spec["components"]["schemas"])
    schemas = spec["components"]["schemas"]
    lines, used = [HEADER], {}
    by_tag: dict[str, list] = {tag: [] for tag in SECTIONS}
    for path, methods in spec["paths"].items():
        for method, op in methods.items():
            if tags := op.get("tags"):
                by_tag[tags[-1]].append((method, path, op))
    for tag, operations in by_tag.items():
        heading, caller, guide = SECTIONS[tag]
        intro = CREDENTIALS[caller] + (f" Guide: {guide}." if guide else "")
        lines += [f"## {heading}", "", intro, ""]
        for method, path, op in operations:
            lines += _operation(method, path, op, schemas)
            _used(
                [
                    op.get("requestBody", {})
                    .get("content", {})
                    .get("application/json"),
                    [r for c, r in op["responses"].items() if c.startswith("2")],
                ],
                schemas,
                used,
            )
    lines += ["## Data types", ""]
    for name in sorted(used):
        lines += [f"### {_title(name)}", ""]
        if text := used[name].get("description"):
            lines += [re.sub(r"\s+", " ", text), ""]
        lines += [*_fields(used[name]), ""]
    return "\n".join(lines).rstrip() + "\n"


if __name__ == "__main__":
    from rag_api.main import app

    PAGE.write_text(render(app.openapi()), "utf-8")
    print(f"Wrote {PAGE.relative_to(REPO_ROOT)}")
