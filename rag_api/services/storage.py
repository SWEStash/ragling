"""Local storage for uploaded content.

Files live at <root>/<document id>/<random name><extension>. Client file names
are never used in a path.
"""

import shutil
from collections.abc import Iterable
from pathlib import Path
from typing import BinaryIO
from uuid import UUID, uuid4

_COPY_BUFFER = 1024 * 1024


class UploadTooLarge(ValueError):
    pass


class UploadStore:
    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    def save(
        self, document_id: UUID, stream: BinaryIO, suffix: str, max_bytes: int
    ) -> tuple[str, int]:
        """Copy *stream* to disk. Returns (path relative to the root, size)."""
        folder = self.root / str(document_id)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{uuid4().hex}{suffix}"
        size = 0
        try:
            with target.open("wb") as out:
                while block := stream.read(_COPY_BUFFER):
                    size += len(block)
                    if size > max_bytes:
                        raise UploadTooLarge(f"Upload exceeds {max_bytes} bytes")
                    out.write(block)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return str(target.relative_to(self.root)), size

    def resolve(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Stored path escapes the upload directory")
        return path

    def prune(self, document_id: UUID, keep: Iterable[str]) -> None:
        """Delete a document's files except those in *keep*."""
        folder = self.root / str(document_id)
        kept = {self.resolve(path) for path in keep}
        if not kept:
            shutil.rmtree(folder, ignore_errors=True)
            return
        for path in folder.glob("*"):
            if path not in kept:
                path.unlink(missing_ok=True)
