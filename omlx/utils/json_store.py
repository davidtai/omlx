# SPDX-License-Identifier: Apache-2.0
"""Locked, atomic edits of JSON files that several processes share."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


def read_json_object(path: Path) -> dict[str, Any]:
    """Return the JSON object in ``path``, or {} when the file does not exist.

    Raises ValueError when the content is not a JSON object.
    """
    return _parse(path, _read_bytes(path))


def _read_bytes(path: Path) -> bytes | None:
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _parse(path: Path, content: bytes | None) -> dict[str, Any]:
    if content is None:
        return {}
    try:
        data = json.loads(content.decode("utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


def corrupt_backup_path(path: Path) -> Path:
    """Return the name under which a corrupt ``path`` is kept."""
    return path.with_name(
        f"{path.name}.corrupt-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Hold the lock of ``path`` against other threads and processes."""
    descriptor = os.open(
        path.with_name(f"{path.name}.lock"), os.O_RDWR | os.O_CREAT, 0o600
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


@contextmanager
def edit_json(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the object in ``path`` and save the changes made to it.

    A file that cannot be read is never replaced.
    """
    with edit_json_files([path]) as (data,):
        yield data


@contextmanager
def edit_json_files(
    paths: Sequence[Path], *, ensure_ascii: bool = True, keep_corrupt: bool = False
) -> Iterator[list[dict[str, Any]]]:
    """Yield the objects in ``paths`` and save the changes to all of them or none.

    A file that cannot be read is never replaced. With ``keep_corrupt``, a file
    that is not a JSON object yields {}, and a copy of it is kept when it is
    replaced.
    """

    def dump(data: dict[str, Any]) -> bytes:
        return json.dumps(data, indent=2, ensure_ascii=ensure_ascii).encode("utf-8")

    with ExitStack() as locks:
        for path in sorted(paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            locks.enter_context(file_lock(path))
        originals = [_read_bytes(path) for path in paths]
        documents = []
        corrupt = set()
        for path, original in zip(paths, originals):
            try:
                documents.append(_parse(path, original))
            except ValueError:
                if not keep_corrupt:
                    raise
                documents.append({})
                corrupt.add(path)
        before = [dump(data) for data in documents]
        yield documents
        after = [dump(data) for data in documents]
        replaced = []
        try:
            for path, original, old, new in zip(paths, originals, before, after):
                if new == old:
                    continue
                if path in corrupt:
                    backup = corrupt_backup_path(path)
                    replace_file(backup, original)
                    logger.error("%s was corrupt; kept a copy in %s", path, backup)
                replace_file(path, new)
                replaced.append((path, original))
        except BaseException:
            for path, original in replaced:
                if original is None:
                    path.unlink()
                else:
                    replace_file(path, original)
            raise


def replace_file(path: Path, content: bytes) -> None:
    """Replace ``path`` in one step, so a failed write keeps the old file."""
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "wb") as output:
            output.write(content)
            output.flush()
            os.fsync(output.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
