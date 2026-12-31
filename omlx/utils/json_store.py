# SPDX-License-Identifier: Apache-2.0
"""Locked, atomic edits of a JSON file that several processes share."""

from __future__ import annotations

import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


def read_json_object(path: Path) -> dict[str, Any]:
    """Return the JSON object in ``path``, or {} when the file does not exist.

    Raises ValueError when the content is not a JSON object.
    """
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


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
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path):
        data = read_json_object(path)
        before = json.dumps(data, indent=2)
        yield data
        after = json.dumps(data, indent=2)
        if after != before:
            _replace(path, after)


def _replace(path: Path, text: str) -> None:
    descriptor, name = tempfile.mkstemp(
        dir=path.parent, prefix=f"{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            output.write(text)
            output.flush()
            os.fsync(output.fileno())
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise
