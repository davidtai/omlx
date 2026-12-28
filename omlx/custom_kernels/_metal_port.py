# SPDX-License-Identifier: Apache-2.0
"""Run native kernel sources through ``mx.fast.metal_kernel``.

Runtimes that implement only the mlx-c ABI cannot load the native extensions,
whose host code drives MLX's internal Metal encoder. ``mx.fast.metal_kernel``
writes the ``[[kernel]]`` signature itself, so a port keeps the native kernel's
body unchanged as ``source`` (Metal declares ``threadgroup`` arrays only in a
kernel function, so the body cannot move into a callable helper) and the rest
of its file as ``header``. Function constants become template arguments of
the same name.
"""

from __future__ import annotations

import functools
import logging
import re
from pathlib import Path
from typing import Optional

import mlx.core as mx

logger = logging.getLogger(__name__)

_KERNEL_RE = re.compile(r"(?:\[\[kernel\b[^\]]*\]\]|\bkernel)\s+void\s+(\w+)\s*\(")
_TEMPLATE_RE = re.compile(r"template\s*<[^;{}]*>\s*")
_FUNCTION_CONSTANT_RE = re.compile(
    r"^[ \t]*constant\s+\w+\s+\w+\s*\[\[function_constant\(\d+\)\]\];[ \t]*\n",
    re.MULTILINE,
)
_INSTANTIATE_DEF_RE = re.compile(
    r"^[ \t]*#define[ \t]+instantiate_\w+(?:[^\n]*\\\n)*[^\n]*\n?",
    re.MULTILINE,
)
_INSTANTIATE_CALL_RE = re.compile(
    r"^[ \t]*instantiate_\w+\s*\([^;]*\);\s*\n?",
    re.MULTILINE,
)
_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$')

_MLX_UTILS_HEADERS = (
    "mlx/backend/metal/kernels/utils.h",
    "mlx/backend/metal/kernels/bf16.h",
    "mlx/backend/metal/kernels/bf16_math.h",
    "mlx/backend/metal/kernels/complex.h",
    "mlx/backend/metal/kernels/defines.h",
    "mlx/backend/metal/kernels/logging.h",
)

_proven: set[tuple] = set()
_failed: set[tuple] = set()


def read_mlx_headers(
    paths: tuple[str, ...], *, strip_kernels: bool = False
) -> Optional[str]:
    """Flatten mlx kernel headers from the installed package.

    ``mx.fast.metal_kernel`` already prepends mlx's ``utils.h`` preamble, so
    it (and what it includes) is skipped; quoted mlx includes are inlined
    once and ``#pragma once`` dropped, system includes are kept.
    """
    root = Path(mx.__file__).parent / "include"
    if not root.is_dir():
        return None
    seen = {root / p for p in _MLX_UTILS_HEADERS}

    def expand(rel: str) -> str:
        path = root / rel
        if path in seen:
            return ""
        seen.add(path)
        text = path.read_text()
        if strip_kernels:
            text = _strip_kernels_and_instantiations(text)
        lines = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith('#include "mlx/') and stripped.endswith('"'):
                lines.append(expand(stripped[len('#include "') : -1]))
            elif stripped != "#pragma once":
                lines.append(line)
        return "\n".join(lines)

    try:
        return "\n".join(expand(p) for p in paths) + "\n"
    except OSError:
        return None


def _closing(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    i = start
    while i < len(text):
        if text.startswith("//", i):
            i = text.index("\n", i)
            continue
        if text.startswith("/*", i):
            i = text.index("*/", i) + 2
            continue
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    raise ValueError(f"unbalanced {open_ch!r} at offset {start}")


def _kernel_spans(text: str):
    pos = 0
    for match in _KERNEL_RE.finditer(text):
        start = text.rfind("\n", 0, match.start()) + 1
        template = text.rfind("template", pos, start)
        if template >= 0 and _TEMPLATE_RE.fullmatch(text, template, start):
            start = template
        params_close = _closing(text, match.end() - 1, "(", ")")
        body_open = text.index("{", params_close)
        body_close = _closing(text, body_open, "{", "}")
        pos = body_close + 1
        yield match.group(1), start, body_open, body_close


@functools.cache
def _csrc_text(package_dir: Path, filename: str) -> str:
    return (package_dir / "csrc" / filename).read_text()


@functools.cache
def kernel_body(package_dir: Path, filename: str, kernel: str) -> Optional[str]:
    """Body of the native ``[[kernel]]`` ``kernel``, or None without that source."""
    try:
        text = _csrc_text(package_dir, filename)
    except OSError:
        return None
    for name, _, body_open, body_close in _kernel_spans(text):
        if name == kernel:
            return text[body_open + 1 : body_close]
    return None


def _strip_kernels_and_instantiations(text: str) -> str:
    kept, pos = [], 0
    for _, start, _, body_close in _kernel_spans(text):
        kept.append(text[pos:start])
        pos = body_close + 1
    kept.append(text[pos:])
    stripped = _FUNCTION_CONSTANT_RE.sub("", "".join(kept))
    stripped = _INSTANTIATE_DEF_RE.sub("", stripped)
    return _INSTANTIATE_CALL_RE.sub("", stripped)


@functools.cache
def kernel_header(package_dir: Path, filename: str) -> Optional[str]:
    """``filename`` without its kernels and function constants, includes inlined.

    Local headers are inlined in place and mlx headers flattened from the
    installed package ahead of them. None when a source is missing.
    """
    mlx_includes: list[str] = []
    seen: set[str] = set()

    def expand(name: str) -> str:
        if name in seen:
            return ""
        seen.add(name)
        text = _strip_kernels_and_instantiations(_csrc_text(package_dir, name))
        lines = []
        for line in text.splitlines():
            include = _INCLUDE_RE.match(line)
            if include is None:
                if line.strip() != "#pragma once":
                    lines.append(line)
            elif include.group(1).startswith("mlx/"):
                mlx_includes.append(include.group(1))
            else:
                lines.append(expand(include.group(1)))
        return "\n".join(lines)

    try:
        header = expand(filename)
    except OSError:
        return None
    if not mlx_includes:
        return header + "\n"
    mlx_src = read_mlx_headers(tuple(mlx_includes))
    if mlx_src is None:
        return None
    return mlx_src + "\n" + header + "\n"


def sources_present(
    package_dir: Path, filename: str, kernels: tuple[str, ...], header: bool = True
) -> bool:
    """True when Metal is up and the ported kernels' sources load."""
    if not mx.metal.is_available():
        return False
    if header and kernel_header(package_dir, filename) is None:
        return False
    return all(kernel_body(package_dir, filename, k) is not None for k in kernels)


def failed(key: tuple) -> bool:
    return key in _failed


def prove(key: tuple, outputs) -> bool:
    """Evaluate the first launch of each kernel variant.

    A lazy kernel's compile or pipeline error surfaces only at evaluation,
    after the caller can no longer fall back. False marks the variant failed.
    """
    if key in _proven:
        return True
    try:
        mx.eval(outputs)
    except Exception:
        logger.warning(
            "metal_kernel port %s failed; using the fallback", key, exc_info=True
        )
        _failed.add(key)
        return False
    _proven.add(key)
    return True
