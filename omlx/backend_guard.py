# SPDX-License-Identifier: Apache-2.0
"""Single-owner fail-closed guard ensuring 0MLX runs on Quicksilver's MLX runtime.

0MLX ships against Quicksilver's drop-in ``mlx`` Python package backed by
``libquicksilver.dylib`` (``mlx.core.__version__`` containing ``"+quicksilver"``)
for macOS 27.2+ on Apple Silicon. Running on stock Apple MLX silently disables
Quicksilver's Metal/NAX backend; therefore 0MLX fails closed unless Quicksilver's
``mlx`` is active or the user explicitly opts into stock MLX via
``--allow-stock-mlx`` or ``ZEROMLX_ALLOW_STOCK_MLX=1``. A broken or missing
``mlx.core`` import always fails closed even with explicit opt-in.
"""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
import sys
from collections.abc import Mapping

logger = logging.getLogger(__name__)

ALLOW_STOCK_MLX_ENV = "ZEROMLX_ALLOW_STOCK_MLX"
QUICKSILVER_VERSION_MARKER = "+quicksilver"
MIN_MACOS_VERSION = (27, 2)
_TRUTHY_VALUES = frozenset({"1", "true", "yes"})
_AUTO = object()


class QuicksilverBackendRequiredError(RuntimeError):
    """Raised when 0MLX cannot run on the required Quicksilver MLX backend."""


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    parts: list[int] = []
    for seg in raw.strip().split("."):
        if not seg.isdigit():
            break
        parts.append(int(seg))
    return tuple(parts)


def check_macos_version(macos_version: str | None = None) -> None:
    """Fail closed with a clear message on macOS older than ``MIN_MACOS_VERSION``."""
    if macos_version is None:
        if sys.platform != "darwin":
            return
        macos_version = platform.mac_ver()[0]
    if not macos_version:
        return
    parsed = _parse_version_tuple(macos_version)
    if not parsed:
        return
    padded = parsed + (0,) * max(0, len(MIN_MACOS_VERSION) - len(parsed))
    if padded[: len(MIN_MACOS_VERSION)] < MIN_MACOS_VERSION:
        min_str = ".".join(str(x) for x in MIN_MACOS_VERSION)
        raise QuicksilverBackendRequiredError(
            f"0mlx: requires macOS {min_str} or newer (this Mac has macOS {macos_version})."
        )


def probe_mlx_runtime() -> tuple[str, str | None]:
    """Return ``(version, import_error)`` for the active ``mlx.core`` module."""
    try:
        import mlx.core as mx
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"
    ver = getattr(mx, "__version__", "")
    return (str(ver) if ver is not None else ""), None


def detect_mlx_version() -> str:
    """Return the installed ``mlx.core.__version__`` string, or empty string if absent."""
    ver, _ = probe_mlx_runtime()
    return ver


def is_quicksilver_mlx(version: str | None = None) -> bool:
    """True when ``version`` (or the active ``mlx.core.__version__``) is Quicksilver MLX."""
    ver = detect_mlx_version() if version is None else version
    return QUICKSILVER_VERSION_MARKER in ver


def stock_mlx_allowed(
    *,
    allow_stock_mlx: bool = False,
    env: Mapping[str, str] | None = None,
) -> bool:
    """True only when stock Apple MLX was explicitly opted into."""
    if allow_stock_mlx:
        return True
    environ = os.environ if env is None else env
    raw = environ.get(ALLOW_STOCK_MLX_ENV, "")
    return raw.strip().lower() in _TRUTHY_VALUES


def detect_mlx_metal_version() -> str | None:
    """Return the installed stock ``mlx-metal`` distribution version, or None if absent."""
    try:
        return importlib.metadata.version("mlx-metal")
    except importlib.metadata.PackageNotFoundError:
        return None


def require_quicksilver_backend(
    *,
    allow_stock_mlx: bool = False,
    version: str | None = None,
    import_error: str | None = None,
    macos_version: str | None = None,
    mlx_metal_version: str | None | object = _AUTO,
    env: Mapping[str, str] | None = None,
) -> str:
    """Verify macOS version and Quicksilver MLX runtime, or fail closed.

    Returns the detected ``mlx.core.__version__`` string on success.
    Raises ``QuicksilverBackendRequiredError`` when:
    - macOS is older than 27.2 (unless explicitly opted into stock MLX),
    - ``mlx.core`` cannot be imported or has no version (ALWAYS fails closed,
      even when stock MLX opt-in is set, including the import error text),
    - a stock ``mlx-metal`` distribution is installed alongside Quicksilver MLX
      (``+quicksilver``), which leaves stock ``libmlx.dylib`` on disk and shares
      ``mlx/include`` / ``mlx/lib/mlx.metallib`` RECORD entries, or
    - stock MLX is active without explicit opt-in via ``allow_stock_mlx=True``
      or ``ZEROMLX_ALLOW_STOCK_MLX=1``.
    """
    opt_in = stock_mlx_allowed(allow_stock_mlx=allow_stock_mlx, env=env)
    if not opt_in:
        check_macos_version(macos_version=macos_version)

    if version is None:
        ver, err = probe_mlx_runtime()
    else:
        ver, err = version, import_error

    if err is not None or not ver:
        detail = f" ({err})" if err else " (mlx.core has no __version__)"
        raise QuicksilverBackendRequiredError(
            f"0mlx: failed to load mlx.core{detail}; Quicksilver MLX (libquicksilver.dylib, "
            f"mlx with '{QUICKSILVER_VERSION_MARKER}') is required.\n"
            "Reinstall 0MLX via Quickpack (`qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10`) "
            "or Homebrew (`brew upgrade quicksilver-ai/tap/zeromlx`)."
        )

    if is_quicksilver_mlx(ver):
        if mlx_metal_version is _AUTO:
            metal_ver = detect_mlx_metal_version() if version is None else None
        else:
            metal_ver = mlx_metal_version  # type: ignore[assignment]
        if metal_ver:
            raise QuicksilverBackendRequiredError(
                f"0mlx: refusing to start with stock 'mlx-metal' ({metal_ver}) installed alongside "
                f"Quicksilver MLX ({ver}); mixed installs leave stock libmlx.dylib on disk and "
                f"uninstalling mlx-metal deletes shared mlx/include headers and mlx.metallib.\n"
                "Run `pip uninstall -y mlx mlx-metal` and reinstall the Quicksilver MLX wheel, or "
                "reinstall 0MLX via Quickpack (`qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10`) "
                "or Homebrew (`brew upgrade quicksilver-ai/tap/zeromlx`)."
            )
        return ver

    if opt_in:
        logger.warning(
            "Running 0MLX on stock Apple MLX (%s) via explicit opt-in (%s / --allow-stock-mlx); "
            "Quicksilver backend (libquicksilver.dylib) is NOT active.",
            ver,
            ALLOW_STOCK_MLX_ENV,
        )
        return ver

    raise QuicksilverBackendRequiredError(
        f"0mlx: refusing to start with stock MLX ({ver}); Quicksilver MLX (libquicksilver.dylib, "
        f"mlx with '{QUICKSILVER_VERSION_MARKER}') is required.\n"
        "Reinstall 0MLX via Quickpack (`qpk add -g github:quicksilver-ai/omlx//packages/omlx@^0.8.10`) "
        "or Homebrew (`brew upgrade quicksilver-ai/tap/zeromlx`) to get the Quicksilver MLX wheels.\n"
        f"To explicitly run on stock Apple MLX in foreground mode, pass `0mlx serve --allow-stock-mlx` "
        f"or set `{ALLOW_STOCK_MLX_ENV}=1`."
    )
