# SPDX-License-Identifier: Apache-2.0
"""Single-owner fail-closed guard ensuring 0MLX runs on Quicksilver's MLX runtime.

0MLX ships against Quicksilver's drop-in ``mlx`` Python package backed by
``libquicksilver.dylib`` (``mlx.core.__version__`` containing ``"+quicksilver"``).
Running on stock Apple MLX silently disables Quicksilver's Metal/NAX backend;
therefore 0MLX fails closed unless Quicksilver's ``mlx`` is active or the user
explicitly opts into stock MLX via ``--allow-stock-mlx`` or
``ZEROMLX_ALLOW_STOCK_MLX=1``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping

logger = logging.getLogger(__name__)

ALLOW_STOCK_MLX_ENV = "ZEROMLX_ALLOW_STOCK_MLX"
QUICKSILVER_VERSION_MARKER = "+quicksilver"
_TRUTHY_VALUES = frozenset({"1", "true", "yes"})


class QuicksilverBackendRequiredError(RuntimeError):
    """Raised when 0MLX is launched on stock MLX without explicit opt-in."""


def detect_mlx_version() -> str:
    """Return the installed ``mlx.core.__version__`` string, or empty string if absent."""
    try:
        import mlx.core as mx
    except Exception:
        return ""
    ver = getattr(mx, "__version__", "")
    return str(ver) if ver is not None else ""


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


def require_quicksilver_backend(
    *,
    allow_stock_mlx: bool = False,
    version: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Verify the active MLX runtime is Quicksilver (``+quicksilver``) or fail closed.

    Returns the detected ``mlx.core.__version__`` string on success.
    Raises ``QuicksilverBackendRequiredError`` on stock or missing MLX unless
    explicitly opted in via ``allow_stock_mlx=True`` or ``ZEROMLX_ALLOW_STOCK_MLX=1``.
    """
    ver = detect_mlx_version() if version is None else version
    if is_quicksilver_mlx(ver):
        return ver

    if stock_mlx_allowed(allow_stock_mlx=allow_stock_mlx, env=env):
        logger.warning(
            "Running 0MLX on stock Apple MLX (%s) via explicit opt-in (%s / --allow-stock-mlx); "
            "Quicksilver backend (libquicksilver.dylib) is NOT active.",
            ver or "unknown",
            ALLOW_STOCK_MLX_ENV,
        )
        return ver

    found = f"stock MLX ({ver})" if ver else "no mlx.core runtime"
    raise QuicksilverBackendRequiredError(
        f"0mlx: refusing to start with {found}; Quicksilver MLX (libquicksilver.dylib, "
        f"mlx with '{QUICKSILVER_VERSION_MARKER}') is required.\n"
        "Reinstall 0MLX via Quickpack (`qpk install -g github:quicksilver-ai/omlx//packages/omlx`) "
        "or Homebrew (`brew upgrade quicksilver-ai/tap/zeromlx`) to get the Quicksilver MLX wheels.\n"
        f"To explicitly run on stock Apple MLX, pass `--allow-stock-mlx` or set `{ALLOW_STOCK_MLX_ENV}=1`."
    )
