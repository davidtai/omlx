# SPDX-License-Identifier: Apache-2.0
"""Prefill chunks compute the logits of their last position only.

The scheduler discards a chunk's logits and evaluates only the cache. A lazy
mlx never runs the vocabulary projection then, but an eager one runs it for
every token of the chunk. ``skip_lm_head`` covers the few models that accept
it; this covers every model whose projection is an ``lm_head`` module or the
tied embedding's ``as_linear``.
"""

from contextlib import contextmanager
from functools import lru_cache


@lru_cache(maxsize=None)
def _last_position(cls, method):
    def project(self, x, *args, **kwargs):
        return getattr(cls, method)(self, x[..., -1:, :], *args, **kwargs)

    return type(cls.__name__, (cls,), {method: project})


@contextmanager
def last_logits_only(model):
    """Hold for one cache-only forward of ``model``, on the thread that runs it."""
    lm = getattr(model, "_language_model", model)
    embed = getattr(getattr(lm, "model", None), "embed_tokens", None)
    swapped = []
    try:
        for module, method in ((getattr(lm, "lm_head", None), "__call__"), (embed, "as_linear")):
            cls = type(module)
            if module is not None and hasattr(cls, method):
                module.__class__ = _last_position(cls, method)
                swapped.append((module, cls))
        yield
    finally:
        for module, cls in swapped:
            module.__class__ = cls
