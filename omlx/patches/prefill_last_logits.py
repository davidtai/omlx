# SPDX-License-Identifier: Apache-2.0
"""Skip unread post-cache work on prompt prefill chunks.

The scheduler discards a chunk's logits and evaluates only the cache. A lazy
mlx prunes everything after the last layer's KV update, whereas an eager one
runs the last layer's attention, MLP, final norm, and vocabulary projection.

When the last cache entry is a plain or rotating KV cache and nothing after
the layer loop consumes the output (no DFlash hidden capture, no MTP prompt
priming, no Engram carry, no custom sub-chunking ``_omlx_prefill``),
``cache_only_prefill`` arms the last cache entry to raise a private
``_StopForward`` right after ``update_and_fetch`` stores K and V and suppresses
it on exit while restoring the cache class.

When early stop is not eligible, ``cache_only_prefill`` falls back to
``last_logits_only`` so the vocabulary projection still runs only for the last
position.
"""

from contextlib import contextmanager
from functools import lru_cache

from .mlx_lm_mtp.prompt_priming import _host_candidates

_PLAIN_OR_ROTATING_KV = frozenset(
    {
        ("mlx_lm.models.cache", "KVCache"),
        ("mlx_lm.models.cache", "RotatingKVCache"),
        ("mlx_vlm.models.cache", "KVCache"),
        ("mlx_vlm.models.cache", "RotatingKVCache"),
        ("omlx.cache._rotating_subclass", "PrefillReadyRotatingKVCache"),
        ("omlx.models.vlm", "PrefillReadyRotatingKVCache"),
    }
)


class _StopForward(BaseException):
    """Private signal raised once the last layer's KV cache has stored K and V."""


@lru_cache(maxsize=None)
def _last_position(cls, method):
    def project(self, x, *args, **kwargs):
        return getattr(cls, method)(self, x[..., -1:, :], *args, **kwargs)

    return type(cls.__name__, (cls,), {method: project})


@lru_cache(maxsize=None)
def _stop_after_update(cls):
    def update_and_fetch(self, *args, **kwargs):
        cls.update_and_fetch(self, *args, **kwargs)
        raise _StopForward

    return type(
        cls.__name__,
        (cls,),
        {"__slots__": (), "update_and_fetch": update_and_fetch},
    )


def _is_plain_or_rotating_kv(cache_entry) -> bool:
    cls = type(cache_entry)
    return (
        (cls.__module__, cls.__name__) in _PLAIN_OR_ROTATING_KV
        and hasattr(cls, "update_and_fetch")
    )


def _model_needs_post_cache_work(model) -> bool:
    lm = getattr(model, "_language_model", None)
    if lm is None and hasattr(model, "_omlx_prefill"):
        return True
    # VLMModelAdapter always defines a forwarding ``prefetch_engram`` shim; check
    # the underlying language model when wrapped.
    if getattr(lm if lm is not None else model, "prefetch_engram", None) is not None:
        return True
    for host in _host_candidates(model):
        if getattr(host, "_omlx_mtp_decode_enabled", False):
            return True
        if getattr(host, "_omlx_mtp_prime_ctx", None) is not None:
            return True
    return False


def _stop_target_single(cache):
    if not isinstance(cache, (list, tuple)) or not cache:
        return None
    last = cache[-1]
    if not _is_plain_or_rotating_kv(last):
        return None
    if any(entry is last for entry in cache[:-1]):
        return None
    return last


def _stop_target_packed(caches):
    if not caches:
        return None
    n_layers = None
    for row_cache in caches:
        if not isinstance(row_cache, (list, tuple)) or not row_cache:
            return None
        if n_layers is None:
            n_layers = len(row_cache)
        elif len(row_cache) != n_layers:
            return None
        if not _is_plain_or_rotating_kv(row_cache[-1]):
            return None
    target = caches[-1][-1]
    for row_idx, row_cache in enumerate(caches):
        limit = len(row_cache) - 1 if row_idx == len(caches) - 1 else len(row_cache)
        for entry in row_cache[:limit]:
            if entry is target:
                return None
    return target


@contextmanager
def last_logits_only(model):
    """Hold for one cache-only forward of ``model``, on the thread that runs it."""
    swapped = []
    seen = set()
    try:
        for host in _host_candidates(model):
            embed = getattr(getattr(host, "model", None), "embed_tokens", None)
            for module, method in ((getattr(host, "lm_head", None), "__call__"), (embed, "as_linear")):
                if module is None or id(module) in seen:
                    continue
                cls = type(module)
                if hasattr(cls, method):
                    module.__class__ = _last_position(cls, method)
                    swapped.append((module, cls))
                    seen.add(id(module))
        yield
    finally:
        for module, cls in swapped:
            module.__class__ = cls


@contextmanager
def cache_only_prefill(model, cache, *, allow_stop=True, packed=False):
    """Hold for one prompt-prefill chunk whose output is discarded.

    When ``allow_stop`` is True and the last cache entry is an unshared plain
    or rotating KV cache on a model that does not consume post-cache hidden
    states, arms that entry to raise ``_StopForward`` right after
    ``update_and_fetch`` stores K and V and suppresses ``_StopForward`` on
    exit. Otherwise falls back to ``last_logits_only(model)``.
    """
    target = None
    if allow_stop and not _model_needs_post_cache_work(model):
        target = _stop_target_packed(cache) if packed else _stop_target_single(cache)
    if target is None:
        with last_logits_only(model):
            yield
        return

    cls = type(target)
    target.__class__ = _stop_after_update(cls)
    try:
        yield
    except _StopForward as stop:
        # contextlib's __exit__ frame holds the exception, and its traceback holds that frame and the
        # forward's, with the request's whole cache, until the garbage collector runs.
        stop.__traceback__ = None
    finally:
        target.__class__ = cls
