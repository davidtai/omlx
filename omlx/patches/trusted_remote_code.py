# SPDX-License-Identifier: Apache-2.0
"""Load reviewed vendored tokenizers and processors without executing model code.

With Trust Remote Code off, ``AutoTokenizer`` and ``AutoProcessor`` never execute
Python files shipped inside a model folder. When a local model folder declares a
known ``auto_map`` entry and every shipped ``.py`` file matches
``TRUSTED_REMOTE_CODE`` (SHA-256), 0MLX loads the exact revision-matched vendored
Apache-2.0 class from ``omlx.patches._pinned_tokenizers`` directly. Any unknown
or unpinned Python file is refused by name. A custom MLX ``model_file`` still
requires explicit per-model opt-in.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
from pathlib import Path
from typing import Any

from transformers import AutoProcessor, AutoTokenizer

logger = logging.getLogger(__name__)

_QWEN4_TOK_42B5 = "5c39c60c316d48c35b87839831ed11ac2f7cdce9370faef5bb55c455bbe57e96"
_QWEN4_TOK_42B5_LF = "9b8acd7e15b92b9d17118b493bacb307da0822b3a61dc828a3aad4b230bbcbc9"
_QWEN4_TOK_E463 = "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18"
_QWEN4_TOK_E463_LF = "90acaf772ae289794cd66414b96daf338ec5620443393ff81db9bd74d7da799f"
_QWEN4_TOK_UNSLOTH = "e0c51e62841fe03a8b064d8057f0af17e8645c4329398ac40698d9778de65e70"
_QWEN4_ENC_42B5 = "87779bb0f88dae1a3be428138ca02ea7d4b827fcd41005f1c24a12eac927fd32"
_QWEN4_ENC_66FA = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
_QWEN4_ENC_66FA_LF = "eb8360a87317b04d53d219b6fdad84424c97af352f7787ede0148855c4cb439b"
_QWEN4_PROC_42B5 = "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8"
_QWEN4_DET_42B5 = "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05"
_ERNIE_TOK_32B7 = "50dde281b9913278cee68ba587398ebb500343447687f67e4ffe06df83098ec2"
_ERNIE_ENC_32B7 = "0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912"
_ERNIE_DEC_32B7 = "0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97"

TRUSTED_REMOTE_CODE: dict[str, str] = {
    _QWEN4_TOK_42B5: "Qwen/Qwen4-35B-A3B@42b50dc5/tokenization_qwen4.py",
    _QWEN4_TOK_42B5_LF: "Qwen/Qwen4-35B-A3B@42b50dc5/tokenization_qwen4.py (LF)",
    _QWEN4_TOK_E463: "Qwen/Qwen4-35B-A3B@e4636e21/tokenization_qwen4.py",
    _QWEN4_TOK_E463_LF: "Qwen/Qwen4-35B-A3B@e4636e21/tokenization_qwen4.py (LF)",
    _QWEN4_TOK_UNSLOTH: "unsloth/Qwen4-35B-A3B-MLX-4bit@72f35932/tokenization_qwen4.py",
    _QWEN4_ENC_42B5: "Qwen/Qwen4-35B-A3B@42b50dc5/encoding_qwen4.py",
    _QWEN4_ENC_66FA: "Qwen/Qwen4-35B-A3B@66faf226/encoding_qwen4.py",
    _QWEN4_ENC_66FA_LF: "Qwen/Qwen4-35B-A3B@66faf226/encoding_qwen4.py (LF)",
    _QWEN4_PROC_42B5: "Qwen/Qwen4-35B-A3B@42b50dc5/processing_qwen4.py",
    _QWEN4_DET_42B5: "Qwen/Qwen4-35B-A3B@42b50dc5/qwen4_detector.py",
    _ERNIE_TOK_32B7: "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/tokenization_ernie.py",
    _ERNIE_ENC_32B7: "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/encoding_ernie.py",
    _ERNIE_DEC_32B7: "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/decoding_ernie.py",
}

# Exact per-revision mapping from pinned file SHA-256 to vendored module name.
# _QWEN4_TOK_E463 differs from _QWEN4_TOK_42B5 only in a single comment phrase
# ("on qwen4xml v1.1") and has identical executable code. The *_LF digests are
# exact LF-normalized copies of the upstream CRLF files shipped by quant repos
# (e.g. mlx-works/Qwen4-35B-A3B-oQ2e-mtp).
_QWEN4_TOK_MODULES: dict[str, str] = {
    _QWEN4_TOK_42B5: "tokenization_qwen4_5c39c60c",
    _QWEN4_TOK_42B5_LF: "tokenization_qwen4_5c39c60c",
    _QWEN4_TOK_E463: "tokenization_qwen4_5c39c60c",
    _QWEN4_TOK_E463_LF: "tokenization_qwen4_5c39c60c",
    _QWEN4_TOK_UNSLOTH: "tokenization_qwen4_e0c51e62",
}

_QWEN4_ENC_MODULES: dict[str, str] = {
    _QWEN4_ENC_42B5: "encoding_qwen4_87779bb0",
    _QWEN4_ENC_66FA: "encoding_qwen4_65b904c1",
    _QWEN4_ENC_66FA_LF: "encoding_qwen4_65b904c1",
}

_QWEN4_PROC_MODULES: dict[str, str] = {
    _QWEN4_PROC_42B5: "processing_qwen4_8dc71255",
}

_BOUND_CLASS_CACHE: dict[tuple[str, str, str], type[Any]] = {}


def _file_sha256(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _is_pinned(file: Path) -> bool:
    return _file_sha256(file) in TRUSTED_REMOTE_CODE


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _auto_map_refs(folder: Path, auto_key: str) -> list[str]:
    """Return every non-empty auto_map reference for ``auto_key`` in ``folder``."""
    config_names = (
        ("tokenizer_config.json", "config.json")
        if auto_key == "AutoTokenizer"
        else ("processor_config.json", "tokenizer_config.json", "config.json")
    )
    for name in config_names:
        auto_map = _read_json_dict(folder / name).get("auto_map")
        if not isinstance(auto_map, dict):
            continue
        entry = auto_map.get(auto_key)
        if isinstance(entry, str) and entry.strip():
            return [entry.strip()]
        if isinstance(entry, list):
            refs = [
                item.strip()
                for item in entry
                if isinstance(item, str) and item.strip()
            ]
            if refs:
                return refs
    return []


def _bind_qwen4_encoder(
    base_mod_name: str, class_name: str, enc_mod_name: str
) -> type[Any]:
    cache_key = (base_mod_name, class_name, enc_mod_name)
    cached = _BOUND_CLASS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    base_mod = importlib.import_module(
        f"omlx.patches._pinned_tokenizers.{base_mod_name}"
    )
    enc_mod = importlib.import_module(
        f"omlx.patches._pinned_tokenizers.{enc_mod_name}"
    )
    base_cls = getattr(base_mod, class_name)
    enc_cls = getattr(enc_mod, "Qwen4ChatEncoder")
    if getattr(base_cls, "_chat_encoder_cls", None) is enc_cls:
        bound_cls = base_cls
    else:
        bound_cls = type(
            class_name,
            (base_cls,),
            {"__module__": base_cls.__module__, "_chat_encoder_cls": enc_cls},
        )
    _BOUND_CLASS_CACHE[cache_key] = bound_cls
    return bound_cls


def _require_pinned_sha(folder: Path, filename: str, allowed: dict[str, str] | set[str]) -> str:
    path = folder / filename
    if not path.is_file():
        raise ValueError(
            f"{folder} is missing pinned file {filename}. "
            "Enable Trust Remote Code for this model to load it."
        )
    digest = _file_sha256(path)
    if digest not in allowed:
        raise ValueError(
            f"{folder} ships {filename} (sha256={digest[:12]}), which oMLX has "
            "not pinned. Enable Trust Remote Code for this model to load it."
        )
    return digest


def _resolve_vendored_class(folder: Path, auto_key: str) -> tuple[type[Any], str] | None:
    """Resolve an exact revision-matched vendored class for ``folder``."""
    refs = _auto_map_refs(folder, auto_key)
    if not refs:
        return None

    py_files = [f for f in folder.rglob("*.py") if f.is_file()]
    if not py_files:
        return None

    # Only engage when the folder actually contains pinned tokenizer files; if
    # any Python file in a pinned folder is unpinned/tampered, fail closed.
    pinned_flags = {f: _is_pinned(f) for f in py_files}
    if not any(pinned_flags.values()):
        return None
    unpinned = [f.name for f, ok in pinned_flags.items() if not ok]
    if unpinned:
        raise ValueError(
            f"{folder} contains unpinned Python file(s) {', '.join(sorted(unpinned))}. "
            "Enable Trust Remote Code for this model to load it."
        )

    for ref in refs:
        if "--" in ref:
            raise ValueError(
                f"{folder} loads {ref} from an external repository, "
                "which oMLX has not pinned. Enable Trust Remote Code for this "
                "model to load it."
            )

        if ref == "tokenization_qwen4.Qwen4Tokenizer":
            tok_sha = _require_pinned_sha(
                folder, "tokenization_qwen4.py", _QWEN4_TOK_MODULES
            )
            enc_sha = _require_pinned_sha(
                folder, "encoding_qwen4.py", _QWEN4_ENC_MODULES
            )
            cls = _bind_qwen4_encoder(
                _QWEN4_TOK_MODULES[tok_sha],
                "Qwen4Tokenizer",
                _QWEN4_ENC_MODULES[enc_sha],
            )
            return cls, ref

        if ref == "processing_qwen4.Qwen4VLProcessor":
            proc_sha = _require_pinned_sha(
                folder, "processing_qwen4.py", _QWEN4_PROC_MODULES
            )
            enc_sha = _require_pinned_sha(
                folder, "encoding_qwen4.py", _QWEN4_ENC_MODULES
            )
            cls = _bind_qwen4_encoder(
                _QWEN4_PROC_MODULES[proc_sha],
                "Qwen4VLProcessor",
                _QWEN4_ENC_MODULES[enc_sha],
            )
            return cls, ref

        if ref == "tokenization_ernie.ErnieChatTokenizer":
            _require_pinned_sha(folder, "tokenization_ernie.py", {_ERNIE_TOK_32B7})
            _require_pinned_sha(folder, "encoding_ernie.py", {_ERNIE_ENC_32B7})
            _require_pinned_sha(folder, "decoding_ernie.py", {_ERNIE_DEC_32B7})
            mod = importlib.import_module(
                "omlx.patches._pinned_tokenizers.tokenization_ernie"
            )
            return getattr(mod, "ErnieChatTokenizer"), ref

        raise ValueError(
            f"{folder} loads {ref}, which oMLX has not pinned. "
            "Enable Trust Remote Code for this model to load it."
        )

    return None


def _pinned_loader(from_pretrained, auto_key: str):
    def load(
        cls, pretrained_model_name_or_path, *args, trust_remote_code=None, **kwargs
    ):
        if not trust_remote_code:
            folder = Path(pretrained_model_name_or_path)
            if folder.is_dir():
                resolved = _resolve_vendored_class(folder, auto_key)
                if resolved is not None:
                    vendored_cls, ref = resolved
                    logger.info(
                        "Loading reviewed vendored %s for %s (%s)",
                        vendored_cls.__name__,
                        folder,
                        ref,
                    )
                    return vendored_cls.from_pretrained(
                        pretrained_model_name_or_path,
                        *args,
                        **kwargs,
                    )
        return from_pretrained.__func__(
            cls,
            pretrained_model_name_or_path,
            *args,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )

    return classmethod(load)


def apply_trusted_remote_code_patch() -> None:
    """Wrap AutoTokenizer and AutoProcessor to load reviewed vendored classes."""
    for cls, auto_key in (
        (AutoTokenizer, "AutoTokenizer"),
        (AutoProcessor, "AutoProcessor"),
    ):
        if getattr(cls, "_omlx_pinned_remote_code", False):
            continue
        cls.from_pretrained = _pinned_loader(cls.from_pretrained, auto_key)
        cls._omlx_pinned_remote_code = True
