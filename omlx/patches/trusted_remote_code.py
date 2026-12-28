# SPDX-License-Identifier: Apache-2.0
"""Load reviewed vendored tokenizers and processors without executing model code.

With Trust Remote Code off, ``AutoTokenizer`` and ``AutoProcessor`` never execute
Python files shipped inside a model folder. When a local model folder declares a
known ``auto_map`` entry whose shipped ``.py`` files match ``TRUSTED_REMOTE_CODE``
(SHA-256), 0MLX loads the corresponding reviewed, vendored Apache-2.0 class from
``omlx.patches._pinned_tokenizers`` directly. Any unknown or unpinned tokenizer
file is refused by name. A custom MLX ``model_file`` still requires explicit
per-model opt-in.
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

TRUSTED_REMOTE_CODE: dict[str, str] = {
    "5c39c60c316d48c35b87839831ed11ac2f7cdce9370faef5bb55c455bbe57e96": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/tokenization_qwen4.py"
    ),
    "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18": (
        "Qwen/Qwen4-35B-A3B@e4636e21/tokenization_qwen4.py"
    ),
    "e0c51e62841fe03a8b064d8057f0af17e8645c4329398ac40698d9778de65e70": (
        "unsloth/Qwen4-35B-A3B-MLX-4bit@72f35932/tokenization_qwen4.py"
    ),
    "87779bb0f88dae1a3be428138ca02ea7d4b827fcd41005f1c24a12eac927fd32": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/encoding_qwen4.py"
    ),
    "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7": (
        "Qwen/Qwen4-35B-A3B@66faf226/encoding_qwen4.py"
    ),
    "8dc71255f89c3011b1b5ff58fc273b924c758a7cc08b80655a319d41b582bef8": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/processing_qwen4.py"
    ),
    "c2d6667ed07497bda43030ad7e5b971d5248dd36a1e95f85fa2d80c8f42c3e05": (
        "Qwen/Qwen4-35B-A3B@42b50dc5/qwen4_detector.py"
    ),
    "50dde281b9913278cee68ba587398ebb500343447687f67e4ffe06df83098ec2": (
        "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/tokenization_ernie.py"
    ),
    "0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912": (
        "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/encoding_ernie.py"
    ),
    "0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97": (
        "baidu/ERNIE-5.5-Flash-Preview@32b76b6a/decoding_ernie.py"
    ),
}

# Reviewed vendored classes mapped from HuggingFace auto_map entries.
# Each entry maps ``"<module>.<ClassName>"`` -> ``("<vendored_submodule>", "<ClassName>")``.
VENDORED_AUTO_CLASSES: dict[str, tuple[str, str]] = {
    "tokenization_qwen4.Qwen4Tokenizer": ("tokenization_qwen4", "Qwen4Tokenizer"),
    "processing_qwen4.Qwen4VLProcessor": ("processing_qwen4", "Qwen4VLProcessor"),
    "tokenization_ernie.ErnieChatTokenizer": ("tokenization_ernie", "ErnieChatTokenizer"),
}


def _is_pinned(file: Path) -> bool:
    return hashlib.sha256(file.read_bytes()).hexdigest() in TRUSTED_REMOTE_CODE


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
            refs = [item.strip() for item in entry if isinstance(item, str) and item.strip()]
            if refs:
                return refs
    return []


def _resolve_vendored_class(folder: Path, auto_key: str) -> tuple[type[Any], str] | None:
    """Resolve a reviewed vendored class for ``folder`` or refuse unknown refs."""
    refs = _auto_map_refs(folder, auto_key)
    if not refs:
        return None

    has_pinned_file = any(f.is_file() and _is_pinned(f) for f in folder.rglob("*.py"))
    if not has_pinned_file:
        return None

    for ref in refs:
        if "--" in ref:
            raise ValueError(
                f"{folder} loads {ref} from an external repository, "
                "which oMLX has not pinned. Enable Trust Remote Code for this "
                "model to load it."
            )
        target = VENDORED_AUTO_CLASSES.get(ref)
        if target is None:
            raise ValueError(
                f"{folder} loads {ref}, which oMLX has not pinned. "
                "Enable Trust Remote Code for this model to load it."
            )
        mod_name = ref.split(".", 1)[0]
        local_py = folder / f"{mod_name}.py"
        if not local_py.is_file() or not _is_pinned(local_py):
            raise ValueError(
                f"{folder} loads {local_py.name}, which oMLX has not pinned. "
                "Enable Trust Remote Code for this model to load it."
            )
        vendored_mod, class_name = target
        module = importlib.import_module(
            f"omlx.patches._pinned_tokenizers.{vendored_mod}"
        )
        return getattr(module, class_name), ref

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
                        trust_remote_code=False,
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
    AutoTokenizer.from_pretrained = _pinned_loader(
        AutoTokenizer.from_pretrained, "AutoTokenizer"
    )
    AutoProcessor.from_pretrained = _pinned_loader(
        AutoProcessor.from_pretrained, "AutoProcessor"
    )
