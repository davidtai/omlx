# SPDX-License-Identifier: Apache-2.0
# Vendored from baidu/ERNIE-5.5-Flash-Preview@32b76b6a (Apache-2.0, Baidu).
# Modified for 0MLX: convert_to_native_format preserves tokenizer_file directly
# without loading unpinned remote tokenizer code.
"""HF adapter with source-aware added-token handling; no runtime Jinja."""

from __future__ import annotations

import json
import os
import re
from typing import Iterable

from tokenizers import Tokenizer
from transformers import BatchEncoding, PreTrainedTokenizerFast
from transformers.utils.chat_template_utils import get_json_schema

from .encoding_ernie import EncodeSegment, RenderedChat, render_chat
from .decoding_ernie import parse_completion

try:  # optional Rust BPE engine shipped with SGLang; same tokenizer.json semantics
    from fastokens._native import Tokenizer as _FastTokenizer
except ImportError:  # pragma: no cover - plain HF environments
    _FastTokenizer = None
_FAST_MIN_CHARS = 4096  # below this, tokenizers' per-call overhead is lower


class ErnieChatTokenizer(PreTrainedTokenizerFast):
    """Keep the shipped ERNIE vocabulary; replace only chat rendering/encoding.

    Raw encode()/__call__ retain normal HF semantics. Safe conversation input
    must use apply_chat_template(tokenize=True) or encode_segments().
    """

    # The source package uses generic PreTrainedTokenizerFast, including its
    # token_type_ids default. Preserve that API; callers may disable it.
    model_input_names = ["input_ids", "token_type_ids", "attention_mask"]
    vocab_files_names = {"tokenizer_file": "tokenizer.json"}

    @classmethod
    def convert_to_native_format(cls, trust_remote_code=False, **kwargs):
        """Return tokenizer_file directly so shipped tokenizer.json loads verbatim."""
        # transformers v5: subclasses that define __init__ otherwise rebuild
        # the backend from vocab alone (dropping merges/pre_tokenizer).
        fast_tokenizer_file = kwargs.get("tokenizer_file")
        if fast_tokenizer_file is not None and os.path.isfile(fast_tokenizer_file):
            return dict(kwargs)
        return super().convert_to_native_format(
            trust_remote_code=trust_remote_code, **kwargs
        )

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("bos_token", "<|ERNIE_BEGIN|>")
        kwargs.setdefault("eos_token", "<|ernie:im_end|>")
        kwargs.setdefault("pad_token", "<|ERNIE_PAD|>")
        kwargs.setdefault("clean_up_tokenization_spaces", False)
        super().__init__(*args, **kwargs)
        self._chat_backend_cache = None
        self._fast_ordinary = None

    def _add_tokens(self, new_tokens, special_tokens=False):
        result = super()._add_tokens(new_tokens, special_tokens=special_tokens)
        self._chat_backend_cache = None
        return result

    def _chat_backends(self):
        if self._chat_backend_cache is None:
            config = json.loads(self.backend_tokenizer.to_str())
            added = config.get("added_tokens", [])
            # All shipped ERNIE matching rules are literal. Do not silently
            # misimplement custom AddedToken normalization/whitespace behavior.
            if any(t.get(k) for t in added for k in ("single_word", "lstrip", "rstrip", "normalized")):
                raise ValueError(
                    "Segment encoding requires literal added tokens "
                    "(no normalized/lstrip/rstrip/single_word flags)"
                )
            mapping = {t["content"]: t["id"] for t in added}
            pattern = (
                re.compile("|".join(re.escape(s) for s in sorted(mapping, key=len, reverse=True)))
                if mapping else None
            )
            config["added_tokens"] = []
            # Raw HF encode may previously have configured padding/truncation.
            config["padding"] = None
            config["truncation"] = None
            ordinary_json = json.dumps(config)
            ordinary = Tokenizer.from_str(ordinary_json)
            fast = None
            if _FastTokenizer is not None:
                try:
                    fast = _FastTokenizer.from_json_str(ordinary_json)
                except Exception:
                    fast = None
            # Build locally, then publish atomically. Concurrent first callers
            # may build twice, but never observe a partially constructed cache.
            self._fast_ordinary = fast
            self._chat_backend_cache = (ordinary, mapping, pattern, frozenset(mapping.values()))
        return self._chat_backend_cache

    def encode_text(self, text: str, *, allow_special: bool = False) -> list[int]:
        """Encode raw text; safe ordinary-text behavior is the explicit default."""
        return self.encode_segments([EncodeSegment(text, allow_special)])

    def _encode_segments(self, segments: Iterable[EncodeSegment]):
        ordinary, mapping, pattern, reserved = self._chat_backends()
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        masks: list[int] = []
        buffer: list[str] = []
        spans: list[tuple[int, int, bool]] = []
        buffer_start = 0
        buffer_length = 0

        def flush():
            nonlocal buffer_length
            if not buffer:
                return
            encoded = ordinary.encode("".join(buffer), add_special_tokens=False)
            if reserved.intersection(encoded.ids):
                raise ValueError(
                    "An ordinary BPE path produced an added-token ID; "
                    "this modified vocabulary cannot guarantee text isolation"
                )
            ids.extend(encoded.ids)
            offsets.extend((buffer_start + a, buffer_start + b) for a, b in encoded.offsets)
            span_index = 0
            for start, end in encoded.offsets:
                while span_index < len(spans) and spans[span_index][1] <= start:
                    span_index += 1
                j = span_index
                target = end > start
                while j < len(spans) and spans[j][0] < end:
                    target = target and spans[j][2]
                    j += 1
                # A token spanning prompt/target boundaries is not a target.
                masks.append(int(target))
            buffer.clear()
            spans.clear()
            buffer_length = 0

        def append_text(text, absolute_start, assistant):
            nonlocal buffer_start, buffer_length
            if not text:
                return
            if not buffer:
                buffer_start = absolute_start
            spans.append((buffer_length, buffer_length + len(text), assistant))
            buffer_length += len(text)
            buffer.append(text)

        position = 0
        for segment in segments:
            # HF remote-code loading creates another module identity. Accept
            # segments from the locally imported renderer as well as that copy.
            if (
                not isinstance(getattr(segment, "text", None), str)
                or not isinstance(getattr(segment, "allow_special", None), bool)
                or not isinstance(getattr(segment, "assistant", None), bool)
            ):
                raise TypeError("segments must contain EncodeSegment-compatible objects")
            cursor = 0
            if segment.allow_special and pattern is not None:
                for match in pattern.finditer(segment.text):
                    append_text(segment.text[cursor:match.start()], position + cursor, segment.assistant)
                    flush()
                    ids.append(mapping[match.group()])
                    offsets.append((position + match.start(), position + match.end()))
                    masks.append(int(segment.assistant))
                    cursor = match.end()
            append_text(segment.text[cursor:], position + cursor, segment.assistant)
            position += len(segment.text)
        flush()
        return ids, offsets, masks

    def encode_segments(self, segments: Iterable[EncodeSegment]) -> list[int]:
        """Compile trusted markers to IDs and BPE-encode intervening ordinary runs.

        Adjacent ordinary text is joined across renderer boundaries, so splitting
        a tool name or content block does not unnecessarily change BPE merges.
        Only renderer-originated complete marker occurrences become control IDs.

        IDs-only fast path (serving): same runs as _encode_segments, but no
        per-token offset/mask bookkeeping, and ordinary runs are BPE-encoded in
        one batch, by fastokens when available. Training callers that need
        offsets or assistant masks keep using apply_chat_template/_encode_segments.
        """
        ordinary, mapping, pattern, reserved = self._chat_backends()
        runs: list = []  # str = ordinary text run, int = control token ID
        buffer: list[str] = []

        def flush():
            if buffer:
                runs.append("".join(buffer))
                buffer.clear()

        for segment in segments:
            text = getattr(segment, "text", None)
            allow_special = getattr(segment, "allow_special", None)
            if (
                not isinstance(text, str)
                or not isinstance(allow_special, bool)
                or not isinstance(getattr(segment, "assistant", None), bool)
            ):
                raise TypeError("segments must contain EncodeSegment-compatible objects")
            if allow_special and pattern is not None:
                cursor = 0
                for match in pattern.finditer(text):
                    if match.start() > cursor:
                        buffer.append(text[cursor:match.start()])
                    flush()
                    runs.append(mapping[match.group()])
                    cursor = match.end()
                text = text[cursor:]
            if text:
                buffer.append(text)
        flush()

        texts = [run for run in runs if isinstance(run, str)]
        # fastokens has ~1-2 ms fixed cost per call; tokenizers wins on short prompts.
        use_fast = self._fast_ordinary is not None and sum(map(len, texts)) >= _FAST_MIN_CHARS
        encoder = self._fast_ordinary if use_fast else ordinary
        encoded = iter(encoder.encode_batch(texts, add_special_tokens=False) if texts else ())
        ids: list[int] = []
        for run in runs:
            if isinstance(run, int):
                ids.append(run)
                continue
            run_ids = next(encoded).ids
            if not reserved.isdisjoint(run_ids):
                raise ValueError(
                    "An ordinary BPE path produced an added-token ID; "
                    "this modified vocabulary cannot guarantee text isolation"
                )
            ids.extend(run_ids)
        return ids

    def render_chat(self, conversation, tools=None, **kwargs) -> RenderedChat:
        """Render a conversation to its protocol segments without tokenizing."""
        return render_chat(conversation, self._normalize_tools(tools), **kwargs)

    def parse_completion(self, completion, *, rendered=None, tools=None, **kwargs):
        """Parse a model completion back into structured content via the decoder."""
        return parse_completion(
            completion, tokenizer=self, rendered=rendered,
            tools=self._normalize_tools(tools), **kwargs,
        )

    @staticmethod
    def _normalize_tools(tools):
        if tools is None:
            return None
        return [tool if isinstance(tool, dict) else get_json_schema(tool) for tool in tools]

    def apply_chat_template(
        self,
        conversation,
        tools=None,
        documents=None,
        chat_template=None,
        add_generation_prompt=False,
        continue_final_message=False,
        tokenize=True,
        padding=False,
        truncation=False,
        max_length=None,
        return_tensors=None,
        return_dict=False,
        return_assistant_tokens_mask=False,
        tokenizer_kwargs=None,
        **kwargs,
    ):
        """HF-compatible chat entry point with Python rendering.

        tokenize=True/add_generation_prompt=False follow HF 4.57 defaults.
        Arbitrary Jinja overrides are explicitly unsupported. Documents remain
        unused, as in the original ERNIE template. Unknown options fail loudly.
        """
        if chat_template is not None:
            raise ValueError("This tokenizer uses Python rendering; chat_template overrides are unsupported")
        if return_dict and not tokenize:
            raise ValueError("return_dict=True requires tokenize=True")
        if return_assistant_tokens_mask and (not return_dict or continue_final_message):
            raise ValueError("assistant masks require return_dict=True and no continue_final_message")
        if documents is not None and any(not isinstance(d, dict) for d in documents):
            raise TypeError("documents must contain dictionaries")
        if hasattr(conversation, "messages"):
            conversation = conversation.messages
        if not isinstance(conversation, (list, tuple)) or not conversation:
            raise ValueError("conversation must be a non-empty conversation or batch")
        batched = isinstance(conversation[0], (list, tuple)) or hasattr(conversation[0], "messages")
        chats = conversation if batched else [conversation]
        tools = self._normalize_tools(tools)
        rendered = [
            render_chat(
                chat.messages if hasattr(chat, "messages") else chat,
                tools=tools, add_generation_prompt=add_generation_prompt,
                continue_final_message=continue_final_message, **kwargs,
            )
            for chat in chats
        ]
        if not tokenize:
            return [r.text for r in rendered] if batched else rendered[0].text
        settings = dict(tokenizer_kwargs or {})
        allowed = {
            "return_attention_mask", "return_token_type_ids", "return_offsets_mapping",
            "return_special_tokens_mask", "return_length", "pad_to_multiple_of",
            "padding_side", "truncation_side", "verbose", "add_special_tokens",
        }
        unknown = set(settings) - allowed
        if unknown:
            raise ValueError(f"Unsupported tokenizer_kwargs: {sorted(unknown)}")
        if settings.pop("add_special_tokens", False):
            raise ValueError("The chat protocol already supplies its control tokens; add_special_tokens must be False")
        verbose = settings.pop("verbose", True)
        multiple = settings.pop("pad_to_multiple_of", None)
        # Reuse HF's validation/default resolution, without mutating its backend.
        padding_strategy, truncation_strategy, length, _ = self._get_padding_truncation_strategies(
            padding=padding, truncation=truncation, max_length=max_length,
            pad_to_multiple_of=multiple, verbose=verbose,
        )
        pad_side = settings.pop("padding_side", self.padding_side)
        trunc_side = settings.pop("truncation_side", self.truncation_side)
        if pad_side not in ("left", "right") or trunc_side not in ("left", "right"):
            raise ValueError("padding_side and truncation_side must be 'left' or 'right'")
        want_attention = settings.pop("return_attention_mask", None)
        want_types = settings.pop("return_token_type_ids", None)
        if want_attention is None:
            want_attention = "attention_mask" in self.model_input_names
        if want_types is None:
            want_types = "token_type_ids" in self.model_input_names
        want_offsets = settings.pop("return_offsets_mapping", False)
        want_special = settings.pop("return_special_tokens_mask", False)
        want_length = settings.pop("return_length", False)
        rows = []
        for item in rendered:
            ids, offsets, masks = self._encode_segments(item.segments)
            if truncation_strategy.value != "do_not_truncate":
                if length is None or length <= 0:
                    raise ValueError("Truncation requires a positive maximum length")
                selection = slice(None, length) if trunc_side == "right" else slice(-length, None)
                ids, offsets, masks = ids[selection], offsets[selection], masks[selection]
            row = {"input_ids": ids}
            if want_attention:
                row["attention_mask"] = [1] * len(ids)
            if want_types:
                row["token_type_ids"] = [0] * len(ids)
            if want_offsets:
                row["offset_mapping"] = offsets
            if want_special:
                # HF's special_tokens_mask marks tokens *inserted* by tokenizer
                # postprocessing. This path, like the original, inserts none.
                row["special_tokens_mask"] = [0] * len(ids)
            if return_assistant_tokens_mask:
                row["assistant_masks"] = masks
            rows.append(row)
        if padding_strategy.value == "longest":
            target = max(len(row["input_ids"]) for row in rows)
        elif padding_strategy.value == "max_length":
            target = length
        else:
            target = None
        if target is not None and multiple:
            if multiple <= 0:
                raise ValueError("pad_to_multiple_of must be positive")
            target = ((target + multiple - 1) // multiple) * multiple
        pad_values = {
            "input_ids": self.pad_token_id, "attention_mask": 0,
            "token_type_ids": self.pad_token_type_id, "offset_mapping": (0, 0),
            "special_tokens_mask": 1, "assistant_masks": 0,
        }
        for row in rows:
            if target is not None:
                count = max(0, target - len(row["input_ids"]))
                for key in list(row):
                    extra = [pad_values[key]] * count
                    row[key] = extra + row[key] if pad_side == "left" else row[key] + extra
            if want_length:
                row["length"] = len(row["input_ids"])
        batch = {key: [row[key] for row in rows] for key in rows[0]}
        if not batched and return_tensors is None:
            batch = {key: value if key == "length" else value[0] for key, value in batch.items()}
        result = BatchEncoding(batch, tensor_type=return_tensors)
        return result if return_dict else result["input_ids"]


ErnieChatTokenizer.register_for_auto_class("AutoTokenizer")
