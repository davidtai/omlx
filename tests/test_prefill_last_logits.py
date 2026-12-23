# SPDX-License-Identifier: Apache-2.0
import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches.prefill_last_logits import last_logits_only


class _Body(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(16, 32)


class _LM(nn.Module):
    def __init__(self, tied):
        super().__init__()
        self.model = _Body()
        if not tied:
            self.lm_head = nn.Linear(32, 16, bias=False)

    def __call__(self, ids):
        h = self.model.embed_tokens(ids)
        return self.lm_head(h) if "lm_head" in self else self.model.embed_tokens.as_linear(h)


@pytest.mark.parametrize("tied", [False, True])
@pytest.mark.parametrize("quantized", [False, True])
def test_only_the_last_position_is_projected(tied, quantized):
    model, ids = _LM(tied), mx.array([[1, 2, 3]])
    if quantized:
        nn.quantize(model, group_size=32, bits=4, class_predicate=lambda p, m: hasattr(m, "weight"))
    full = model(ids)
    with pytest.raises(RuntimeError), last_logits_only(model):
        inside = model(ids)
        raise RuntimeError  # a failed chunk must restore the model too
    assert inside.shape == (1, 1, 16)
    assert mx.allclose(inside, full[:, -1:], atol=1e-5)
    assert mx.array_equal(model(ids), full)
