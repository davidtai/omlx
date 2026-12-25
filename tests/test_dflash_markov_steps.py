# SPDX-License-Identifier: Apache-2.0
"""A greedy DSpark block chooses only the positions that are asked for."""

import mlx.core as mx

from omlx.speculative.dflash import selection


class CountingHead:
    """A Markov head with a state, like Inkling 2's."""

    def __init__(self, vocab: int):
        mx.random.seed(7)
        self.table = mx.random.normal((vocab, vocab))
        self.steps = 0
        self.state = 0.0

    def apply_step_logits(self, logits, prev):
        self.steps += 1
        self.state = self.state * 0.5 + self.table[prev]
        return logits + self.state


def _all_steps(head, logits, anchors):
    prev, out = anchors, []
    for step in range(logits.shape[1]):
        prev = mx.argmax(head.apply_step_logits(logits[:, step], prev), axis=-1)
        out.append(prev)
    return mx.stack(out, axis=1).tolist()


def test_greedy_block_runs_the_steps_that_its_rows_ask_for():
    logits = mx.random.normal((2, 7, 32), key=mx.random.key(1))
    anchors = mx.array([3, 9])
    want = _all_steps(CountingHead(32), logits, anchors)

    head = CountingHead(32)
    (first, _), (second, _) = selection.select_markov(
        head, logits, anchors, [None, None]
    )
    assert head.steps == 0
    assert mx.concatenate(first[:3]).tolist() == want[0][:3]
    assert head.steps == 3
    # The other row shares the steps. Asking for more goes on from there.
    assert mx.concatenate(second[:2]).tolist() == want[1][:2]
    assert head.steps == 3
    assert mx.concatenate(second[:5]).tolist() == want[1][:5]
    assert head.steps == 5
    assert first[:0] == []
    assert len(first) == 7
    assert mx.concatenate(list(first)).tolist() == want[0]
    assert head.steps == 7


def test_sampled_rows_keep_every_step():
    head = CountingHead(32)
    logits = mx.random.normal((1, 4, 32), key=mx.random.key(1))

    def sampler(lp):
        return mx.argmax(lp, axis=-1)

    ((tokens, accepts),) = selection.select_markov(
        head, logits, mx.array([3]), [sampler]
    )
    assert head.steps == len(tokens) == len(accepts) == 4
