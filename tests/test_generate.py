"""Tests for streaming text generation."""

import pytest
import torch
from conftest import TINY

from apna_gpt.generate import generate
from apna_gpt.model import GPT


def m():
    torch.manual_seed(0)
    return GPT(TINY).eval()


def test_temperature_zero_is_greedy_and_repeatable():
    a = list(generate(m(), [1, 2], 8, temperature=0))
    b = list(generate(m(), [1, 2], 8, temperature=0))
    assert a == b and len(a) == 8


def test_top_k_one_equals_greedy():
    assert list(generate(m(), [1, 2], 8, top_k=1, seed=5)) == list(
        generate(m(), [1, 2], 8, temperature=0)
    )


def test_same_seed_same_output():
    assert list(generate(m(), [3], 10, seed=42)) == list(generate(m(), [3], 10, seed=42))


def test_stops_before_stop_token():
    greedy = list(generate(m(), [1, 2], 8, temperature=0))
    stop = greedy[3]
    out = list(generate(m(), [1, 2], 8, temperature=0, stop_ids=frozenset({stop})))
    assert stop not in out and out == greedy[: greedy.index(stop)]


def test_long_prompt_is_cropped_to_its_last_tokens():
    prompt = list(range(40)) * 2
    first, last = prompt[: TINY.block_size], prompt[-TINY.block_size :]
    expected = list(generate(m(), last, 3, temperature=0))
    # The two windows must give different text, or this test could not tell them apart.
    assert list(generate(m(), first, 3, temperature=0)) != expected
    assert list(generate(m(), prompt, 3, temperature=0)) == expected


@pytest.mark.parametrize(
    "kw", [dict(temperature=-1), dict(top_p=0.0), dict(top_p=1.5), dict(top_k=0)]
)
def test_bad_settings_rejected(kw):
    with pytest.raises(ValueError):
        next(generate(m(), [1], 1, **kw))


def test_empty_prompt_rejected():
    with pytest.raises(ValueError):
        next(generate(m(), [], 1))


def test_negative_max_new_tokens_rejected():
    with pytest.raises(ValueError):
        next(generate(m(), [1], -1))


def test_top_p_tiny_threshold_equals_greedy():
    # top_p this small keeps only the single most likely token, so it must match greedy.
    assert list(generate(m(), [1, 2], 8, top_p=1e-9, seed=3)) == list(
        generate(m(), [1, 2], 8, temperature=0)
    )


def test_train_mode_is_restored_after_generation():
    model = GPT(TINY).train()
    list(generate(model, [1, 2], 4, temperature=0))
    assert model.training is True


def test_abandoned_generator_still_restores_train_mode():
    model = GPT(TINY).train()
    gen = generate(model, [1, 2], 4, temperature=0)
    next(gen)  # start it, then abandon it half way
    gen.close()
    assert model.training is True


def test_global_rng_is_untouched():
    model = m()
    torch.manual_seed(123)
    before = torch.get_rng_state()
    list(generate(model, [1, 2], 5, temperature=1.0))  # unseeded sampling
    assert torch.equal(torch.get_rng_state(), before)
