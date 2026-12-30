"""Tests for the hand-written GPT model."""

import dataclasses
import math

import pytest
import torch
from conftest import TINY

from apna_gpt.model import GPT, GPT2_CONFIG, MINI_CONFIG


def build(seed=0, **changes):
    """A reproducible tiny model; `changes` overrides config fields."""
    torch.manual_seed(seed)
    return GPT(dataclasses.replace(TINY, **changes))


def test_param_counts():
    assert GPT(MINI_CONFIG).num_params() == 13_891_584
    assert GPT(GPT2_CONFIG).num_params() == 124_439_808


def test_logits_shape_and_no_loss_without_targets():
    logits, loss = GPT(TINY)(torch.zeros(3, 10, dtype=torch.long))
    assert logits.shape == (3, 10, 50) and loss is None


def test_initial_loss_near_uniform():
    m = build()
    x = torch.randint(0, 50, (4, 16))
    _, loss = m(x, x)
    assert abs(loss.item() - math.log(50)) < 0.5


def test_loss_ignores_targets_of_minus_100():
    m = build().eval()
    x = torch.randint(0, 50, (2, 8))
    targets = x.clone()
    targets[:, :5] = -100  # only the last three positions may count
    logits, loss = m(x, targets)
    expected = torch.nn.functional.cross_entropy(
        logits[:, 5:].reshape(-1, 50), x[:, 5:].reshape(-1)
    )
    assert torch.allclose(loss, expected)


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_causal_future_tokens_do_not_leak(use_sdpa):
    m = build(use_sdpa=use_sdpa).eval()
    x = torch.randint(0, 50, (1, 12))
    y = x.clone()
    y[0, 7] = (x[0, 7] + 1) % 50
    a, _ = m(x)
    b, _ = m(y)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-6)
    assert not torch.allclose(a[0, 7], b[0, 7])


@pytest.mark.parametrize("length", [1, 9, 16])  # shorter than and equal to block_size
def test_manual_attention_matches_sdpa(length):
    m1 = build().eval()
    m2 = build(seed=1, use_sdpa=True).eval()
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 50, (2, length))
    assert torch.allclose(m1(x)[0], m2(x)[0], atol=1e-5)


def test_too_long_input_rejected():
    with pytest.raises(ValueError):
        GPT(TINY)(torch.zeros(1, 17, dtype=torch.long))


def test_width_must_divide_into_heads():
    with pytest.raises(ValueError):
        build(n_head=3)  # 32 is not divisible by 3


def test_lm_head_tied():
    m = GPT(TINY)
    assert m.lm_head.weight is m.transformer.wte.weight


def test_state_dict_uses_gpt2_names():
    # Task 5 copies GPT-2's weights by these names, so nothing may be missing or extra.
    expected = {"lm_head.weight", "transformer.wte.weight", "transformer.wpe.weight"}
    expected |= {"transformer.ln_f.weight", "transformer.ln_f.bias"}
    for i in range(TINY.n_layer):
        for name in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj"):
            expected |= {f"transformer.h.{i}.{name}.weight", f"transformer.h.{i}.{name}.bias"}
    assert set(GPT(TINY).state_dict()) == expected


def test_gpt2_layer_settings():
    block = GPT(TINY).transformer.h[0]
    assert block.ln_1.eps == 1e-5
    assert block.mlp.act.approximate == "tanh"


def test_initial_weights():
    torch.manual_seed(0)
    m = GPT(MINI_CONFIG)  # big enough for the measured spread to be accurate
    block = m.transformer.h[0]
    residual_std = 0.02 / math.sqrt(2 * MINI_CONFIG.n_layer)
    for weight in (m.transformer.wte.weight, m.transformer.wpe.weight, block.attn.c_attn.weight):
        assert weight.std().item() == pytest.approx(0.02, rel=0.03)
    for weight in (block.attn.c_proj.weight, block.mlp.c_proj.weight):
        assert weight.std().item() == pytest.approx(residual_std, rel=0.03)
    for name, parameter in m.named_parameters():
        if name.endswith("bias"):
            assert torch.count_nonzero(parameter) == 0, name


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_dropout_only_in_train_mode(use_sdpa):
    m = build(dropout=0.5, use_sdpa=use_sdpa)
    x = torch.randint(0, 50, (2, 16))
    assert not torch.allclose(m.train()(x)[0], m(x)[0])  # random while training
    assert torch.equal(m.eval()(x)[0], m(x)[0])  # repeatable otherwise


def test_every_parameter_gets_a_gradient():
    m = build()
    x = torch.randint(0, 50, (2, 16))
    m(x, x)[1].backward()
    for name, parameter in m.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs().sum() > 0, name
