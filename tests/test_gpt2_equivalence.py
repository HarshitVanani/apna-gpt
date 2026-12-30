"""The headline proof: with GPT-2's weights, our hand-written model IS GPT-2.

Hugging Face's GPT2LMHeadModel is the reference. Both get the same token ids and must
give the same scores (logits) for every vocabulary token at every position.

All tests here are `slow`: they need the real weights (about 550 MB per copy).
"""

import pytest
import safetensors.torch
import torch
import transformers

from apna_gpt._download import GPT2_REVISION
from apna_gpt.generate import generate
from apna_gpt.load_gpt2 import fetch_gpt2_weights, load_gpt2
from apna_gpt.tokenizer import BPETokenizer, fetch_gpt2_tokenizer_files

PROMPTS = ["Hello, my name is", "The capital of France is", "नमस्ते"]


@pytest.fixture(scope="module")
def pair(gpt2_cache_dir):
    ours = load_gpt2(fetch_gpt2_weights(gpt2_cache_dir)).eval()
    # float32 and "eager" attention: the reference does the plain, exact maths.
    ref = transformers.GPT2LMHeadModel.from_pretrained(
        "openai-community/gpt2",
        revision=GPT2_REVISION,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    tok = BPETokenizer.from_gpt2(*fetch_gpt2_tokenizer_files(gpt2_cache_dir))
    return ours, ref, tok


@pytest.mark.slow
def test_logits_match_reference(pair):
    ours, ref, tok = pair
    for p in PROMPTS:
        x = torch.tensor([tok.encode(p)])
        with torch.no_grad():
            ours_logits, ref_logits = ours(x)[0], ref(x).logits
        assert ours_logits.shape == ref_logits.shape  # allclose alone would broadcast
        # rtol=0: the default would allow about 1e-3 on logits of size ~100.
        assert torch.allclose(ours_logits, ref_logits, rtol=0, atol=1e-4)


@pytest.mark.slow
def test_logits_match_on_a_full_context(pair):
    """All 1024 positions, so every position embedding and the whole causal mask are used."""
    ours, ref, _ = pair
    x = torch.randint(50257, (1, 1024), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        # float32 rounding builds up over long inputs: each implementation is a few 1e-4
        # away from the float64 answer, on logits of size ~100. Hence 1e-3, not 1e-4.
        assert torch.allclose(ours(x)[0], ref(x).logits, rtol=0, atol=1e-3)


@pytest.mark.slow
def test_greedy_text_matches_reference(pair):
    ours, ref, tok = pair
    ids = tok.encode(PROMPTS[0])
    mine = list(generate(ours, ids, 20, temperature=0))
    theirs = ref.generate(torch.tensor([ids]), max_new_tokens=20, do_sample=False,
                          pad_token_id=ref.config.eos_token_id)[0, len(ids):].tolist()
    assert mine == theirs


@pytest.fixture(scope="module")
def state(gpt2_cache_dir):
    """The real weight file as a {name: tensor} dict."""
    return safetensors.torch.load_file(fetch_gpt2_weights(gpt2_cache_dir))


@pytest.mark.slow
@pytest.mark.parametrize("change", ["drop:h.0.ln_1.weight", "add:h.0.extra"])
def test_missing_or_extra_keys_raise(state, tmp_path, change):
    sd = dict(state)  # a copy, so the shared dict is not changed
    op, key = change.split(":")
    if op == "drop":
        del sd[key]
    else:
        sd[key] = torch.zeros(1)
    safetensors.torch.save_file(sd, tmp_path / "bad.safetensors")
    with pytest.raises(KeyError, match=key):
        load_gpt2(tmp_path / "bad.safetensors")


@pytest.mark.slow
@pytest.mark.parametrize("key", ["wpe.weight", "h.11.mlp.c_fc.weight"])
def test_wrong_shape_raises(state, tmp_path, key):
    sd = dict(state)
    sd[key] = sd[key][:-1].clone()  # one row short
    safetensors.torch.save_file(sd, tmp_path / "bad.safetensors")
    with pytest.raises(ValueError, match=key):
        load_gpt2(tmp_path / "bad.safetensors")
