"""Load OpenAI's GPT-2 small weights into our own GPT class.

GPT-2's file and our model describe the same network, with two differences:

1. Names: the file says "h.0.attn.c_attn.weight", our model says
   "transformer.h.0.attn.c_attn.weight".
2. Layout: GPT-2 was written with "Conv1D" layers, which store a weight as
   (inputs, outputs). nn.Linear stores (outputs, inputs). So the weights of those
   layers must be transposed.

`tests/test_gpt2_equivalence.py` proves the result matches Hugging Face's GPT-2.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import safetensors.torch

from apna_gpt._download import download_verified
from apna_gpt.model import GPT, GPT2_CONFIG

GPT2_WEIGHTS_SHA256 = "248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707"

# The layers GPT-2 stored as Conv1D. Only their weight matrices need transposing.
CONV1D_WEIGHTS = ("attn.c_attn.weight", "attn.c_proj.weight",
                  "mlp.c_fc.weight", "mlp.c_proj.weight")


def fetch_gpt2_weights(cache_dir: Path) -> Path:
    """Return the path of GPT-2's model.safetensors, downloading it if needed (~550 MB)."""
    name = "model.safetensors"
    return download_verified(name, Path(cache_dir) / name, GPT2_WEIGHTS_SHA256)


def load_gpt2(weights_path: Path) -> GPT:
    """Build GPT-2 small and fill it with the weights in `weights_path`.

    Raises KeyError naming any missing or unexpected weight, and ValueError if a
    weight has the wrong shape. Nothing is copied unless everything is right.
    """
    model = GPT(dataclasses.replace(GPT2_CONFIG))  # a copy: callers may change model.config
    state = safetensors.torch.load_file(weights_path)

    # GPT-2 saved its causal mask in the file. We build our own, so drop those.
    for i in range(GPT2_CONFIG.n_layer):
        state.pop(f"h.{i}.attn.bias", None)
        state.pop(f"h.{i}.attn.masked_bias", None)

    # What the file must hold: every weight of our model, under GPT-2's name.
    # lm_head is not in the file, because it is the same matrix as wte (tied).
    targets = {
        name.removeprefix("transformer."): tensor
        for name, tensor in model.state_dict().items()
        if name != "lm_head.weight"
    }
    missing = sorted(targets.keys() - state.keys())
    unexpected = sorted(state.keys() - targets.keys())
    if missing or unexpected:
        raise KeyError(f"wrong weight file: missing {missing}, unexpected {unexpected}")

    for name, target in targets.items():
        tensor = state[name]
        if name.endswith(CONV1D_WEIGHTS):
            tensor = tensor.t()  # (inputs, outputs) -> (outputs, inputs)
        if tensor.shape != target.shape:  # checked first: copy_ would silently broadcast
            raise ValueError(
                f"{name}: shape is {tuple(tensor.shape)}, expected {tuple(target.shape)}"
            )
        state[name] = tensor

    # `targets` shares memory with the model, so copying into it fills the model.
    # Filling wte also fills lm_head, since they are one and the same matrix.
    for name, target in targets.items():
        target.copy_(state[name])
    return model.eval()
