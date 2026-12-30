"""Streaming text generation: turn a trained GPT into one token at a time.

Each step does the same four things:

    1. Look at the tokens so far (cropped to the last block_size tokens).
    2. Ask the model for a score for every token in the vocabulary.
    3. Choose one token from those scores (greedy, or sampled with the knobs below).
    4. Yield it straight away, so the caller can print it while the rest is computed.

Knobs that shape the choice:
    temperature  0 always picks the top token. Above 1 makes choices more random,
                 below 1 makes them more confident.
    top_k        keep only the k highest-scoring tokens, then sample among them.
    top_p        keep the smallest set of top tokens whose probabilities add up to
                 at least top_p (nucleus sampling), then sample among them.
"""

from __future__ import annotations

from collections.abc import Iterator

import torch
from torch.nn import functional as F

from apna_gpt.model import GPT


def generate(
    model: GPT,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    stop_ids: frozenset[int] = frozenset(),
    seed: int | None = None,
) -> Iterator[int]:
    """Yield up to `max_new_tokens` new token ids, one at a time.

    Stops early, without yielding it, if the model picks a token in `stop_ids`.
    Settings are checked on the first `next()`, because this is a generator.
    """
    # Check the settings first, so a bad value fails before any work is done.
    if not prompt_ids:
        raise ValueError("prompt_ids must not be empty")
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if top_k is not None and top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if top_p is not None and not (0 < top_p <= 1):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    device = next(model.parameters()).device  # the model's device, e.g. "cpu" or "cuda"
    block_size = model.config.block_size  # the most tokens the model can read at once

    # A private random generator, so sampling never touches torch's global RNG.
    rng = torch.Generator(device=device)
    if seed is None:
        rng.seed()  # a fresh, non-fixed seed each time (a bare Generator is fixed)
    else:
        rng.manual_seed(seed)

    # Generation should run in eval mode (no dropout). Remember the old mode so we
    # can put it back. try/finally also runs if the caller stops early and closes us.
    was_training = model.training
    model.eval()
    try:
        context = list(prompt_ids)  # every token so far, prompt included
        for _ in range(max_new_tokens):
            # Only the last block_size tokens fit in the model, so crop a long prompt.
            window = torch.tensor([context[-block_size:]], dtype=torch.long, device=device)
            # no_grad saves memory. It is switched off again before the yield below,
            # so it does not leak into the caller's code while we are paused.
            with torch.no_grad():
                logits, _ = model(window)  # (1, T, V)
                scores = logits[0, -1]  # the scores for the next token only: (V,)
                next_id = _pick(scores, temperature, top_k, top_p, rng)
            if next_id in stop_ids:
                return  # a stop token ends the text and is never yielded
            context.append(next_id)
            yield next_id
    finally:
        model.train(was_training)  # restore the mode the caller had


def _pick(
    scores: torch.Tensor,
    temperature: float,
    top_k: int | None,
    top_p: float | None,
    rng: torch.Generator,
) -> int:
    """Choose one token id from a (V,) vector of scores."""
    if temperature == 0:
        return int(torch.argmax(scores))  # greedy: always the single best token

    scores = scores / temperature  # below 1 sharpens the choice, above 1 flattens it

    if top_k is not None:
        k = min(top_k, scores.numel())  # cannot keep more tokens than exist
        top_idx = torch.topk(scores, k).indices  # ids of the k best tokens
        # Everything outside those k ids becomes -inf, so softmax gives it weight 0.
        filtered = torch.full_like(scores, float("-inf"))
        filtered[top_idx] = scores[top_idx]
        scores = filtered

    probs = F.softmax(scores, dim=-1)  # turn scores into probabilities that sum to 1

    if top_p is not None:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        # Mass of all the tokens ranked above this one. A token is kept while that mass
        # is still below top_p, so the kept set is the smallest one reaching top_p.
        # The top token has nothing above it, so it is always kept.
        mass_before = torch.cumsum(sorted_probs, dim=-1) - sorted_probs
        sorted_probs = sorted_probs.masked_fill(mass_before >= top_p, 0.0)
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum()  # re-normalise so the kept probabilities sum to 1

    return int(torch.multinomial(probs, num_samples=1, generator=rng))
