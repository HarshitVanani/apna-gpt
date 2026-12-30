"""A GPT: a decoder-only transformer, written from scratch.

The model reads token ids and, at every position, scores every token in the
vocabulary as the possible next one.

    ids -> token embedding + position embedding
        -> n_layer blocks, each: attention (tokens look back at earlier tokens)
                                 then MLP (each token is processed on its own)
        -> final LayerNorm -> scores ("logits") over the vocabulary

The layout and the submodule names follow GPT-2, so GPT-2's weights can be
loaded into this same class.

Shape letters used in the comments: B = batch size, T = number of tokens,
C = n_embd (width), H = n_head, D = C / H (width of one head), V = vocab_size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class GPTConfig:
    """The numbers that decide a model's size and behaviour."""

    vocab_size: int  # how many different tokens exist
    block_size: int  # longest sequence the model can read (context length)
    n_layer: int  # number of transformer blocks
    n_head: int  # attention heads per block
    n_embd: int  # width: numbers used to describe each token
    dropout: float = 0.0  # chance of zeroing a value while training (fights overfitting)
    use_sdpa: bool = False  # True: PyTorch's fused attention; False: our own maths


# Apna GPT Mini, trained from zero.
MINI_CONFIG = GPTConfig(vocab_size=8192, block_size=256, n_layer=6, n_head=6, n_embd=384)
# GPT-2 small; these must match OpenAI's weights exactly.
GPT2_CONFIG = GPTConfig(vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768)


class CausalSelfAttention(nn.Module):
    """Lets each token gather information from itself and the tokens before it."""

    def __init__(self, config: GPTConfig):
        super().__init__()  # set up nn.Module so it can track weights
        if config.n_embd % config.n_head != 0:  # each head needs an equal, whole share
            raise ValueError(f"n_embd {config.n_embd} is not divisible by n_head {config.n_head}")
        self.n_head = config.n_head  # H
        self.dropout = config.dropout  # kept as a number for the SDPA path
        self.use_sdpa = config.use_sdpa  # which attention path to run
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd)  # makes Q, K, V in one go
        self.c_proj = nn.Linear(config.n_embd, config.n_embd)  # mixes the heads' results
        self.attn_dropout = nn.Dropout(config.dropout)  # drops some attention weights
        self.resid_dropout = nn.Dropout(config.dropout)  # drops some of the output
        # Lower-triangular True/False table: row i (a token) may see columns 0..i only.
        ones = torch.ones(config.block_size, config.block_size, dtype=torch.bool)
        # A buffer moves with the model (e.g. to GPU) but is not learned or saved.
        self.register_buffer("mask", torch.tril(ones), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, tokens, width
        q, k, v = self.c_attn(x).split(C, dim=-1)  # query, key, value: each (B, T, C)
        # Cut C into H heads of size D and move heads next to batch: (B, H, T, D).
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.use_sdpa:  # fast path: same maths, done by PyTorch
            dropout_p = self.dropout if self.training else 0.0  # this function ignores eval()
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p, is_causal=True)
        else:  # our own path, step by step
            # How well each query matches each key: (B, H, T, T). Dividing by sqrt(D)
            # keeps the scores small, so softmax does not collapse onto one token.
            scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
            # Future positions get -inf, which softmax turns into a weight of exactly 0.
            scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))
            weights = self.attn_dropout(F.softmax(scores, dim=-1))  # each row sums to 1
            out = weights @ v  # weighted average of the values: (B, H, T, D)
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # glue the heads back together
        return self.resid_dropout(self.c_proj(out))  # mix heads, then dropout


class MLP(nn.Module):
    """A small two-layer network applied to every token separately."""

    def __init__(self, config: GPTConfig):
        super().__init__()  # set up nn.Module
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)  # widen 4x (GPT-2's choice)
        self.act = nn.GELU(approximate="tanh")  # non-linearity; the tanh form GPT-2 used
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)  # narrow back to C
        self.dropout = nn.Dropout(config.dropout)  # drops some of the output

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.act(self.c_fc(x))))  # widen, bend, narrow


class Block(nn.Module):
    """One transformer layer: attention, then MLP, each added onto its input."""

    def __init__(self, config: GPTConfig):
        super().__init__()  # set up nn.Module
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=1e-5)  # normalise before attention
        self.attn = CausalSelfAttention(config)  # tokens share information
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=1e-5)  # normalise before the MLP
        self.mlp = MLP(config)  # each token processes what it gathered

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))  # "x +" is the residual (shortcut) connection
        x = x + self.mlp(self.ln_2(x))  # pre-norm: normalise inside the branch only
        return x


class GPT(nn.Module):
    """The whole model: embeddings, a stack of blocks, and the output layer."""

    def __init__(self, config: GPTConfig):
        super().__init__()  # set up nn.Module
        self.config = config  # remembered for later use (e.g. cropping prompts)
        self.transformer = nn.ModuleDict(  # the "transformer." part of GPT-2's weight names
            {
                "wte": nn.Embedding(config.vocab_size, config.n_embd),  # one vector per token
                "wpe": nn.Embedding(config.block_size, config.n_embd),  # one per position
                "h": nn.ModuleList(Block(config) for _ in range(config.n_layer)),  # blocks
                "ln_f": nn.LayerNorm(config.n_embd, eps=1e-5),  # final normalisation
            }
        )
        self.drop = nn.Dropout(config.dropout)  # applied to the summed embeddings
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  # C -> V scores
        # Weight tying: the input embedding and output layer are one and the same matrix.
        self.lm_head.weight = self.transformer.wte.weight

        self.apply(self._init_weights)  # visit every submodule and set starting weights
        # Each block adds two branches onto the running value, 2 * n_layer additions in
        # all. Starting their last layers smaller stops the total growing with depth.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.transformer.h:  # overwrite the two output layers of each block
            nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=residual_std)
            nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=residual_std)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """GPT-2's starting values: small random weights and zero biases."""
        if isinstance(module, (nn.Linear, nn.Embedding)):  # LayerNorm keeps its 1s and 0s
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:  # lm_head has none
            nn.init.zeros_(module.bias)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Return (logits, loss) for token ids `idx` of shape (B, T).

        `targets` holds, for every position, the id that should come next. A target
        of -100 is left out of the loss. Without targets the loss is None.
        """
        T = idx.size(1)  # number of tokens in each sequence
        if T > self.config.block_size:  # there is no position embedding beyond this
            raise ValueError(f"sequence length {T} exceeds block_size {self.config.block_size}")
        positions = torch.arange(T, device=idx.device)  # 0, 1, ..., T-1
        # What the token is, plus where it is: (B, T, C).
        x = self.drop(self.transformer.wte(idx) + self.transformer.wpe(positions))
        for block in self.transformer.h:  # run the blocks one after another
            x = block(x)
        logits = self.lm_head(self.transformer.ln_f(x))  # (B, T, V)
        loss = None  # nothing to compare against when generating text
        if targets is not None:
            # Cross-entropy wants a flat list: (B*T, V) scores against (B*T,) answers.
            loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=-100)
        return logits, loss

    def num_params(self) -> int:
        """Count learned numbers; parameters() lists a tied weight only once."""
        return sum(p.numel() for p in self.parameters())
