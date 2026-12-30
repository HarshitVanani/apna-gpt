# 05. GPT-2 weights and the equivalence proof: explain it back

Cover each answer, say it out loud in your own words, then check. The code is in
[`apna_gpt/load_gpt2.py`](../../apna_gpt/load_gpt2.py) and
[`tests/test_gpt2_equivalence.py`](../../tests/test_gpt2_equivalence.py).

### 1. Why do some of GPT-2's weights have to be transposed?

A linear layer multiplies by a table of weights, and there are two ways to lay that table out.
GPT-2 was written with `Conv1D` layers, which store it as (inputs, outputs). PyTorch's
`nn.Linear` stores it as (outputs, inputs). The numbers are the same, only rows and columns are
swapped. The trap: `attn.c_proj` is square (768 x 768), so forgetting to transpose it gives no
shape error. The model loads happily and is silently wrong. Only comparing outputs catches it.

### 2. Why does matching logits prove that our model is correct?

The logits are the last thing the model computes: 50257 numbers at every position. To get them
right, every earlier step has to be right too (embeddings, causal mask, attention, GELU,
LayerNorm, residual connections, tied output layer). It is practically impossible for a bug to
produce the same millions of numbers by luck. Matching generated text alone is weaker, because
it only checks which token scored highest. The limit: it proves the forward pass on the inputs
we tried, with GPT-2's settings. It says nothing about dropout or training.

### 3. What does the tolerance mean, and why not demand exact equality?

Computers store decimals with limited precision (`float32` keeps about 7 digits), so doing the
same maths in a different order rounds differently. `torch.allclose(a, b, atol, rtol)` passes
when every difference is at most `atol + rtol * |b|`. Note that `rtol` is not zero by default
(1e-5), so for a logit near 100 it allows about 0.001 on top of `atol`. On our short prompts the
largest difference was about 0.00007. On a full 1024-token input it was about 0.0002. Run both
models in `float64` (about 16 digits) and the difference drops to about 0.0000000000003, which
shows the gap is rounding and not a bug.

### 4. Why pin a SHA-256 hash and a commit id for the downloaded files?

A SHA-256 is a fingerprint of a file: change one byte and it changes completely. Checking it
catches a download that was cut off, damaged or swapped by someone else, before the file is used.
The commit id in the URL means we always ask for the same version of the repository, even if its
`main` branch is updated later. The hash proves what we got; the commit id keeps what we ask for
from changing.

### 5. Why is the file checked for missing and extra weights before anything is copied?

If a weight were missing and we carried on, that layer would keep its random starting values and
the model would produce nonsense with no error. An extra weight means the file is not the model
we think it is. Failing early, with the weight's name, is far easier to debug than bad text.
