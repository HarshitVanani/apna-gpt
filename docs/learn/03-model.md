# 03. The GPT model: explain it back

Cover each answer, say it out loud in your own words, then check. The code is in
[`apna_gpt/model.py`](../../apna_gpt/model.py).

### 1. Why divide the attention scores by √d_head?

A score is a dot product of a query and a key, which adds up `d_head` numbers. If those
numbers are independent with variance 1, the sum has variance `d_head`, so scores grow as
heads get wider. Softmax of large scores puts almost all the weight on one token, and its
gradient becomes almost zero, so learning stalls. Dividing by √d_head brings the variance
back to about 1.

### 2. Why the causal mask?

The model is trained to predict the next token at every position at once. If position 3 could
see token 4, it would just copy the answer, the training loss would look great, and generation
would fail because the future does not exist yet. The mask sets future scores to `-inf`, which
softmax turns into a weight of exactly 0.

### 3. Why residual connections (`x = x + attn(ln_1(x))`)?

Each branch only has to learn a change to `x`, not rebuild it. During backpropagation the `+`
also passes the gradient straight back to earlier layers, so a deep stack can still be trained.
We start the last layer of each branch with smaller weights so that the running sum does not
grow as layers are added.

### 4. Why tie the output layer to the token embedding?

Both matrices are `vocab_size × n_embd`: one turns a token into a vector, the other scores how
well a vector matches each token. Sharing one matrix saves parameters: untied, Mini would
need about 3.1M more (17.0M instead of 13.9M) and GPT-2 about 38.6M more. GPT-2 was trained
this way, so loading its weights needs it too.

### 5. Why does attention need position embeddings, and what are the heads for?

Attention by itself does not know the order of the tokens it looks at, so we add a learned
vector for each position to each token's vector. Several heads let the model look for several
kinds of relationship at the same time, each in its own `d_head`-sized slice. The cost is
about the same as one full-width head.
