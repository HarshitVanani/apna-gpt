# 04. Streaming generation: explain it back

Cover each answer, say it out loud in your own words, then check. The code is in
[`apna_gpt/generate.py`](../../apna_gpt/generate.py).

### 1. What does temperature do to the next-token choice?

The model gives a score to every token. Dividing the scores by the temperature before softmax
changes how peaked the probabilities are. Below 1 makes the top token dominate. Above 1 spreads
the probability out, so unlikely tokens get picked more often. At 0 we skip sampling entirely
and take the argmax, which is greedy decoding and always gives the same text for the same prompt.

### 2. What is the difference between top-k and top-p?

Top-k keeps a fixed number of tokens, whatever the model thinks. Top-p keeps as many tokens as
it takes to reach a probability mass, so the set grows when the model is unsure and shrinks when
it is confident. Top-k can keep junk tokens when the model is sure, and can cut off good options
when it is not. Top-p adapts to the situation, which is why it is the more common choice.

### 3. Why do we crop the context to the last `block_size` tokens?

The position embeddings only exist for `block_size` positions, so the model cannot read a longer
sequence. A prompt that is too long would crash the forward pass. Keeping the most recent tokens
is the sensible choice, because the next token depends most on what came just before. The crop
happens on every step, so generation can keep going past the limit.

### 4. Why stream the tokens instead of returning the whole text at once?

Generation takes a while, and a person waiting for a full answer sees nothing until it ends.
Yielding each token as soon as it is chosen lets the chat page show words as they arrive. The
caller can also stop early by closing the generator, so the code restores the train/eval mode
inside `finally`: it happens when the generator finishes or is closed. While it is paused
mid-stream, the model stays in eval mode.
