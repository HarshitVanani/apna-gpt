# Training: explain it back

Read `apna_gpt/train.py`, then answer each question aloud before opening the answer.

**1. Why does the learning rate warm up, and then follow a cosine curve down?**

At the start the weights are random and AdamW has seen very few gradients, so
its idea of each weight's typical gradient is unreliable. Large steps then can
wreck the model. Warmup raises the rate in a straight line over `warmup_iters`
steps. After that the cosine curve lowers it smoothly to `min_lr`: big steps
early to make progress, small steps late to settle into a good spot. The curve
is stretched over `max_iters`, so `stop_after` does not change it.

**2. Why does weight decay apply only to some 2-D weights?**

Weight decay shrinks a weight a little at every step, which discourages the
model from relying on very large numbers and so reduces overfitting. That makes
sense for the matrices that multiply the data. Biases and LayerNorm scales are
few and only shift or rescale values; pulling them to zero does not help.
Embeddings are 2-D too, but we chose not to decay them: each row is the
description of one token or position (a lookup, not a multiplication of the
input). This is a design choice, not a rule. nanoGPT, for example, does decay
`wte` and `wpe`; both are used in practice. The output layer shares the token
embedding's matrix, so it is not decayed either.

**3. What does gradient clipping do?**

All the gradients together form one long vector. If its length is more than
`grad_clip`, every gradient is scaled down by the same factor, so the direction
stays and only the step gets shorter. One unusual batch then cannot throw the
weights far away.

**4. What is mixed precision, and why does fp16 need a `GradScaler` but bf16 not?**

Most of the maths is done with 16-bit numbers, which is faster and uses less
memory, while the weights stay 32-bit. fp16 cannot hold very small numbers, so
tiny gradients become zero. The scaler multiplies the loss by a large number
before `backward`, then divides the gradients by it before clipping and
stepping. If a gradient overflows to infinity, it skips that step and uses a
smaller number next time. bf16 has about the same range as fp32, so it needs
none of this. Colab's T4 has no fast bf16, so it uses fp16.

**5. Why is a checkpoint written to `last.pt.tmp` and then renamed?**

Writing a file takes time. If Colab disconnects halfway and we were writing
straight into `last.pt`, the old checkpoint would already be gone and the new
one would be incomplete. So we write the `.tmp` file first and then call
`os.replace`, which swaps the names in one indivisible step: `last.pt` is always
either the whole old file or the whole new one. (On Google Drive this promise is
weaker than on a normal disk. `best.pt` is a second copy of the weights, though
training cannot resume from it.)
