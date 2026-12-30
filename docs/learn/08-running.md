# 08. Running it: explain it back

Cover each answer, say it out loud in your own words, then check. The code is in
[`scripts/`](../../scripts) and
[`notebooks/01_train_mini.ipynb`](../../notebooks/01_train_mini.ipynb).

### 1. Why is the tokenizer trained on only 20 MB of the 2.2 GB?

Training a BPE tokenizer in pure Python is slow, and it does not need all the text. It only has
to find which pairs of tokens are common, and the stories are alike, so the pairs that are common
in the first 20 MB are very likely common everywhere. The finished tokenizer can still encode any
text, because it can always fall back to single bytes.

### 2. Why are the `.bin` files on Colab's disk, but the checkpoints on Drive?

Training reads small random pieces of the `.bin` files all the time, and Drive is slow at that.
Colab's own disk is fast, but it is wiped on disconnect. That is acceptable for the `.bin` files,
which can be made again from the same text and tokenizer. The checkpoints hold hours of training
and cannot be made again cheaply, so they go to Drive.

### 3. Colab disconnected at step 7,300. What happens when you Run all again?

The notebook downloads and prepares the data again, then `train.py` finds `last.pt` and resumes
from the last checkpoint: step 7,000, because one is saved every 500 steps. The checkpoint holds
the weights, the optimizer, the loss scaler and the random states, so the run continues with the
same batches it would have seen. Only the 300 steps after the checkpoint are done again.

### 4. How do you read the loss curve?

Both lines should fall quickly and then more slowly. The loss is the average surprise at the
correct next token: with 8192 tokens, random guessing gives about ln(8192) = 9.0. Train loss is
measured on stories the model learns from, validation loss on stories it never sees. If the two
stay close, the model is learning patterns. If train loss keeps falling while validation loss
rises, it is memorising (overfitting), and `best.pt` keeps the model from before that.

### 5. Why does the notebook run a 60-step test before the real run?

The automated tests run on a CPU, so 16-bit GPU training and resuming on a GPU are not covered by
them. Sixty steps with a stop in the middle tries both in a few minutes. Finding a fault there is
much cheaper than finding it hours into the real run.
