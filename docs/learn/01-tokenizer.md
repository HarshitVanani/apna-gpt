# 01. Tokenizer: explain it back

Cover each answer, say it out loud in your own words, then check. The code is in
[`apna_gpt/tokenizer.py`](../../apna_gpt/tokenizer.py).

### 1. Why start from bytes instead of characters or words?

UTF-8 turns any text into bytes, and there are only 256 possible byte values. So the
starting vocabulary is small and fixed, and nothing is ever "unknown": Hindi, Gujarati,
emoji or a brand-new word can always be encoded. A word-level vocabulary would be huge and
would still miss words. A character-level one would have to list every Unicode character in
advance, and the token sequences would be long.

### 2. What does BPE training actually do?

It counts every pair of neighbouring tokens, merges the most frequent pair into a new token,
and repeats until the vocabulary is full. 256 bytes, plus the learned merges, plus the special
tokens gives `vocab_size`. On a tie the smallest pair wins, so the same text always gives the
same tokenizer.

### 3. Why must encoding apply merges in the order they were learned?

A later merge is often built from the result of an earlier one (`th` must exist before `the`
can). So at each step we apply the pair with the lowest rank (learned earliest). This
reproduces what training did.

### 4. Why is `<|endoftext|>` typed by a user not turned into the special token?

The special token tells the model that a text has ended. If typed text could create it, a user
could fake the end of the model's turn (a form of prompt injection). So `encode` treats it as
plain characters unless the calling code explicitly passes `allowed_special`.

### 5. Why do we need `StreamDecoder`? Why not decode each token by itself?

One character can take several bytes (`🙂` takes four), and those bytes can land in different
tokens. Decoding a token alone would then print `�`. `StreamDecoder` holds back incomplete
bytes until the rest of the character arrives.
