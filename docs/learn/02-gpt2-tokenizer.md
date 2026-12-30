# 02. GPT-2's tokenizer: explain it back

Cover each answer, say it out loud in your own words, then check. The code is
`fetch_gpt2_tokenizer_files` and `BPETokenizer.from_gpt2` in
[`apna_gpt/tokenizer.py`](../../apna_gpt/tokenizer.py).

### 1. Why can't we train our own tokenizer and use it with GPT-2's weights?

GPT-2 learned one row of its embedding table for each token id. Id 15496 means "Hello" only
because that is what it meant during GPT-2's training. A different tokenizer would look up the
wrong rows, so the model would read nonsense. The ids must match exactly, which is why the
tests compare every one of them with `tiktoken`.

### 2. What is the `bytes_to_unicode` table, and why does "Ġ" appear in the files?

GPT-2's files are text, but tokens are raw bytes, and some bytes (space, newline, half of a
Hindi character) cannot be written as readable text. So each of the 256 bytes gets its own
printable character. Printable bytes stay as they are; the other 68 are moved to U+0100 and
up. A space becomes "Ġ". To load the files we invert the table and get the bytes back.

### 3. Byte tokens are ids 0-255 in our trained tokenizer. Why does loading GPT-2 still work?

GPT-2 numbers them differently: "!" (byte 33) is id 0. The tokenizer never assumes that a
byte's value is its id. It builds a byte-to-id table from `vocab` and starts encoding from
that table.

### 4. Why check a SHA-256 hash after downloading?

The hash is a fingerprint of the exact file we tested. If a download is cut off, or the file
on the server is changed, the fingerprint differs and we stop with an error instead of
producing wrong token ids without any warning. We write to a temporary name and rename it
afterwards, so a half-written file never has the real name.

### 5. Where do 50257 tokens come from?

256 single bytes, plus 50,000 learned merges, plus one special token, `<|endoftext|>`.
