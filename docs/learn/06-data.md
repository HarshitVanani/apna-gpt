# 06. Preparing the data: explain it back

Cover each answer, say it out loud in your own words, then check. The code is in
[`apna_gpt/data.py`](../../apna_gpt/data.py).

### 1. Why are the tokens stored as `uint16`, and when would that break?

`uint16` is an unsigned 16-bit number: 2 bytes, holding 0 to 65535. Our ids fit (Mini has 8192
tokens, GPT-2 has 50257), and the file is half the size of one using 4-byte numbers. With more
than 65536 tokens the larger ids would not fit, so `prepare_tinystories` refuses before it
writes anything. `get_batch` converts to `int64` later, because that is what PyTorch's embedding
lookup expects.

### 2. What is a memmap, and why use one?

A memory map lets a file be indexed like an array while it stays on disk. The operating system
reads only the parts we touch and can drop them again when memory is needed. Opening the file
takes no time, and a data set can be bigger than RAM. For the same reason the raw text is read
line by line while it is tokenized, and never all at once.

### 3. Why is there a separator token after every story?

All the stories are glued into one long row of numbers. Without a marker the model would see the
end of one story running into the start of the next, and would learn that a story about a frog
can suddenly become one about a kite. With `<|endoftext|>` it learns where stories end, so it can
also end one itself when generating. It is added as a special id by our code: if a story contains
those characters as ordinary text, they stay ordinary text.

### 4. Why are the targets the inputs shifted by one?

The model's job is to predict the next token. For the tokens `[A, B, C, D]` the inputs are
`[A, B, C]` and the targets are `[B, C, D]`: after `A` comes `B`, after `A B` comes `C`, after
`A B C` comes `D`. So one window of `block_size + 1` tokens gives `block_size` training examples
at once. The causal mask stops the model from looking ahead at the answer.

### 5. Why does the number of workers not change the output file?

Each worker process tokenizes different stories at the same time, and they finish in any order.
`imap` still hands the results back in the order the stories went in, so the file is identical.
That matters because the same input then gives the same data on your Windows laptop and on Colab.
