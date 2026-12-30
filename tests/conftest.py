"""Settings shared by the model, generation and training tests."""

from apna_gpt.model import GPTConfig

# A model small enough to build and run in milliseconds on a CPU.
TINY = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32)
