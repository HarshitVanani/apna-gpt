# Apna GPT Part 1 — Python Core Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A hand-written GPT in PyTorch (tokenizer, model, generation, training), proven correct against GPT-2, and ready to train Apna GPT Mini on Colab.

**Architecture:** One Python package `apna_gpt/`, with one file per piece. The same `GPT` class serves the 14M Mini model (trained from zero) and GPT-2 small (weights loaded). Correctness is proven by a test that matches Hugging Face's GPT-2 logits.

**Tech Stack:** Python 3.12, PyTorch, NumPy, `regex`, `safetensors`; tests use pytest, plus `tiktoken` and `transformers` (test-only reference implementations).

**Spec:** `apna_gpt_design.md`

**Later plans (not in this one):** Part 2 instruction fine-tuning + evaluation (Model B); Part 3 export + browser engine + equivalence tests; Part 4 chat website + deployment.

## Global Constraints

- Python 3.12; runtime deps limited to `torch>=2.4`, `numpy`, `regex`, `safetensors`.
- `transformers` and `tiktoken` are **test-only**: no file in `apna_gpt/` may import them (enforced by a test in Task 1).
- Mini config exactly: `vocab_size=8192, block_size=256, n_layer=6, n_head=6, n_embd=384`.
- GPT-2 config exactly: `vocab_size=50257, block_size=1024, n_layer=12, n_head=12, n_embd=768`.
- GPT-2 layout: pre-norm blocks, GELU (tanh approximation), LayerNorm eps 1e-5, biases on, lm_head tied to token embedding.
- Mini dataset: TinyStoriesV2-GPT4 (CDLA-Sharing-1.0). Credit it in the README.
- Code licence MIT. No secrets or tokens in Git.
- Paths via `pathlib`; everything must run on Windows (dev) and Linux (Colab, CI).
- Claude writes the code; at the end of each task, add 3–5 "explain it back" questions for Harshit to `docs/learn/<task>.md`.

## Review Focus

1. **Colab disconnects in the middle of saving a checkpoint.** Resuming must still work: write to a temp file, then `os.replace`. Tested in Task 7.
2. **Hindi, Gujarati or emoji text, streamed token by token.** A multi-byte character can be split across tokens, so streaming must never print `�` mid-character, and the final text must match. Tested in Task 1 (`StreamDecoder`).
3. **A prompt longer than the model's context.** Generation crops it to the last `block_size` tokens instead of crashing. Tested in Task 4.
4. **User text containing `<|endoftext|>` literally.** It is encoded as plain text, never as the special token, so a user can't end the model's turn. Tested in Task 1.
5. **Loss turns NaN or inf during training.** Training stops with a clear error and keeps the last good checkpoint. Tested in Task 7.

## File Structure

```
pyproject.toml                 package + deps + pytest markers
.github/workflows/ci.yml       lint, fast tests, slow tests, pip-audit, gitleaks
apna_gpt/__init__.py
apna_gpt/tokenizer.py          byte-level BPE: train, encode, decode, save/load, GPT-2 files, StreamDecoder
apna_gpt/model.py              GPTConfig, attention, MLP, Block, GPT
apna_gpt/generate.py           streaming sampling
apna_gpt/load_gpt2.py          GPT-2 safetensors → our GPT
apna_gpt/data.py               TinyStories → uint16 .bin files; batch sampling
apna_gpt/train.py              TrainConfig, lr schedule, checkpoints, train loop
scripts/train_tokenizer.py, scripts/prepare_data.py, scripts/train.py   CLIs
notebooks/01_train_mini.ipynb  Colab notebook calling the CLIs
tests/...                      one test file per module
docs/learn/*.md                explain-it-back questions
```

---

### Task 1: Project setup + byte-level BPE tokenizer

**Files:**
- Create: `pyproject.toml`, `.github/workflows/ci.yml`, `.gitignore`, `LICENSE` (MIT), `apna_gpt/__init__.py`, `apna_gpt/tokenizer.py`
- Test: `tests/test_tokenizer.py`, `tests/test_no_library_model_code.py`

**Interfaces:**
- Produces:
  - `GPT2_SPLIT_PATTERN: str`, the GPT-2 pre-tokenization regex
  - `class BPETokenizer`
    - `@classmethod train(cls, text: str, vocab_size: int, special_tokens: list[str]) -> BPETokenizer`
    - `encode(self, text: str, allowed_special: Literal["none","all"] | set[str] = "none") -> list[int]`
    - `decode_bytes(self, ids: list[int]) -> bytes`
    - `decode(self, ids: list[int]) -> str` (UTF-8, `errors="replace"`)
    - `save(self, path: Path) -> None`, `@classmethod load(cls, path: Path) -> BPETokenizer` (JSON)
    - `vocab_size: int`, `special_ids: dict[str, int]`
  - `class StreamDecoder(tokenizer)` with `push(token_id: int) -> str` and `flush() -> str`

- [ ] **Step 1: Set up the package and CI.** `pyproject.toml` with deps from Global Constraints, a `[test]` extra (`pytest`, `tiktoken`, `transformers`, `ruff`), and the pytest marker `slow`. CI jobs: `ruff check`, `pytest -m "not slow"`, `pytest -m slow` (with the Hugging Face cache cached), `pip-audit`, `gitleaks`.
- [ ] **Step 2: Write the failing tests**

```python
CORPUS = "the cat sat on the mat. the cat ate. नमस्ते दुनिया. કેમ છો? 🙂 " * 20

def tok():
    return BPETokenizer.train(CORPUS, vocab_size=300, special_tokens=["<|endoftext|>"])

def test_vocab_size_exact():
    assert tok().vocab_size == 300

def test_special_token_gets_last_id():
    assert tok().special_ids["<|endoftext|>"] == 299

@pytest.mark.parametrize("s", ["", "hello", "नमस्ते", "કેમ છો?", "🙂🙂", "\n\t  x", "never seen 字"])
def test_roundtrip(s):
    t = tok(); assert t.decode(t.encode(s)) == s

def test_training_is_deterministic():
    assert tok().encode(CORPUS) == tok().encode(CORPUS)

def test_merges_compress():
    t = tok(); assert len(t.encode(CORPUS)) < len(CORPUS.encode()) / 2

def test_literal_special_text_is_not_special():
    t = tok(); ids = t.encode("a <|endoftext|> b")
    assert t.special_ids["<|endoftext|>"] not in ids
    assert t.decode(ids) == "a <|endoftext|> b"

def test_special_allowed_when_asked():
    t = tok(); assert t.encode("<|endoftext|>", allowed_special="all") == [299]

def test_save_load_identical(tmp_path):
    t = tok(); t.save(tmp_path / "t.json"); u = BPETokenizer.load(tmp_path / "t.json")
    assert u.encode(CORPUS) == t.encode(CORPUS)

def test_stream_decoder_never_splits_characters():
    t = tok(); ids = t.encode("नमस्ते 🙂")
    sd = StreamDecoder(t); parts = [sd.push(i) for i in ids] + [sd.flush()]
    assert "".join(parts) == "नमस्ते 🙂" and all("\ufffd" not in p for p in parts)

def test_vocab_smaller_than_bytes_rejected():
    with pytest.raises(ValueError): BPETokenizer.train("x", vocab_size=100, special_tokens=[])
```

`tests/test_no_library_model_code.py`: read every `apna_gpt/*.py` and assert that neither `import transformers`/`from transformers` nor `tiktoken` appears.

- [ ] **Step 3: Run and confirm they fail.** Run: `pytest tests/test_tokenizer.py -v`. Expected: FAIL, `ImportError`.
- [ ] **Step 4: Implement `apna_gpt/tokenizer.py`.**
  - Pre-tokenize with `regex.findall(GPT2_SPLIT_PATTERN, text)`; ids 0–255 are raw bytes.
  - Training repeatedly merges the most frequent adjacent pair. Count pairs over unique chunks weighted by frequency, and break ties by the smallest pair `(a, b)` so results are deterministic.
  - Encoding applies merges by lowest rank and caches each chunk → ids in a dict (TinyStories repeats chunks heavily).
  - Special tokens are split out first, only when allowed.
  - `StreamDecoder` wraps `codecs.getincrementaldecoder("utf-8")(errors="replace")`.
- [ ] **Step 5: Run the tests.** Run: `pytest -m "not slow" -v`. Expected: all PASS; `ruff check .` clean.
- [ ] **Step 6: Commit.** `git commit -m "Add byte-level BPE tokenizer and project setup"`

### Task 2: Load GPT-2's tokenizer files

**Files:**
- Modify: `apna_gpt/tokenizer.py`
- Test: `tests/test_tokenizer_gpt2.py` (marked `slow`: downloads the files)

**Interfaces:**
- Consumes: `BPETokenizer` from Task 1.
- Produces: `@classmethod from_gpt2(cls, encoder_json: Path, vocab_bpe: Path) -> BPETokenizer` with `vocab_size == 50257`, `special_ids == {"<|endoftext|>": 50256}`, and token ids identical to GPT-2's. Also `fetch_gpt2_tokenizer_files(cache_dir: Path) -> tuple[Path, Path]` (downloads `encoder.json` and `vocab.bpe` from the `openai-community/gpt2` Hugging Face repo, then verifies their SHA-256 against constants pinned in the code).

- [ ] **Step 1: Write the failing test**

```python
TEXTS = ["Hello, world!", "  leading spaces", "I'm here—don't panic.", "नमस्ते 🙂",
         "<|endoftext|> as text", "numbers 1234567", "x" * 500, ""]

@pytest.mark.slow
def test_matches_tiktoken_gpt2(tmp_path):
    enc, bpe = fetch_gpt2_tokenizer_files(tmp_path)
    ours = BPETokenizer.from_gpt2(enc, bpe); ref = tiktoken.get_encoding("gpt2")
    for s in TEXTS:
        assert ours.encode(s) == ref.encode(s, disallowed_special=())
        assert ours.decode(ours.encode(s)) == s
    assert ours.vocab_size == 50257 and ours.special_ids["<|endoftext|>"] == 50256
```

- [ ] **Step 2: Run and confirm it fails.** Run: `pytest tests/test_tokenizer_gpt2.py -m slow -v`. Expected: FAIL, `AttributeError: from_gpt2`.
- [ ] **Step 3: Implement `from_gpt2`.** GPT-2 stores tokens as printable characters through its `bytes_to_unicode` table. Invert that table to get raw bytes, then rebuild our `merges` (rank = line order in `vocab.bpe`) and our `vocab` id → bytes using `encoder.json`'s ids. Ids must not be renumbered.
- [ ] **Step 4: Run the test.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "Load GPT-2 tokenizer files into BPETokenizer"`

### Task 3: The GPT model

**Files:**
- Create: `apna_gpt/model.py`
- Test: `tests/test_model.py`, `tests/conftest.py`

**Interfaces:**
- Produces:
  - `@dataclass GPTConfig(vocab_size: int, block_size: int, n_layer: int, n_head: int, n_embd: int, dropout: float = 0.0, use_sdpa: bool = False)`
  - `MINI_CONFIG: GPTConfig`, `GPT2_CONFIG: GPTConfig` (values from Global Constraints)
  - `class CausalSelfAttention(nn.Module)` with submodules `c_attn: Linear(d, 3d)` and `c_proj: Linear(d, d)`
  - `class MLP(nn.Module)` with `c_fc: Linear(d, 4d)` and `c_proj: Linear(4d, d)`
  - `class Block(nn.Module)` with `ln_1, attn, ln_2, mlp`
  - `class GPT(nn.Module)` with `transformer.wte`, `transformer.wpe`, `transformer.h: ModuleList[Block]`, `transformer.ln_f`, `lm_head` (weight tied to `wte`)
    - `forward(self, idx: LongTensor[B,T], targets: LongTensor[B,T] | None = None) -> tuple[Tensor[B,T,V], Tensor | None]`
    - `num_params(self) -> int` (tied weights counted once)
  - Submodule names deliberately match GPT-2's so Task 5 maps names one-to-one.

- [ ] **Step 1: Write the failing tests**

```python
# tests/conftest.py (shared by later tasks):
TINY = GPTConfig(vocab_size=50, block_size=16, n_layer=2, n_head=2, n_embd=32)

def test_param_counts():
    assert GPT(MINI_CONFIG).num_params() == 13_891_584
    assert GPT(GPT2_CONFIG).num_params() == 124_439_808

def test_logits_shape_and_no_loss_without_targets():
    logits, loss = GPT(TINY)(torch.zeros(3, 10, dtype=torch.long))
    assert logits.shape == (3, 10, 50) and loss is None

def test_initial_loss_near_uniform():
    torch.manual_seed(0); m = GPT(TINY); x = torch.randint(0, 50, (4, 16))
    _, loss = m(x, x); assert abs(loss.item() - math.log(50)) < 0.5

def test_causal_future_tokens_do_not_leak():
    torch.manual_seed(0); m = GPT(TINY).eval(); x = torch.randint(0, 50, (1, 12)); y = x.clone(); y[0, 7] = (x[0, 7] + 1) % 50
    a, _ = m(x); b, _ = m(y)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-6) and not torch.allclose(a[0, 7], b[0, 7])

def test_manual_attention_matches_sdpa():
    torch.manual_seed(0); m1 = GPT(TINY).eval(); m2 = GPT(dataclasses.replace(TINY, use_sdpa=True)).eval()
    m2.load_state_dict(m1.state_dict()); x = torch.randint(0, 50, (2, 16))
    assert torch.allclose(m1(x)[0], m2(x)[0], atol=1e-5)

def test_too_long_input_rejected():
    with pytest.raises(ValueError): GPT(TINY)(torch.zeros(1, 17, dtype=torch.long))

def test_lm_head_tied():
    m = GPT(TINY); assert m.lm_head.weight is m.transformer.wte.weight
```

- [ ] **Step 2: Run and confirm they fail.** Run: `pytest tests/test_model.py -v`. Expected: FAIL, `ImportError`.
- [ ] **Step 3: Implement `apna_gpt/model.py`.**
  - The manual attention path computes `softmax(QKᵀ/√d_head + causal mask) V` with the `-inf` mask from a registered lower-triangular buffer. `use_sdpa=True` calls `F.scaled_dot_product_attention(is_causal=True)` instead.
  - Initialise weights with N(0, 0.02), and both `c_proj` weights with N(0, 0.02/√(2·n_layer)); biases are 0.
  - Loss is cross-entropy over flattened logits with `ignore_index=-100`, which Part 2 needs for response-only loss.
  - Each line gets a short comment saying what it does, for Harshit's review.
- [ ] **Step 4: Run the tests.** Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add hand-written GPT model"`

### Task 4: Streaming text generation

**Files:**
- Create: `apna_gpt/generate.py`
- Test: `tests/test_generate.py`

**Interfaces:**
- Consumes: `GPT` (Task 3).
- Produces: `generate(model: GPT, prompt_ids: list[int], max_new_tokens: int, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None, stop_ids: frozenset[int] = frozenset(), seed: int | None = None) -> Iterator[int]`. It yields one token id at a time, runs under `torch.no_grad()` in eval mode, and never yields a stop id.

- [ ] **Step 1: Write the failing tests**

```python
def m():
    torch.manual_seed(0); return GPT(TINY).eval()

def test_temperature_zero_is_greedy_and_repeatable():
    a = list(generate(m(), [1, 2], 8, temperature=0)); b = list(generate(m(), [1, 2], 8, temperature=0))
    assert a == b and len(a) == 8

def test_top_k_one_equals_greedy():
    assert list(generate(m(), [1, 2], 8, top_k=1, seed=5)) == list(generate(m(), [1, 2], 8, temperature=0))

def test_same_seed_same_output():
    assert list(generate(m(), [3], 10, seed=42)) == list(generate(m(), [3], 10, seed=42))

def test_stops_before_stop_token():
    greedy = list(generate(m(), [1, 2], 8, temperature=0)); stop = greedy[3]
    out = list(generate(m(), [1, 2], 8, temperature=0, stop_ids=frozenset({stop})))
    assert stop not in out and out == greedy[:greedy.index(stop)]

def test_long_prompt_is_cropped_not_crashing():
    assert len(list(generate(m(), list(range(40)) * 2, 3, temperature=0))) == 3

@pytest.mark.parametrize("kw", [dict(temperature=-1), dict(top_p=0.0), dict(top_p=1.5), dict(top_k=0)])
def test_bad_settings_rejected(kw):
    with pytest.raises(ValueError): next(generate(m(), [1], 1, **kw))

def test_empty_prompt_rejected():
    with pytest.raises(ValueError): next(generate(m(), [], 1))
```

(`TINY` comes from `tests/conftest.py`, created in Task 3.)

- [ ] **Step 2: Run and confirm they fail.** Expected: FAIL, `ImportError`.
- [ ] **Step 3: Implement `generate`.**
  - Each step uses only the last `block_size` tokens of the context.
  - `temperature == 0` means argmax. Otherwise divide by temperature, then apply top-k, then top-p (keep the smallest set whose probability adds up to ≥ top_p), then sample with a `torch.Generator` seeded from `seed`.
- [ ] **Step 4: Run the tests.** Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add streaming generation with temperature, top-k, top-p"`

### Task 5: Load GPT-2 weights and prove equivalence

**Files:**
- Create: `apna_gpt/load_gpt2.py`
- Test: `tests/test_gpt2_equivalence.py` (marked `slow`)

**Interfaces:**
- Consumes: `GPT`, `GPT2_CONFIG` (Task 3); `BPETokenizer.from_gpt2`, `fetch_gpt2_tokenizer_files` (Task 2); `generate` (Task 4).
- Produces: `fetch_gpt2_weights(cache_dir: Path) -> Path` (downloads `model.safetensors` from `openai-community/gpt2` and checks a pinned SHA-256) and `load_gpt2(weights_path: Path) -> GPT`.

- [ ] **Step 1: Write the failing tests**

```python
PROMPTS = ["Hello, my name is", "The capital of France is", "नमस्ते"]

@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    d = tmp_path_factory.mktemp("gpt2")
    ours = load_gpt2(fetch_gpt2_weights(d)).eval()
    ref = transformers.GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()
    tok = BPETokenizer.from_gpt2(*fetch_gpt2_tokenizer_files(d))
    return ours, ref, tok

@pytest.mark.slow
def test_logits_match_reference(pair):
    ours, ref, tok = pair
    for p in PROMPTS:
        x = torch.tensor([tok.encode(p)])
        with torch.no_grad():
            assert torch.allclose(ours(x)[0], ref(x).logits, atol=1e-4)

@pytest.mark.slow
def test_greedy_text_matches_reference(pair):
    ours, ref, tok = pair; ids = tok.encode(PROMPTS[0])
    mine = list(generate(ours, ids, 20, temperature=0))
    theirs = ref.generate(torch.tensor([ids]), max_new_tokens=20, do_sample=False)[0, len(ids):].tolist()
    assert mine == theirs

@pytest.mark.slow
@pytest.mark.parametrize("change", ["drop:h.0.ln_1.weight", "add:h.0.extra"])
def test_missing_or_extra_keys_raise(tmp_path, change):
    sd = safetensors.torch.load_file(fetch_gpt2_weights(tmp_path))
    op, key = change.split(":")
    if op == "drop": del sd[key]
    else: sd[key] = torch.zeros(1)
    safetensors.torch.save_file(sd, tmp_path / "bad.safetensors")
    with pytest.raises(KeyError, match=key): load_gpt2(tmp_path / "bad.safetensors")
```

- [ ] **Step 2: Run and confirm they fail.** Expected: FAIL, `ImportError`.
- [ ] **Step 3: Implement `load_gpt2`.**
  - Map `h.{i}.*`, `wte`, `wpe` and `ln_f` keys to our names.
  - Transpose the `attn.c_attn`, `attn.c_proj`, `mlp.c_fc` and `mlp.c_proj` weights, because GPT-2 uses Conv1D layout.
  - Skip GPT-2's `attn.bias` mask buffers.
  - Before copying, check the shapes. Raise a `KeyError` naming any missing or unexpected key.
- [ ] **Step 4: Run the tests.** Run: `pytest -m slow -v` and `pytest -m "not slow" -v`. Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -m "Load GPT-2 weights and prove logits match the reference"`

### Task 6: TinyStories data preparation

**Files:**
- Create: `apna_gpt/data.py`
- Test: `tests/test_data.py`, `tests/fixtures/tiny_stories.txt` (about 20 short stories separated by `<|endoftext|>` lines)

**Interfaces:**
- Consumes: `BPETokenizer` (Task 1).
- Produces:
  - `prepare_tinystories(input_txt: Path, tokenizer: BPETokenizer, out_path: Path, workers: int = 1) -> int` writes a `uint16` `.bin` file. Each story is encoded, then followed by the `<|endoftext|>` id. It returns the token count and raises `ValueError` if `tokenizer.vocab_size > 65536`.
  - `load_tokens(path: Path) -> np.memmap`
  - `get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str, generator: torch.Generator) -> tuple[LongTensor, LongTensor]`

- [ ] **Step 1: Write the failing tests**

```python
def test_prepare_writes_stories_with_separators(tmp_path, small_tok):
    n = prepare_tinystories(FIXTURE, small_tok, tmp_path / "t.bin")
    arr = load_tokens(tmp_path / "t.bin"); eot = small_tok.special_ids["<|endoftext|>"]
    assert len(arr) == n and arr.dtype == np.uint16
    assert (arr == eot).sum() == 20 and arr[-1] == eot

def test_decoded_stories_match_source(tmp_path, small_tok):
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "t.bin")
    text = small_tok.decode([int(i) for i in load_tokens(tmp_path / "t.bin")])
    assert [s.strip() for s in text.split("<|endoftext|>") if s.strip()] == SOURCE_STORIES

def test_workers_give_same_file(tmp_path, small_tok):
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "a.bin", workers=1)
    prepare_tinystories(FIXTURE, small_tok, tmp_path / "b.bin", workers=2)
    assert (tmp_path / "a.bin").read_bytes() == (tmp_path / "b.bin").read_bytes()

def test_big_vocab_rejected(tmp_path, gpt2_sized_fake_tok):
    with pytest.raises(ValueError): prepare_tinystories(FIXTURE, gpt2_sized_fake_tok, tmp_path / "x.bin")

def test_batch_targets_are_shifted_inputs():
    data = np.arange(1000, dtype=np.uint16); g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, 16, 4, "cpu", g)
    assert x.shape == y.shape == (4, 16) and torch.equal(x[:, 1:], y[:, :-1])
```

`SOURCE_STORIES` is the fixture file split on `<|endoftext|>` lines and stripped. The `small_tok` fixture trains a 300-token tokenizer on the fixture text; `gpt2_sized_fake_tok` is any object whose `vocab_size == 70000`.

- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.** Stories are split on lines equal to `<|endoftext|>`. With `workers > 1`, use `multiprocessing.Pool.imap` (ordered, so output is deterministic). Write to `out_path.with_suffix(".tmp")`, then `os.replace`.
- [ ] **Step 4: Run the tests.** Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add TinyStories tokenization and batching"`

### Task 7: Training loop with safe checkpoints

**Files:**
- Create: `apna_gpt/train.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Consumes: `GPT`, `GPTConfig` (Task 3); `load_tokens`, `get_batch` (Task 6).
- Produces:
  - `@dataclass TrainConfig(batch_size: int, grad_accum: int, max_iters: int, lr: float, min_lr: float, warmup_iters: int, weight_decay: float = 0.1, grad_clip: float = 1.0, eval_interval: int = 500, eval_iters: int = 100, seed: int = 1337, device: str = "cuda", mixed_precision: bool = True)`
  - `lr_at(it: int, cfg: TrainConfig) -> float`
  - `save_checkpoint(path: Path, model, optimizer, it: int, model_cfg, train_cfg, best_val: float) -> None` (atomic)
  - `load_checkpoint(path: Path, device: str) -> dict`
  - `train(model_cfg: GPTConfig, train_cfg: TrainConfig, train_bin: Path, val_bin: Path, out_dir: Path, resume: bool = True, stop_after: int | None = None) -> Path`. `stop_after` halts at that iteration (saving `last.pt`) without changing the learning-rate schedule, which still follows `max_iters`. It returns the best-checkpoint path and appends `iter,train_loss,val_loss,lr` rows to `out_dir/log.csv`.
  - `class TrainingDiverged(RuntimeError)`

- [ ] **Step 1: Write the failing tests**

```python
CFG = TrainConfig(batch_size=4, grad_accum=1, max_iters=100, lr=1e-3, min_lr=1e-4, warmup_iters=10,
                  eval_interval=50, eval_iters=2, device="cpu", mixed_precision=False)

def test_lr_schedule():
    assert lr_at(0, CFG) == pytest.approx(1e-4)          # warmup starts at lr/warmup
    assert lr_at(9, CFG) == pytest.approx(1e-3)          # peak at end of warmup
    assert lr_at(100, CFG) == pytest.approx(1e-4) and lr_at(500, CFG) == pytest.approx(1e-4)
    assert all(lr_at(i, CFG) >= lr_at(i + 1, CFG) for i in range(10, 100))

def test_overfits_tiny_data(tmp_path, tiny_bins):
    best = train(TINY, dataclasses.replace(CFG, max_iters=300), *tiny_bins, tmp_path)
    assert load_checkpoint(best, "cpu")["best_val"] < 0.5  # train==val tiny repeating data

def test_resume_gives_identical_weights(tmp_path, tiny_bins):
    a = train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path / "a")
    train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path / "b", stop_after=10)
    b = train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path / "b", resume=True)
    sa = load_checkpoint(tmp_path / "a" / "last.pt", "cpu")["model"]
    sb = load_checkpoint(tmp_path / "b" / "last.pt", "cpu")["model"]
    assert all(torch.equal(sa[k], sb[k]) for k in sa)

def test_interrupted_save_keeps_old_checkpoint(tmp_path, monkeypatch, tiny_bins):
    train(TINY, dataclasses.replace(CFG, max_iters=10), *tiny_bins, tmp_path)
    before = (tmp_path / "last.pt").read_bytes()
    monkeypatch.setattr(torch, "save", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(OSError): train(TINY, dataclasses.replace(CFG, max_iters=20), *tiny_bins, tmp_path)
    assert (tmp_path / "last.pt").read_bytes() == before

def test_nan_loss_stops_and_keeps_last_good(tmp_path, tiny_bins):
    with pytest.raises(TrainingDiverged):
        train(TINY, dataclasses.replace(CFG, lr=1e9, max_iters=50), *tiny_bins, tmp_path)
    if (tmp_path / "last.pt").exists():
        sd = load_checkpoint(tmp_path / "last.pt", "cpu")["model"]
        assert all(torch.isfinite(v).all() for v in sd.values())
```

The `tiny_bins` fixture writes the same small repeating `uint16` sequence to `train.bin` and `val.bin`.

- [ ] **Step 2: Run and confirm they fail.**
- [ ] **Step 3: Implement.**
  - AdamW (betas 0.9, 0.95). Weight decay applies only to 2-D weights, never to biases, LayerNorm or embeddings.
  - The learning rate warms up linearly as `lr*(it+1)/warmup_iters`, then follows a cosine curve down to `min_lr` at `max_iters`.
  - Use bf16 autocast on GPUs that support it, otherwise fp16 with a `GradScaler`; Colab's T4 needs fp16. Clip gradients at `grad_clip`.
  - The checkpoint stores the model, optimizer, scaler, iteration, both configs, `best_val`, the torch/numpy/python RNG states and the data-generator state, so resuming is exact.
  - Save `last.pt` at each eval and when training ends or stops (`stop_after`), and `best.pt` when validation loss improves. Both are written via `.tmp` and `os.replace`.
  - Raise `TrainingDiverged` on non-finite loss before any optimizer step or save.
- [ ] **Step 4: Run the tests.** Expected: all PASS.
- [ ] **Step 5: Commit.** `git commit -m "Add training loop with atomic, resumable checkpoints"`

### Task 8: Command-line scripts + Colab notebook

**Files:**
- Create: `scripts/train_tokenizer.py`, `scripts/prepare_data.py`, `scripts/train.py`, `notebooks/01_train_mini.ipynb`, `docs/learn/*.md`
- Test: `tests/test_scripts_smoke.py`

**Interfaces:**
- Consumes: everything above.
- Produces these CLIs, each with an argparse `--help`:
  - `train_tokenizer.py --input FILE --sample-mb 20 --vocab-size 8192 --out tokenizer.json` (trains on the first N MB, a sample, because pure-Python BPE training on 2 GB is too slow)
  - `prepare_data.py --input FILE --tokenizer tokenizer.json --out train.bin --workers N`
  - `train.py --preset mini --data-dir DIR --out-dir DIR [--max-iters N] [--device cuda|cpu]` (preset `mini` = `MINI_CONFIG` + default `TrainConfig`; the builder tunes these defaults within the Colab budget)

- [ ] **Step 1: Write the failing smoke test.** Run all three scripts as subprocesses on `tests/fixtures/tiny_stories.txt` with `--vocab-size 300 --max-iters 20 --device cpu` and a tiny preset. Assert exit code 0, that `best.pt` exists, and that `log.csv` has a header plus at least 1 row.
- [ ] **Step 2: Run and confirm it fails.**
- [ ] **Step 3: Implement the scripts and the notebook.**
  - The notebook mounts Drive, clones the repo, `pip install -e .`, downloads TinyStoriesV2-GPT4 train/valid, and runs the three scripts with `--out-dir` on Drive so a disconnect only needs a re-run.
  - Its last cell plots `log.csv` and generates 3 sample stories.
- [ ] **Step 4: Run the full suite.** Run: `pytest -m "not slow" -v && pytest -m slow -v && ruff check .`. Expected: all PASS.
- [ ] **Step 5: Write the explain-it-back questions.** Add `docs/learn/01-tokenizer.md` … `07-training.md`, with 3–5 questions each (for example, "Why does attention divide by √d_head?" or "Why is the mask needed?").
- [ ] **Step 6: Commit.** `git commit -m "Add CLIs, Colab training notebook and learning notes"`
