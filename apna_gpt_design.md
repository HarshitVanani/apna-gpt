# Apna GPT — Design

Date: 2026-12-30 · Owner: Harshit Vanani (GitHub: HarshitVanani) · Status: approved by Harshit on 2026-12-30

## 1. Intent and why

Harshit wants a flagship resume/GitHub project that proves he understands how GPT-style language models work from the inside, not just how to call an API. Apna GPT is a GPT written from scratch in PyTorch, shown through a chat website anyone can open from a link.

Interviewers will ask "how does attention work?" and "how did you know your model was correct?". This project exists to give strong, provable answers to both:

- **Trained from zero:** a small model whose every weight Harshit trained himself.
- **Correctness proven:** the same hand-written code loads OpenAI's GPT-2 weights and reproduces GPT-2's outputs exactly, then gets fine-tuned to follow instructions.

Harshit must understand every piece he ships. Each component is built with an explanation of how it works.

## 2. Goals

1. A GPT-style decoder-only transformer written by hand in PyTorch (no `transformers` library in the model code).
2. A byte-level BPE tokenizer written by hand.
3. **Model A, "Apna GPT Mini":** ~14M parameters (vocab 8192, context 256, width 384, 6 layers, 6 heads), trained from zero on TinyStories (V2, GPT-4 subset), on free Google Colab.
4. **Model B, "Apna GPT-2 Chat":** the same code with GPT-2 small (124M) weights loaded, then instruction-tuned on databricks-dolly-15k.
5. **Equivalence proof:** an automated test showing that our code with GPT-2 weights gives the same output (logits) as Hugging Face's reference GPT-2, within a small tolerance.
6. **Chat website running in the visitor's browser:** a static React site on GitHub Pages. Both models run on the visitor's device, so no server is needed. Words stream in live, and a switch picks Model A or Model B.
7. **Measured quality:** training/validation loss curves, plus a fixed held-out evaluation set for Model B, with scores reported in the README.
8. **Professional repo:** README with demo link, architecture diagram, loss graphs, sample chats (good and bad), honest limitations, dataset/model credits, tests running in GitHub Actions.

## 3. Non-goals (version 1)

- Not competing with ChatGPT. GPT-2-sized models get facts wrong, and the README says so plainly.
- No Hindi/Gujarati in v1 (planned as v2: a small model trained from zero on Hindi/Gujarati text).
- No backend server, user accounts or database.
- No RLHF/DPO. Supervised instruction fine-tuning only.
- No mobile app.

## 4. Anti-goals (failure even if it "works")

- Model code copied from a library or tutorial without Harshit understanding it.
- Claiming the model is "as good as ChatGPT", or hiding bad outputs.
- A live demo that breaks or sleeps when a recruiter opens it.
- Browser outputs that silently differ from the Python model's (that would mean a bug).
- Publishing data or weights against their licences.
- Secrets or tokens committed to Git.

## 5. Constraints

- **Hardware:** Windows laptop for development; training on free Google Colab GPU (sessions can disconnect, so checkpoints are saved to Google Drive and training can resume).
- **Cost:** ₹0. GitHub Pages hosting; model weight files hosted on Hugging Face Hub (model repos are free; only Spaces compute needs payment) or GitHub Releases.
- **Browser download size:** Model A ~15–30 MB; Model B ~130 MB after 8-bit quantization (fp32 is ~500 MB). Model B downloads only when chosen, with a progress bar, and is cached for repeat visits.
- **Licences:** TinyStories CDLA-Sharing-1.0; Dolly-15k CC BY-SA 3.0; GPT-2 weights MIT. README credits all three; derived data shared under the same terms.
- **Quality standard (Harshit's rule):** test-driven development, unit tests for every component, everything verified before it is called done; security audit of the website.

## 6. Approaches considered

| Choice | Options | Picked | Why |
|---|---|---|---|
| Where the model's knowledge comes from | A: train from zero only · B: GPT-2 weights + fine-tune only · C: both on the same code | **C** (Harshit) | A proves training skill; B proves the code is correct and gives a usable chat demo |
| Where the demo runs | 1: in the visitor's browser (static site) · 2: Hugging Face Gradio on ZeroGPU · 3: local only + screen recording | **1** (Harshit) | Free, never sleeps, recruiters try it instantly. Hugging Face free accounts now need a paid plan for Docker/Gradio CPU Spaces, and option 3 isn't a live demo |

## 7. How it works

### 7.1 Python side (`apna_gpt/` package)
- `tokenizer.py`: byte-level BPE. Training (learn merges from text), encode, decode, save/load. Also loads GPT-2's official merges so Model B uses the exact GPT-2 tokenizer. Special tokens for chat format.
- `model.py`: token + position embeddings, causal multi-head self-attention, MLP with GELU, LayerNorm, residual connections (pre-norm, GPT-2 layout), weight tying, config dataclass.
- `generate.py`: sampling with temperature, top-k, top-p, stop tokens, max length.
- `train.py`: AdamW, warmup + cosine learning-rate schedule, gradient clipping, mixed precision on GPU, gradient accumulation, periodic validation, checkpoint save/resume, fixed random seeds, logs saved to CSV for the graphs.
- `load_gpt2.py`: maps GPT-2 weight names/shapes into our model (including transposing GPT-2's Conv1D weights).
- `finetune.py`: chat template (`### Instruction / ### Response` style with special tokens), loss computed only on response tokens.
- `evaluate.py`: validation loss/perplexity; for Model B, a held-out set of Dolly prompts never seen in training, scored automatically plus a small hand-graded sample shown in the README.
- `export.py`: exports weights to a compact format for the browser (8-bit quantized for Model B) and writes golden test files (prompt → expected tokens/logits) for the browser equivalence tests.
- Colab notebooks in `notebooks/` call the package; no model logic lives only in notebooks.

### 7.2 Browser side (`web/`)
- React + TypeScript + Vite static site deployed to GitHub Pages by GitHub Actions.
- Inference engine in TypeScript: tokenizer + forward pass + sampling, running in a Web Worker so the page never freezes. Uses WebGPU when available, falling back to WASM/CPU.
- Equivalence tests: given the golden files from `export.py`, the browser engine must produce the same tokens and logits within tolerance.
- UI: chat window, live streaming text, model switch (Mini / GPT-2 Chat), download progress bar, settings (temperature, length), a "Stop" button, a clear note that answers may be wrong, and a "How it works" panel that explains attention.
- Security: strict Content-Security-Policy, no third-party trackers, no inline scripts, all output rendered as plain text (never HTML), weight files checked against a SHA-256 hash before use, dependency scanning (npm audit/Dependabot), no secrets in the repo.

### 7.3 Build order (each step test-first)
1. Tokenizer
2. Model
3. Training + Model A on Colab
4. GPT-2 loading + equivalence test
5. Instruction fine-tuning + evaluation → Model B
6. Export + browser engine + equivalence tests
7. Chat website + deployment
8. README, diagram, graphs, sample chats

## 8. Decided by Harshit
- Project: Apna GPT, approach C (both models, same code).
- Demo runs in the visitor's browser, hosted free.

## 9. My calls (Harshit can change these)
- English only in v1; Hindi/Gujarati model as v2.
- Model A size and dataset as in Goal 3; Model B instruction data = Dolly-15k.
- Repo name `apna-gpt`, public, MIT licence for the code.
- Weight files hosted on Hugging Face Hub model repos.
- Explanations of each component as it is built.

- **Equivalence bar:** `export.py` also builds a quantized Python reference. The browser must match it token-for-token under greedy decoding (temperature 0) and stay within a logit tolerance. fp32 Python is checked against Hugging Face GPT-2 separately.
- **Model B scoring:** validation perplexity on held-out Dolly answers plus ROUGE-L, compared against GPT-2 before fine-tuning. No paid LLM judge (₹0 rule). There's no fixed target: the README reports the improvement honestly.
- **Timeline:** no deadline given. Lean first release; the "How it works" panel and hand-written WebGPU kernels come after the core works.

## 11. Answered by Harshit (2026-12-30)
1. **Who codes:** Claude writes each piece with explanations; Harshit reviews and understands every line before it is merged. Each step ends with a short "explain it back" check (key questions on that piece) so he can answer interview questions.
2. **Model A:** shown as **Story mode**. The visitor types the start of a story and Mini continues it. No chat fine-tune for Model A.
3. **Devices:** one website for **all users: iPhone/iPad (Safari), Android (Chrome), and desktop (Chrome, Edge, Firefox, Safari)**. It's a responsive, installable web app (PWA).
   - Story mode (Model A, ~15–30 MB) must run well on every device.
   - GPT-2 Chat (Model B, ~130 MB) is offered on every device too. Before downloading, the site checks for WebGPU and memory, shows the download size, and warns on mobile data. If a phone can't run it, it shows a clear message instead of crashing. Phones without WebGPU fall back to a slower WASM path.
   - Target speeds: Story mode ≥ 10 tokens/s on a mid-range phone; GPT-2 Chat ≥ 5 tokens/s on a laptop, and usable but slower on recent phones.
   - Testing: Playwright on Chromium, Firefox and WebKit (Safari engine), plus manual checks on a real Android phone and iPhone before release.

## 10. Left to the builder
- Exact hyperparameters (learning rate, batch size, training steps) within the Colab budget.
- Choice between hand-written WebGPU kernels or a small WASM/JS matmul path, as long as equivalence tests pass and Model B produces text at a usable speed on a normal laptop.
- Folder layout details, lint/format tools, test framework (pytest + Vitest suggested).
