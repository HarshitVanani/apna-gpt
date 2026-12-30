# Apna GPT

A GPT-style language model written from scratch in PyTorch, with a planned chat website that will run fully in your browser on iPhone, Android and desktop. No server will be involved.

> **Status:** in development. The design is in [`apna_gpt_design.md`](apna_gpt_design.md).

## What this project is

Two models built on **one hand-written codebase**:

| Model | What it is | What it does |
|---|---|---|
| **Apna GPT Mini** (~14M parameters) | Trained from zero on [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories). Every weight was trained in this project. | **Story mode:** you start a story, it continues it |
| **Apna GPT-2 Chat** (124M parameters) | OpenAI's open GPT-2 weights loaded into this project's own model code, then instruction-tuned on [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) | **Chat mode:** answers simple questions and instructions |

**How correctness is proven:** with GPT-2's weights loaded, this project's model must produce the same outputs as the reference GPT-2 implementation. An automated test checks this.

## Planned features

- Hand-written byte-level BPE tokenizer
- Hand-written transformer: causal self-attention, MLP, LayerNorm, residual connections
- Training on Google Colab, with checkpoints so a disconnect doesn't lose progress
- Chat website (React + TypeScript) where the model runs on your own device (WebGPU, with a WASM fallback)
- Words stream in live, with a switch between Story mode and Chat mode
- Tests at every step, run in GitHub Actions
- Honest results: loss curves, evaluation scores, and sample outputs, including bad ones

## Train it yourself

Apna GPT Mini can be trained on a free Google Colab T4 GPU with [`notebooks/01_train_mini.ipynb`](notebooks/01_train_mini.ipynb). In Colab choose **File → Open notebook → GitHub**, enter `HarshitVanani/apna-gpt` and open the notebook (it uses the `main` branch). Then select a T4 GPU and **Run all**. If Colab disconnects, Run all again: training resumes from the last checkpoint on your Google Drive.

The training code is also three command-line scripts, each with `--help`: `scripts/train_tokenizer.py`, `scripts/prepare_data.py` and `scripts/train.py` (install first with `pip install -e .`). Explanations are in the [learning notes](docs/learn/README.md).

## Limitations

These are small models. They will make mistakes and get facts wrong, and they are not a replacement for ChatGPT. The point of this project is understanding how a GPT works from the inside.

## Build progress

- [x] Design
- [x] Tokenizer
- [x] Model
- [ ] Training (Apna GPT Mini)
- [x] GPT-2 weight loading + equivalence test
- [ ] Instruction fine-tuning (Apna GPT-2 Chat)
- [ ] Browser engine
- [ ] Chat website + live demo

## Credits and licences

- TinyStories, Eldan & Li (2023), CDLA-Sharing-1.0
- databricks-dolly-15k, Databricks, CC BY-SA 3.0
- GPT-2 weights, OpenAI, MIT

## Author

**Harshit Vanani**, B.Tech Computer Engineering, Indus University, Ahmedabad
