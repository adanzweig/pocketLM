# PocketLM — a tiny LLM you can train & run on CPU

**PocketLM** is a minimal, from‑scratch language model you can actually train on a laptop GPU/CPU.
This first commit includes:
- A tiny Transformer with **RMSNorm**, **RoPE** and **SwiGLU**.
- Tokenizer training with **SentencePiece** (8k vocab by default).
- Simple data pipeline that packs text into fixed-length token blocks.
- Training loop with **AdamW**, cosine decay, grad clipping.
- Evaluation script (perplexity).
- Text generation script.
- A small **Streamlit** demo that runs on CPU.

> Goal: a clean, readable codebase that proves you can *train* and *serve* a real (tiny) LLM.


## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 1) Prepare data & tokenizer
Put some text into `data/sample.txt` (already included). For a real run, replace this with a larger corpus
(e.g., TinyStories). Then train a SentencePiece BPE tokenizer:

```bash
python pocketlm/data/train_tokenizer.py --input data/sample.txt --out data/spiece --vocab_size 8000
```

This produces `data/spiece.model` and `data/spiece.vocab`.

### 2) Train a tiny model
```bash
python train.py --tokenizer data/spiece.model --train data/sample.txt --seq_len 256 --batch_tokens 16384 --d_model 256 --n_layers 4 --n_heads 4 --d_ff 768 --max_steps 500
```
The command above is small/fast and should run on CPU. For faster training, use a GPU if available.

### 3) Evaluate
```bash
python eval.py --tokenizer data/spiece.model --data data/sample.txt --ckpt checkpoints/last.pt --seq_len 256
```

### 4) Generate text
```bash
python generate.py --tokenizer data/spiece.model --ckpt checkpoints/last.pt --prompt "Once upon a time" --max_new_tokens 100
```

### 5) Streamlit demo
```bash
streamlit run demos/app.py -- --tokenizer data/spiece.model --ckpt checkpoints/last.pt
```

## Notes
- This is a **minimal baseline** (Transformer variant: PocketLM‑T). Later milestones can add:
  - Mamba (SSM) variant for linear-time inference.
  - Distillation pass (KL to a larger teacher).
  - Post-training quantization (int8) for faster CPU.
  - Proper validation splits and more robust evals.

## License
MIT
