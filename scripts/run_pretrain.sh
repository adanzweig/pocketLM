#!/usr/bin/env bash
set -euo pipefail

python pocketlm/data/train_tokenizer.py --input data/sample.txt --out data/spiece --vocab_size 8000

python train.py \
  --tokenizer data/spiece.model \  --train data/sample.txt \  --seq_len 256 \  --batch_tokens 16384 \  --d_model 256 \  --n_layers 4 \  --n_heads 4 \  --d_ff 768 \  --max_steps 500
