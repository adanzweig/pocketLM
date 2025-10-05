#!/usr/bin/env bash
set -euo pipefail
python eval.py --tokenizer data/spiece.model --data data/sample.txt --ckpt checkpoints/last.pt --seq_len 256 --device cpu
