
import argparse, os, math, time
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from pocketlm.models.transformer_tiny import PocketTransformer, PocketConfig
from pocketlm.data.datamodule import create_loader
import sentencepiece as spm

def save_ckpt(model, step, outdir="checkpoints", fname="last.pt"):
    os.makedirs(outdir, exist_ok=True)
    torch.save({"step": step, "model": model.state_dict()}, os.path.join(outdir, fname))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True, help="SentencePiece .model path")
    p.add_argument("--train", required=True, help="Training text file")
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--batch_tokens", type=int, default=16384, help="approx tokens per batch (seq_len * batch_size)")
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_layers", type=int, default=4)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--d_ff", type=int, default=768)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--warmup_steps", type=int, default=100)
    p.add_argument("--max_steps", type=int, default=1000)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--device", default="auto", choices=["auto","cpu","cuda","mps"])
    args = p.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device

    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    vocab_size = sp.vocab_size()
    cfg = PocketConfig(
        vocab_size=vocab_size, d_model=args.d_model, n_layers=args.n_layers,
        n_heads=args.n_heads, d_ff=args.d_ff, seq_len=args.seq_len
    )
    model = PocketTransformer(cfg).to(device)

    loader = create_loader(args.train, args.tokenizer, args.seq_len, args.batch_tokens, shuffle=True)
    opt = AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay)
    sched = CosineAnnealingLR(opt, T_max=max(args.max_steps-args.warmup_steps, 1))
    scaler = torch.cuda.amp.GradScaler(enabled=(device=="cuda"))

    step = 0
    model.train()
    pbar = tqdm(total=args.max_steps, desc="Training")
    while step < args.max_steps:
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.cuda.amp.autocast(enabled=(device=="cuda")):
                logits, loss = model(x, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(opt)
            scaler.update()

            # naive warmup
            if step < args.warmup_steps:
                for g in opt.param_groups:
                    g['lr'] = args.lr * (step + 1) / max(args.warmup_steps, 1)
            else:
                sched.step()

            step += 1
            pbar.set_postfix(loss=float(loss.detach().cpu()), step=step, lr=opt.param_groups[0]['lr'])
            pbar.update(1)

            if step % 100 == 0:
                save_ckpt(model, step, outdir="checkpoints", fname="last.pt")
            if step >= args.max_steps:
                break

    save_ckpt(model, step, outdir="checkpoints", fname="last.pt")
    print("Done. Saved to checkpoints/last.pt")

if __name__ == "__main__":
    main()
