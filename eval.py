
import argparse, math, torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from pocketlm.models.transformer_tiny import PocketTransformer, PocketConfig
from pocketlm.data.datamodule import PackedTextDataset
import sentencepiece as spm

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = args.device
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    vocab_size = sp.vocab_size()
    cfg = PocketConfig(vocab_size=vocab_size, seq_len=args.seq_len)
    model = PocketTransformer(cfg)
    sd = torch.load(args.ckpt, map_location="cpu")["model"]
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    ds = PackedTextDataset(args.data, args.tokenizer, args.seq_len)
    dl = DataLoader(ds, batch_size=8, shuffle=False, drop_last=False)

    tot_loss, tot_tokens = 0.0, 0
    with torch.no_grad():
        for x, y in tqdm(dl, desc="Evaluating"):
            x, y = x.to(device), y.to(device)
            logits, loss = model(x, y)
            B, T = x.shape
            tot_loss += float(loss) * B * T
            tot_tokens += B * T

    ppl = math.exp(tot_loss / max(tot_tokens, 1))
    print(f"Perplexity: {ppl:.3f} (tokens={tot_tokens})")

if __name__ == "__main__":
    main()
