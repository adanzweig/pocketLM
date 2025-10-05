
import argparse, torch, sentencepiece as spm
from pocketlm.models.transformer_tiny import PocketTransformer, PocketConfig

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--max_new_tokens", type=int, default=100)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--seq_len", type=int, default=256)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = args.device
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    cfg = PocketConfig(vocab_size=sp.vocab_size(), seq_len=args.seq_len)
    model = PocketTransformer(cfg)
    sd = torch.load(args.ckpt, map_location="cpu")["model"]
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()

    ids = sp.encode(args.prompt, out_type=int)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    y = model.generate(x, max_new_tokens=args.max_new_tokens, temperature=args.temperature, top_k=args.top_k)
    out = sp.decode(y[0].tolist())
    print(out)

if __name__ == "__main__":
    main()
