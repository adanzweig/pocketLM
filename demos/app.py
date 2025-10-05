
import argparse
import streamlit as st
import torch, sentencepiece as spm
from pocketlm.models.transformer_tiny import PocketTransformer, PocketConfig

def load_model(tokenizer_path, ckpt_path, seq_len=256, device="cpu"):
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)
    cfg = PocketConfig(vocab_size=sp.vocab_size(), seq_len=seq_len)
    model = PocketTransformer(cfg)
    sd = torch.load(ckpt_path, map_location="cpu")["model"]
    model.load_state_dict(sd, strict=False)
    model.to(device).eval()
    return sp, model

def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    st.title("PocketLM — tiny LLM demo")
    st.caption("Runs on CPU. Enter a prompt and generate continuation.")

    sp, model = load_model(args.tokenizer, args.ckpt, args.seq_len, args.device)

    prompt = st.text_area("Prompt", "Once upon a time")
    max_new = st.slider("Max new tokens", 16, 256, 80)
    temp = st.slider("Temperature", 0.1, 1.5, 0.8)
    topk = st.slider("Top-k", 0, 200, 50)

    if st.button("Generate"):
        ids = sp.encode(prompt, out_type=int)
        x = torch.tensor([ids], dtype=torch.long, device=args.device)
        y = model.generate(x, max_new_tokens=max_new, temperature=temp, top_k=(topk or None))
        out = sp.decode(y[0].tolist())
        st.markdown("**Output:**")
        st.write(out)

if __name__ == "__main__":
    main()
