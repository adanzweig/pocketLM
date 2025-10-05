
import argparse
import sentencepiece as spm

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Plain-text training corpus")
    p.add_argument("--out", required=True, help="Output prefix, e.g., data/spiece")
    p.add_argument("--vocab_size", type=int, default=8000)
    p.add_argument("--model_type", default="bpe", choices=["bpe","unigram"])
    args = p.parse_args()

    spm.SentencePieceTrainer.Train(
        input=args.input,
        model_prefix=args.out,
        vocab_size=args.vocab_size,
        model_type=args.model_type,
        character_coverage=1.0,
        input_sentence_size=2000000,
        shuffle_input_sentence=True,
        normalization_rule_name="identity"
    )
    print(f"Saved {args.out}.model and {args.out}.vocab")

if __name__ == "__main__":
    main()
