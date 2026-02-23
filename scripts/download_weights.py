#!/usr/bin/env python3

"""Download GPT-2 small weights from HuggingFace to a local directory."""

import argparse
from pathlib import Path

from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-id",
        default="gpt2",
        help="HuggingFace model id to download (default: gpt2).",
    )
    parser.add_argument(
        "--output-dir",
        default="weights/gpt2",
        help="Directory to save model/tokenizer files.",
    )
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    print(f"Saved {args.model_id} to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
