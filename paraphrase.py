
import argparse
import json
from pathlib import Path

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    set_seed
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=13)

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    set_seed(args.seed)

    project_dir = Path(__file__).resolve().parent

    # Load original validation examples
    with (project_dir / "data/validation.json").open(
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    if args.limit is not None:
        data = data[:args.limit]

    # Load paraphrasing model
    model_name = "tuner007/pegasus_paraphrase"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name
    ).to(args.device)

    model.eval()

    paraphrased_data = []

    for start in range(0, len(data), args.batch_size):

        batch = data[start:start + args.batch_size]
        texts = [row["text"] for row in batch]

        inputs = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=60,
            return_tensors="pt"
        ).to(args.device)

        with torch.inference_mode():

            outputs = model.generate(
                **inputs,
                max_length=60,
                num_beams=5,
                num_return_sequences=1,
                do_sample=False
            )

        paraphrases = tokenizer.batch_decode(
            outputs,
            skip_special_tokens=True
        )

        for row, paraphrase in zip(batch, paraphrases):

            paraphrased_data.append({
                "id": row["id"],
                "original_text": row["text"],
                "text": paraphrase,
                "label": row["label"]
            })

        print(
            f"Paraphrased {len(paraphrased_data)}/{len(data)}",
            flush=True
        )

    filename = (
        "paraphrases.json"
        if args.limit is None
        else "paraphrases_check.json"
    )

    output_path = project_dir / "data" / filename

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            paraphrased_data,
            file,
            indent=2,
            ensure_ascii=False
        )

    print(f"Saved paraphrases to {output_path}")


if __name__ == "__main__":
    main()
