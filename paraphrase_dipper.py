import argparse
import json
from pathlib import Path

import torch
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    BitsAndBytesConfig,
    set_seed
)

parser = argparse.ArgumentParser()

parser.add_argument("--limit", type=int, default=None)
parser.add_argument("--seed", type=int, default=13)
parser.add_argument("--lex-diversity", type=int, default=40)
parser.add_argument("--order-diversity", type=int, default=20)

args = parser.parse_args()

set_seed(args.seed)

data_dir = Path("data")

data = json.loads(
    (data_dir / "validation.json").read_text()
)

if args.limit is not None:
    data = data[:args.limit]

tokenizer = T5Tokenizer.from_pretrained(
    "google/t5-v1_1-xxl"
)

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

model = T5ForConditionalGeneration.from_pretrained(
    "kalpeshk2011/dipper-paraphraser-xxl",
    quantization_config=quantization_config,
    device_map={"": 0},
    torch_dtype=torch.bfloat16
)

model.eval()

paraphrases = []

for i, row in enumerate(data):

    prompt = (
        f"lexical = {100 - args.lex_diversity}, "
        f"order = {100 - args.order_diversity} "
        f"<sent> {row['text']} </sent>"
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to("cuda")

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            do_sample=True,
            top_p=0.75,
            top_k=0,
            max_new_tokens=128
        )

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    ).strip()

    paraphrases.append({
        "id": row["id"],
        "original_text": row["text"],
        "text": text,
        "label": row["label"]
    })

    print(f"Paraphrased {i + 1}/{len(data)}", flush=True)

filename = (
    "paraphrases_dipper.json"
    if args.limit is None
    else "paraphrases_dipper_check.json"
)

(data_dir / filename).write_text(
    json.dumps(paraphrases, indent=2, ensure_ascii=False),
    encoding="utf-8"
)