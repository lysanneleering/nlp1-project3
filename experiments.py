"""
Helper for running classification experiments and saving results.
Uses the course Generation class through the supplied generator.
"""

import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

from generate import parse_generated_string
from eval_analysis_utils import score_predictions

def run_experiment(
    generator,
    texts,
    labels,
    instruction,
    name,
    batch_size=8,
    output_dir="results",
    do_sample=False,
    temperature=1.0,
    top_p=1.0,
    seed=13,
):
    texts = list(texts)
    labels = [int(label) for label in labels]

    # Give each experiment its own folder to retain previous results
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_dir = Path(output_dir) / f"{name}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=False)

    settings = {
        "name": name,
        "model": generator.model.config._name_or_path,
        "adapter_path": generator.adapter_path,
        "instruction": instruction,
        "decoding": "sampling" if do_sample else "greedy",
        "temperature": temperature if do_sample else None,
        "top_p": top_p if do_sample else None,
        "seed": seed if do_sample else None,
        "batch_seed_rule": "seed + batch start index" if do_sample else None,
        "max_new_tokens": generator.max_new_tokens,
        "batch_size": batch_size,
        "device": str(generator.device),
        "number_of_examples": len(texts),
    }

    with (run_dir / "settings.json").open("w", encoding="utf-8") as file:
        json.dump(settings, file, indent=2, ensure_ascii=False)

    predictions = []
    start_time = perf_counter()

    # Save completed batches so progress is retained if a later batch fails
    with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for start in range(0, len(texts), batch_size):
            batch_texts = texts[start:start + batch_size]

            if do_sample:
                # Give each batch a reproducible, different seed
                _, responses = generator.generate_samples_batch(
                    batch_texts,
                    instruction,
                    num_return_sequences=1,
                    seed=seed + start,
                    temperature=temperature,
                    top_p=top_p,
                )
            else:
                _, responses = generator.generate_greedy_batch(
                    batch_texts, instruction
                )

            if len(responses) != len(batch_texts):
                raise ValueError("Expected one response per input text.")

            for offset, response in enumerate(responses):
                index = start + offset
                prediction = parse_generated_string(response)
                predictions.append(prediction)

                # Keep the original response, including invalid answers
                row = {
                    "index": index,
                    "text": texts[index],
                    "gold_label": labels[index],
                    "response": response,
                    "predicted_label": prediction,
                }
                file.write(json.dumps(row, ensure_ascii=False) + "\n")

            file.flush()
            print(f"Processed {len(predictions)}/{len(texts)}", flush=True)

    elapsed = perf_counter() - start_time
    scores = score_predictions(labels, predictions)

    summary = {
        **scores,
        "runtime_seconds": elapsed,
        "seconds_per_example": elapsed / len(texts),
    }

    with (run_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(
        f"Accuracy: {scores['accuracy']:.3f} | "
        f"Macro-F1: {scores['macro_f1']:.3f} | "
        f"Invalid: {scores['invalid_rate']:.1%}"
    )
    print(f"Results saved to: {run_dir}")

    return summary, predictions
