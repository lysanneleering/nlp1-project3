"""
Run the saved prompting experiments using the course Generation class.
"""

import argparse
import json
from pathlib import Path

from generate import Generation
from experiments import run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--experiment", default=None)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    project_dir = Path(__file__).resolve().parent

    # Load the prompts, settings and validation examples saved by the notebook.
    with (project_dir / "data/experiment_configs.json").open(
        encoding="utf-8"
    ) as file:
        configs = json.load(file)

    with (project_dir / "data/validation.json").open(
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    # Optionally run just one configuration.
    if args.experiment is not None:
        configs = [
            config for config in configs
            if config["name"] == args.experiment
        ]
        if not configs:
            parser.error(f"Unknown experiment: {args.experiment}")

    # A small subset is useful for checking that everything works.
    if args.limit is not None:
        data = data[:args.limit]

    texts = [row["text"] for row in data]
    labels = [row["label"] for row in data]

    # Load the model once and reuse it across experiments.
    generator = Generation(
        model_name="qwen-0.5b-instruct",
        device=args.device,
        max_new_tokens=8,
        use_bf16=False,
    )

    # Keep trial runs separate from full validation runs.
    output_dir = project_dir / "results"
    if args.limit is not None:
        output_dir = output_dir / "checks"

    for config in configs:
        print(f"\nRunning: {config['name']}", flush=True)

        run_experiment(
            generator=generator,
            texts=texts,
            labels=labels,
            batch_size=args.batch_size,
            output_dir=output_dir,
            **config,
        )


if __name__ == "__main__":
    main()