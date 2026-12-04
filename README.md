# NLP1 — Project 3

Emotion classification on TweetEval: anger, joy, optimism and sadness.
We compare prompting and LoRA fine-tuning of Qwen2.5-0.5B-Instruct, including domain shift, paraphrases and spelling noise.

## Main files

- `project3.ipynb`: experiment configuration, comparisons and plots.
- `prompts.py`: instructions, label mapping and demonstration selection.
- `generate.py`, `experiments.py`, `run_experiments.py`: generation and saved predictions.
- `fine_tuning.py`: LoRA training.
- `paraphrase.py`, `paraphrase_dipper.py`: paraphrase generation.
- `eval_analysis_utils.py`: evaluation helpers.
- `project2.ipynb`, `models.py`, `training.py`, `embeddings.py`: previous-project baseline code.
- `data/`: evaluation inputs and configurations; `results/`: per-run predictions and settings.
- `analysis/`: reviews, tables and figures; `baselines/` and `baseline_predictions/`: previous-project results.

## Running

Open the notebook from the repository root. Existing results can be analysed without loading models. The Project 2 notebook is separate and does not need to be rerun.

The code uses Python, PyTorch, Transformers, PEFT, TRL, datasets, NumPy, pandas, scikit-learn, matplotlib, seaborn, tqdm, NLTK and Jupyter/IPython.

Use the working environment used for the experiments. Exact dependency versions have not yet been recorded. DIPPER additionally uses SentencePiece and bitsandbytes.

The notebook prepares the prompts and evaluation JSON files. Example inference:

```bash
python3 run_experiments.py --experiment zero_shot_standard --split validation
```

CPU is the default. Use `--device cuda --batch-size 8` on a suitable GPU.
For LoRA inference, also provide `--model qwen-0.5b-instruct-ft-lora`
and `--adapter-path` pointing to the trained adapter. Predictions cannot recreate
an adapter. Training commands are printed in the notebook's tuning section.

If the training pickle is a Git LFS pointer, retrieve its contents from the
repository root:

```bash
git lfs pull --include="data/cross_validation_sets.pkl"
```

## Interpretation and attribution

Choose configurations using validation results, then report test performance.sCompare robustness using matched original and modified examples. CPU and GPU runs are kept separate for the typo comparison. Saved inference timings exclude model loading and training. Differing batch sizes limit speed comparisons.

Code is based on `nlp-illc/nlp1-student`. Individual file headers describe course reuse and project adaptations.