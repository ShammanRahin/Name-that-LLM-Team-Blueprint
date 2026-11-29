# Name That LLM: Colab pipeline

Prompt-disjoint (out-of-distribution) validation and a resumable LoRA classifier for the Kaggle "Name That LLM" competition.

- `ntl/cv.py`: frozen prompt-grouped folds plus a locked 30-prompt holdout (never tune on it).
- `ntl/data.py`: flattens external text to the host format, drops near-duplicates of train, class-balanced weights.
- `ntl/lora.py`: LoRA last-token classifier; atomic checkpoints, deterministic batch order, resume after a disconnect.
- `ntl/runs.py`: per-fold predictions and an append-only experiment log on Drive.
- `ntl/blend.py`: temperature + weight fit on OOF only.
- `scripts/`: `prepare_data`, `run_baseline`, `train_lora`, `blend_eval`. `notebooks/run.ipynb` drives them on Colab.

Run `pytest` locally (CPU, ~10 s). The GPU paths (fp16 autocast, 4-bit) are untested until first run on a T4.
