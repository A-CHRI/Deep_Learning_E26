# Bias-neutralizing text style transfer

## Project layout

- `src/exam/data/`: WNC dataset loading
- `src/exam/models/`: model, layers, and losses
- `src/exam/training/`: training entry point
- `src/exam/evaluation/`: evaluation metrics and test entry point
- `src/exam/inference.py`: checkpoint-backed text generation
- `checkpoints/`: locally saved model checkpoints (not tracked by Git)

## Setup

Install the project and its dependencies with:

```bash
uv sync
```

For Jupyter notebook work, install the optional notebook dependency group:

```bash
uv sync --group notebooks
```

## Train

Train on the WNC training split and save the checkpoint under `checkpoints/`.
The dataset and pretrained model files are cached under `.cache/` by default:

```bash
uv run train
```

Training options can be overridden, for example:

```bash
uv run train --epochs 1 --max-samples 1000 --batch-size 8
```

## Test

Generate neutralized text from the WNC test split and report style, content,
and fluency metrics:

```bash
uv run test
```

Both commands accept `--help` for all available options. Use `--cache-dir` to
choose another local cache location, for example:

```bash
uv run train --cache-dir .cache
uv run test --cache-dir .cache
```

Training and testing show loading stages, progress bars, and formatted summaries.

The WNC corpus is downloaded into this cache from Kaggle; BART and evaluation
models are cached there from Hugging Face and reused on later runs. Kaggle's
`biased.full` corpus is split deterministically into 80% training, 10%
validation, and 10% testing data.