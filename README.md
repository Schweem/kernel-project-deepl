# Finding Stable Fixes in Linux Kernel Commits

Seamus Jackson · Deep Learning final project.

Given a Linux commit message with its trailers removed, predict whether the commit is a stable-backport fix (`STABLE`), another bug fix (`FIX`), or neither (`OTHER`).

## Contents

- `01_data_collection.ipynb` through `04_transformer.ipynb`, and `06_analysis.ipynb`: the project, with outputs.
- `common.py`: shared loading, labels, and plot style.
- `audit/`: hand-audit sheets read by notebook 06.
- `writeup/slides.pptx`: the presentation.
- `writeup/literature_review.md`: literature review.

## Setup

```bash
uv sync
uv run jupyter lab
```

Run `01_data_collection.ipynb` first. It clones mainline (commits only) into `linux.git/` and writes `data/commits.parquet`. Those paths, and trained `models/`, are gitignored.

Then run the rest in order. Each notebook reads the files the earlier ones write:

1. `01_data_collection.ipynb`: clone, label, clean, time split → `data/commits.parquet`.
2. `02_eda.ipynb`: exploratory analysis (no outputs other notebooks need).
3. `03_baseline.ipynb`: TF-IDF baselines, about a minute per fit on CPU → `data/preds_baseline.parquet`.
4. `04_transformer.ipynb`: DistilBERT fine-tuning. Needs a CUDA GPU: about 40 minutes for two epochs on an RTX 3060, plus the third-epoch and seed-1 runs. Writes `models/` and `data/preds_distilbert_*.parquet`. Later runs load the saved models instead of retraining.
5. `06_analysis.ipynb`: model comparison and error analysis. Section 8 fetches the stable branches (commits only) from GitHub into `linux-stable.git/`.

There is no notebook 05. The numbering is kept as is because the notebooks refer to each other by number.
