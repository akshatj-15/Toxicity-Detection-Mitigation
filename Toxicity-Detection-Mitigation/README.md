# Toxicity Detection & Mitigation Using NLP

Academic team project demonstrating a BERT-based content moderation pipeline. The classifier detects toxic text and applies a selected mitigation strategy. This repository contains the final Jigsaw pipeline notebook, not the earlier multi-dataset model comparison experiments.

## Workflow

Text → cleaning → BERT tokenization → fine-tuned BERT → binary classification → mitigation.

Six Jigsaw toxicity labels are merged into a binary label using logical OR. A random sample of 5,000 comments (seed 42) is split 80/20 into training and test sets. BERT-base-uncased is fine-tuned for one epoch with batch size 16 and maximum sequence length 64.

## Mitigation strategies

- Block: suppress flagged text.
- Mask: rescore individual words and replace those above a toxicity probability threshold.
- Warn: retain flagged text with a warning.
- Rephrase: return a generic respectful-language suggestion, not a generated rewrite.

## Recorded test results

| Metric | Value |
|---|---:|
| Accuracy | 95.5% |
| Toxic-class F1 | 0.7692 |
| Test samples | 1,000 |

Results and plots are extracted from the original notebook's saved outputs, not a new training run.

![Confusion matrix](results/confusion_matrix.png)

## Setup

Use Python 3.10 or 3.11 and preferably a CUDA-capable GPU. From the repository root:

```bash
python -m venv .venv
# Windows CMD: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

Download `train.csv` from the [Jigsaw competition](https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data) into `data/`. Open `notebooks/Toxicity_Detection.ipynb` and run cells in order. The public pretrained model is downloaded from Hugging Face. Dataset and model checkpoints are excluded from Git.

## Limitations

- Small, imbalanced sample; accuracy alone is insufficient.
- Single random split and one training epoch; no external generalization test in this notebook.
- 64-token truncation and aggressive text cleaning can remove useful context.
- Isolated-word masking may miss contextual toxicity; warning does not prevent exposure.
- Generic rephrasing advice is not actual text rewriting.
- Research prototype, not a deployed or validated production safety system.

## Repository notes

The original notebook was cleaned of saved logs and personal identifiers. Dataset path and checkpoint location were made portable, external experiment reporting disabled, and a malformed print statement fixed. Code cells were syntax-checked but training was not rerun. Dependencies are suggested, not a verified environment lockfile. Obtain teammate permission before public redistribution.
