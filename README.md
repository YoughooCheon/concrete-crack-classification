# Concrete Crack Classification with Transfer Learning

Binary classification of concrete surface cracks (cracked / non-cracked) with an ImageNet-pretrained **ResNet18** fine-tuned in **fastai**, followed by an **external validation on an independent dataset (SDNET2018)**.

The project shows a common pitfall: the model is almost perfect on a random validation split of the training dataset, but its performance drops sharply on images from a different source. The code, results and error analysis are all in this repository.

## Key results

| Metric | METU validation (n = 8,000) | SDNET2018 external test (n = 1,000) | Change |
|---|---|---|---|
| Accuracy | 0.9995 | 0.6790 | −32.1 pp |
| Crack precision | 0.9992 | 0.8683 | −13.1 pp |
| Crack recall | 0.9997 | 0.4220 | −57.8 pp |
| Crack F1 | 0.9995 | 0.5680 | −43.2 pp |

- **Internal:** 4 errors in 8,000 validation patches (3 false alarms, 1 missed crack).
- **External:** 321 errors in 1,000 patches. 289 of them (90 %) are missed cracks; the 32 false alarms are mostly joints, slab edges, shadows and debris.
- **Why it matters:** the METU patches come from only 458 photographs, so a random patch-level split puts near-duplicate surfaces in both training and validation data. A near-perfect internal score is therefore not evidence of readiness for real inspection. See [Limitations](#limitations).

`pp` = percentage points. 95 % Wilson intervals and the full discussion are in `results/summary.md` and the report.

### Figures

| | |
|---|---|
| ![Training curves](results/training_curves.png) | ![METU confusion matrix](results/confusion_matrix.png) |
| Training and validation curves | Confusion matrix on METU validation |
| ![METU errors](results/errors.png) | ![Correct examples](results/correct_examples.png) |
| The 4 misclassified METU patches | Randomly selected correct predictions |
| ![Missed cracks](results/external_missed_cracks.png) | ![False alarms](results/external_false_alarms.png) |
| Most confident missed cracks on SDNET2018 | Most confident false alarms on SDNET2018 |

## Repository structure

```
concrete-crack-classification/
├── src/                    # all code, one module per step
│   ├── config.py           # paths, seed, image size, batch size
│   ├── check_data.py       # counts images, checks size and readability
│   ├── visualize_samples.py
│   ├── data.py             # DataLoaders, seeded 80/20 split, augmentation
│   ├── model.py            # ResNet18 learner with accuracy/precision/recall/F1
│   ├── find_lr.py          # learning-rate range test
│   ├── train.py            # two-phase fine-tuning, saves model and history
│   ├── plot_history.py
│   ├── evaluate.py         # validation metrics (txt + json)
│   ├── plot_confusion.py
│   ├── plotting.py         # shared image-gallery helper
│   ├── plot_errors.py
│   ├── plot_correct.py
│   ├── predict.py          # classify a single image
│   ├── external_data.py    # external dataset loader and label rules
│   ├── evaluate_external.py
│   ├── plot_external_errors.py
│   └── compare_results.py  # internal vs external summary table
├── results/                # figures, metrics, predictions
├── requirements.txt
└── README.md
```

`data/`, `data_external/` and `models/` are created or filled locally and are **not** tracked by git.

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/YoughooCheon/concrete-crack-classification.git
cd concrete-crack-classification

python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Training on the full dataset needs a GPU (a Tesla T4 took 7 min 31 s). On a CPU, use the `--limit` option (see below) for development and testing.

## Data

The datasets are not included in this repository. Download them and place them as shown.

**1. METU Concrete Crack Images for Classification** (training and internal validation)
40,000 patches of 227 × 227 px, 20,000 per class. Source: [Mendeley Data, doi:10.17632/5y9wdsg2zt.2](https://doi.org/10.17632/5y9wdsg2zt.2), also mirrored on Kaggle.

```
data/
├── Positive/    # cracked
└── Negative/    # non-cracked
```

**2. SDNET2018** (external test only)
Over 56,000 patches of 256 × 256 px of bridge decks, walls and pavements. Source: [Utah State University, doi:10.15142/T3TD19](https://doi.org/10.15142/T3TD19), also available on [Kaggle](https://www.kaggle.com/datasets/aniruddhsharma/structural-defects-network-concrete-crack-images).

```
data_external/
├── Decks/       {Cracked, Non-cracked}
├── Pavements/   {Cracked, Non-cracked}
└── Walls/       {Cracked, Non-cracked}
```

The loader decides the label from the name of the parent folder: `Positive`, `Cracked` or a two-letter folder starting with `C` means cracked; `Negative`, `Non-cracked` or a folder starting with `U` means non-cracked. Other folders are ignored. Your own photos can be used as well by putting them in `data_external/Positive` and `data_external/Negative`.

Data locations can be changed with environment variables instead of moving files:

| Variable | Default | Meaning |
|---|---|---|
| `CRACK_DATA` | `./data` | folder with `Positive/` and `Negative/` |
| `CRACK_EXT` | `./data_external` | external test folder |

## Usage

Run every command from the repository root as a module (`python -m src.<name>`).

```bash
# 1. Inspect the data
python -m src.check_data               # counts, image sizes, corrupted files
python -m src.visualize_samples        # results/samples.png

# 2. Train (full data on a GPU)
python -m src.find_lr                  # learning-rate range test
python -m src.train                    # saves models/crack_resnet18.pkl and results/history.csv
python -m src.plot_history             # results/training_curves.png

# 3. Evaluate on the METU validation split
python -m src.evaluate                 # results/metrics.txt, metrics.json
python -m src.plot_confusion           # results/confusion_matrix.png
python -m src.plot_errors              # results/errors.png
python -m src.plot_correct             # results/correct_examples.png

# 4. Evaluate on the external dataset (SDNET2018)
python -m src.evaluate_external        # results/external_metrics.*, external_predictions.csv
python -m src.plot_external_errors     # results/external_missed_cracks.png, external_false_alarms.png
python -m src.compare_results          # results/summary.md

# 5. Classify a single image
python -m src.predict path/to/image.jpg
```

### Options

| Command | Option | Meaning |
|---|---|---|
| `train` | `--limit N` | use only N images (development on CPU) |
| `train` | `--epochs E` | epochs of the second phase (default 3) |
| `train` | `--lr LR` | base learning rate (default 0.002) |
| `find_lr`, `evaluate`, `plot_*` (METU) | `--limit N` | must equal the value used in `train` to get the same validation set |

Quick test on a CPU:

```bash
python -m src.train --limit 2000 --epochs 2
python -m src.evaluate --limit 2000
```

Numbers from a `--limit` run are only for checking that the code works; the validation set is different from the full run.

### Running on Kaggle

```python
!git clone https://github.com/YoughooCheon/concrete-crack-classification
%cd concrete-crack-classification
!pip install -q fastai
%env CRACK_DATA=/kaggle/input/<metu-dataset-folder>
%env CRACK_EXT=/kaggle/input/<sdnet2018-folder>
!python -m src.train
!python -m src.evaluate
!python -m src.evaluate_external
```

Enable the GPU and internet in the notebook settings (internet is needed to download the pretrained weights).

## Method

| Item | Setting |
|---|---|
| Model | ResNet18, ImageNet-pretrained, new two-class head (fastai `vision_learner`) |
| Input | 224 × 224 px, ImageNet mean/std normalisation |
| Split | 80/20 random split of METU (32,000 / 8,000), seed 42, not grouped by source photograph |
| Augmentation (training only) | horizontal and vertical flips, rotation ≤ 15°, zoom ≤ 1.1×, brightness and contrast ≤ 0.2, no warp |
| Training | `fine_tune(3)`: 1 epoch with frozen backbone, then 3 epochs with all layers trainable; batch size 64; Adam, one-cycle schedule, base learning rate 0.002 |
| Metrics | accuracy and precision, recall, F1 of the crack class; decision threshold 0.5 |
| External test | 500 cracked + 500 non-cracked SDNET2018 patches, random sample (seed 42); no SDNET2018 image is used for training or tuning |

Final run: Kaggle notebook, Tesla T4, 7 min 31 s.

## Reproducibility

- **Software of the final run:** Python 3.13, fastai 2.8.12, PyTorch 2.11.0 (CUDA 13.0 build), torchvision 0.26.0, scikit-learn 1.6.1, pandas 2.3.3, matplotlib 3.10.0, Pillow 13.0.0.
- **Seeds:** the data split and the external sample are seeded. Weight initialisation of the new head and augmentation sampling are not, so repeated runs give slightly different numbers.
- **Normalisation:** evaluation adds the ImageNet normalisation to the validation data loader. Without it, the saved model is evaluated on differently scaled inputs and reports a misleadingly low accuracy.
- **Model loading warning:** `load_learner` prints a warning about Python's pickle module. It is expected; only load model files you trained yourself.

## Limitations

- The METU validation split is random at patch level (about 87 patches per source photograph), so the internal score is optimistic.
- One training run only; the confidence intervals describe test-set sampling, not training randomness.
- The external sample is balanced and pooled across decks, pavements and walls. At the natural SDNET2018 crack prevalence (about 15 %), crack precision would be lower than the reported 0.868.
- The error galleries show the most confident errors, not random ones. The explanations of the failures (hairline cracks, hard negatives such as joints and shadows) are hypotheses, not proven causes.
- The task is patch classification only; crack location, length and width are not estimated.

**Possible next steps:** validation grouped by source photograph or structure, hard-negative mining and stronger photometric augmentation, a precision–recall analysis for a high-recall operating point, Grad-CAM inspection, and segmentation to measure crack width.

## Data credits

- Özgenel, Ç. F. (2019). *Concrete Crack Images for Classification* (Version 2). Mendeley Data. https://doi.org/10.17632/5y9wdsg2zt.2
- Dorafshan, S., Thomas, R. J., & Maguire, M. (2018). SDNET2018: An annotated image dataset for non-contact concrete crack detection using deep convolutional neural networks. *Data in Brief, 21*, 1664–1668. https://doi.org/10.1016/j.dib.2018.11.015

Please follow the terms of use of both datasets.
