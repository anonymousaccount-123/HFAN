# HFAN: Pathology-guided Feature Augmentation Network

Breast cancer molecular subtype classification from DCE-MRI using:
- **Module A** — Pseudo-RGB batch-folding + ResNet-18 feature extraction
- **Module B** — Residual Synthetic Generation (RSG) for class imbalance
- **Module C** — Pathology-guided supervision (orthogonality + contrastive loss)

## Installation

```bash
pip install -r requirements.txt
```

## Data

Place your data as follows:

```
HFAN/
├── data_root/          # one .npz per patient (keys: 'peak', 'sub'), each [5, H, W]
└── merged.csv          # columns: PatientID, MolSubtype (0/1/2), pathology (0/1/NaN)
```

## Training

```bash
python train.py \
    --data_root /path/to/processed_npz \
    --csv_path  /path/to/merged.csv \
    --output_dir results/pfan
```

Key arguments (see `configs/default.yaml` for all defaults):

| Argument | Default | Description |
|---|---|---|
| `--backbone` | `resnet18_imagenet` | Encoder backbone |
| `--lambda_orth` | `0.01` | Orthogonality loss weight |
| `--lambda_cc` | `0.02` | Contrastive loss weight |
| `--rsg_gamma` | `1.5` | RSG residual scaling factor |
| `--rsg_start_epoch` | `30` | Epoch to activate RSG |

## Outputs

```
results/
├── best_model_fold{1..5}.pth   # best checkpoint per fold
├── Fold_{1..5}_Curves.png      # loss / B-Acc training curves
├── results.xlsx                # per-fold + mean metrics
└── summary.json                # JSON summary
```

## Project Structure

```
HFAN/
├── train.py              # main training script
├── models/
│   ├── pfan.py           # HFAN model (encoder + molecular head + pathology branch)
│   └── backbone.py       # backbone factory (ResNet-18/50, DINOv2)
├── data/
│   └── dataset.py        # DukeDataset
├── utils/
│   ├── losses.py         # orthogonal_loss, pathology_conditional_contrastive_loss
│   ├── rsg.py            # RSG feature synthesis
│   ├── augment.py        # batch augmentation
│   └── metrics.py        # evaluation metrics + plotting
├── configs/
│   └── default.yaml      # hyperparameter reference
└── requirements.txt
```

## Label Mapping

| Index | Subtype |
|---|---|
| 0 | HR+/HER2− (majority) |
| 1 | HER2-enriched |
| 2 | Triple-Negative (TNBC) |
