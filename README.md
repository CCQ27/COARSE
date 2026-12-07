# Making Supervision Spatial: Learning From Clinical Text for Opportunistic Colorectal Cancer Screening on Routine CT

Official repository for **COARSE**.

The core model code, preprocessing scripts, and training pipeline will be released in stages.

## Overview

COARSE is a weakly supervised multi-view framework for opportunistic colorectal cancer (CRC) screening and lesion localization on routine abdominal and pelvic CT, trained with patient-level labels and clinical text without tumor masks or bounding boxes. At inference, COARSE uses CT images and a frozen non-CRC reference bank to output one screening probability per examination and one review point per series.

## Directory Structure

```text
COARSE/
├── data/
│   ├── __init__.py
│   └── dataset.py            # Dataset and manifest loaders
├── utils/
│   ├── __init__.py
│   ├── metrics.py            # Classification and localization metrics
│   └── runtime.py            # JSON and tensor helpers
├── config.py                 # Split keys and relative data paths
├── eval.py                   # Evaluation
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

Tested on Linux with Python 3.12 and PyTorch 2.10.0.

```bash
git clone https://github.com/CCQ27/COARSE.git
cd COARSE

conda create -n coarse python=3.12 -y
conda activate coarse

# For a specific CUDA build of PyTorch 2.10.0, see https://pytorch.org/get-started/locally/
pip install -r requirements.txt
```

## Data

The hospital cohorts (PUTH, CCH, ZJU, and RT) and the non-CRC reference bank are not publicly available due to patient privacy and institutional restrictions. The public MSD colon cohort is available from the Medical Segmentation Decathlon:

- **MSD Task10 Colon**: [Medical Segmentation Decathlon](https://medicaldecathlon.com/)

Public pretrained models used in preprocessing:

- [MIC-DKFZ BodyPartRegression](https://github.com/MIC-DKFZ/BodyPartRegression)
- `ViT-S/16` via [timm](https://github.com/huggingface/pytorch-image-models)

### Expected Layout

Evaluation scripts default to `--data-root ./data` (or `COARSE_DATA_ROOT`); individual directories can be overridden via `--manifests-dir`, `--inputs-dir`, and `--reference-dir`.

```text
./data/
├── manifests/
│   ├── folds/fold{0..4}_{val,test}.json
│   └── {cch,zju,rt,msd}.json
├── inputs/
│   ├── geometry/<sid>.npz
│   ├── meta/<sid>.json
│   └── feat/{thin,slab}/
└── reference/
    ├── memory_f{0..4}_{thin,slab}.npz
    ├── knn_f{0..4}/{thin,slab}/<sid>.npz
    ├── support_geometry.json
    ├── calibration_partitions.json
    └── localization_mapping.json
```

## Evaluate Saved Predictions

```bash
python eval.py \
  --mode classification \
  --predictions ./outputs/preds_f0.json \
  --fold 0 \
  --splits val test cch zju \
  --data-root ./data \
  --output ./outputs/eval_classification_f0.json
```

With a custom manifest:

```bash
python eval.py \
  --mode classification \
  --predictions ./outputs/custom_preds.json \
  --manifest ./data/custom_exams.json \
  --output ./outputs/custom_eval.json
```

## Checkpoint Inference

Enabled once the core model code and checkpoints are released:

```bash
python eval.py \
  --mode classification \
  --checkpoint ./checkpoints/best.pt \
  --fold 0 \
  --data-root ./data \
  --output ./outputs/eval_classification_f0.json
```

## Acknowledgements

We thank the authors of [BodyPartRegression](https://github.com/MIC-DKFZ/BodyPartRegression), [timm](https://github.com/huggingface/pytorch-image-models), and [TransMIL](https://github.com/szc19990412/TransMIL) for making their code and pretrained models publicly available, and the Medical Segmentation Decathlon organizers for providing the public colon CT dataset.

## License

Released under the GPL-3.0 license. See [LICENSE](./LICENSE) for details.

## Citation

Citation details will be updated upon publication.
