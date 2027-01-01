# Visual status of Stage 3 pressure injuries

Source code for a study of whether images labelled Stage 3 look intermediate between Stages 2 and 4,
like a mixture of them, or like a distinct group. It uses held-out-stage learning with YOLOv8s-cls,
ResNet-18 and Swin-T.

Research code only. It is not a diagnostic tool and gives no treatment advice. "Stage 3" means Stage 3 as labelled in the dataset.

## Not included

- **Images.** The code expects the Pressure Injury Images Dataset (PIID); request it from its authors at
  https://github.com/FU-MedicalAI/PIID. Place the images in folders `1` to `4` under the path set as `image_root` in `config.yaml`.
- **`data/`, `results/` and trained weights**, including the manifest with the folds and the reviewed duplicate pairs.
  Without the reviewed pairs, a manifest built from scratch can differ from the one used in the study.
- **`EXPERIMENT_PLAN.md`**, the analysis plan that some comments refer to.

## Setup

Python 3.12 and, for the pinned versions, a CUDA 12.1 GPU.

    python -m venv .venv
    pip install -r requirements.txt

## Order of the scripts

| Step | Command |
|---|---|
| Find duplicates, group images, make folds | `python src/sift_check.py`, `python src/data.py pairs` |
| Choose the number of epochs | `python src/select_epochs.py` |
| Train E1–E4 (five seeds) | `python src/train.py --seeds 0 1 2 3 4` |
| Train E5 (label noise) | `python src/train.py --models resnet18 --exps E5_10 E5_20 E5_30 E5_40 --seeds 0 1 2` |
| Estimates, confidence intervals, figures | `python src/analyze.py`, `python src/bootstrap.py`, `python src/figures.py` |
| E6, held-out-neighbour test | `python src/e6_train.py`, `python src/e6_analyze.py` |
| E7, file size and fine detail | `python src/e7_analyze.py a`, `python src/e6_train.py --lowres`, `python src/e7_analyze.py b` |

`src/stats.py` holds the matched AUC and the mixture test. Finished runs are skipped, so training can be stopped and resumed.

## Tests

`python -m pytest tests` needs the images and `data/manifest.csv`; the tests that read them fail without these files.
