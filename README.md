# Nighttime Vehicle Detection with YOLOv11

**Pseudo-Label Assisted Contrastive Learning Domain Adaptation for YOLOv11-Based Vehicle Detection in Low-Light Conditions**

Internship project at NIT Calicut (Deep Learning and Computer Vision, 2 months).

## Problem

Detectors trained on daytime images perform poorly at night because of domain shift: illumination changes, glare, noise and little labeled nighttime data. This project adapts YOLOv11 to nighttime scenes using unlabeled nighttime images.

## Approach

- **Dataset:** BDD100K (not included; download from the [official site](https://www.vis.xyz/bdd100k/) and check its license).
- **Pseudo-labeling:** the model's predictions on unlabeled nighttime images are used as training labels for adaptation.
- **Object-level contrastive learning:** ROI-pooled backbone features trained with the NT-Xent loss.

## Experiments (Ablation)

| # | Model |
|---|---|
| 1 | YOLOv11 (baseline) |
| 2 | YOLOv11 + Pseudo Labels |
| 3 | YOLOv11 + Contrastive Learning |
| 4 | YOLOv11 + Pseudo Labels + Contrastive Learning |

The combined model (4) performed best on nighttime data.

## Results (Nighttime, Combined Framework)

| Metric | Value |
|---|---|
| Precision | 0.601 |
| F1-score | 0.414 |
| mAP@50–95 | 0.212 |

Nighttime precision improved by **12.8 percentage points** over the baseline. Plots are in `results/`.

## What I Implemented

- Pseudo-label assisted domain adaptation pipeline
- Object-level contrastive learning (ROI-pooled features, NT-Xent) as modifications to the Ultralytics source
- Feature extraction, t-SNE visualization and the ablation experiments

Used from existing work: the Ultralytics YOLOv11 framework and `yolo11s.pt` pretrained weights, and the BDD100K dataset.

## Structure

```
configs/   dataset YAML files
scripts/   training, feature extraction, visualization
src/       modified Ultralytics package
results/   curves, sample detections, t-SNE plots
```

## Setup

```bash
pip install -r requirements.txt
pip install -e src/
```

Edit the paths in `configs/*.yaml` to point to your BDD100K copy. TODO: add the training and evaluation commands.

## License

AGPL-3.0, because this repo contains modified Ultralytics code. See `LICENSE`.

## Acknowledgements

NIT Calicut, [Ultralytics](https://github.com/ultralytics/ultralytics), and [BDD100K](https://www.vis.xyz/bdd100k/).
