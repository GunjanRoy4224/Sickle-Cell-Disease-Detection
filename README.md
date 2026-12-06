# Sickle Cell Detection: Swin Transformer vs ResNet50

Binary classification of blood-smear microscopy images with explainability (Grad-CAM) and a Streamlit demo. The project compares a Vision Transformer (Swin-Base) against a CNN baseline (ResNet50) and tunes the decision threshold toward high recall, since a missed positive is the costly error.

**Live Dashboard:** https://sickle-cell-disease-detection.streamlit.app/

> Research demo. Not a medical device and not for diagnosis.

## Results

Threshold selected on the **validation split** to target 95% recall; test set (57 images, 10% stratified hold-out, seed 42) used only for final evaluation. Results written to `results/metrics_<model>.json`.

| Model | Test accuracy | Positive-class F1 | ROC-AUC | Threshold (val) |
|---|:---:|:---:|:---:|:---:|
| Swin-Base (`swin_base_patch4_window7_224`) | 96.49% | 0.9756 | 0.9905 | 0.691 |
| ResNet50 | 85.96% | 0.9024 | 0.9540 | 0.503 |

The test split is small (57 images), so a gap of a few images is within noise. In the latest GPU run, Swin-Base achieves higher test accuracy (96.49% vs 85.96%), precision (100.00% vs 92.50%), recall (95.24% vs 88.10%), and ROC-AUC (0.9905 vs 0.9540) at its validation-selected threshold. `main.py` selects the threshold on the validation split and writes `results/metrics_<model>.json` (accuracy, precision, recall, F1, ROC-AUC, confusion matrix at the validation-selected threshold and at 0.5).

## Method

```mermaid
flowchart LR
    A[Kaggle dataset<br/>via kagglehub] --> B[Stratified 80/10/10 split<br/>seed 42]
    B --> C[Optuna search<br/>lr, weight decay<br/>10 trials x 5 epochs]
    C --> D[Final training<br/>15 epochs, AMP]
    D --> E[Threshold for 95% recall<br/>chosen on validation]
    E --> F[Test evaluation<br/>+ Smooth Grad-CAM]
    F --> G[Streamlit demo]
```

- **Imbalance:** `WeightedRandomSampler` instead of synthetic oversampling.
- **Tuning:** Optuna (TPE) with a median pruner; best validation AUC selects hyperparameters and checkpoints.
- **Efficiency:** mixed precision (AMP) and batch size 8 so Swin-Base trains on a 4 GB GPU.
- **Explainability:** Grad-CAM with augmentation and eigen smoothing to inspect where the model looks. Heatmaps help debugging; they do not prove clinical validity.

## Quick start

```bash
git clone https://github.com/GunjanRoy4224/Sickle-Cell-Disease-Detection.git
cd Sickle-Cell-Disease-Detection
pip install -r requirements.txt

python main.py                  # trains both models, saves weights, results/*.json and Grad-CAM figures
streamlit run dashboard/app.py  # recruiter-ready demo dashboard (evaluation + live Grad-CAM when weights exist)
streamlit run app.py            # original minimal inference app
```

The dashboard reads default thresholds and evaluation metrics from `results/thresholds.json` and `results/metrics_*.json` (written by `main.py`).

## Structure

```text
main.py            tuning, training, threshold selection, evaluation
app.py             original minimal Streamlit app
dashboard/         recruiter-ready Streamlit demo (app.py, requirements.txt, README.md)
src/               config, data setup, model factory (timm), training engine, Grad-CAM, utilities
```

## Limitations

- Small test set; no cross-validation or confidence intervals yet.
- Single public dataset; no external validation.
- Weights are not committed; run `main.py` to produce them.
