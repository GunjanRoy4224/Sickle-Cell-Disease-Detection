# Sickle Cell Disease Detection — Recruiter Demo Dashboard

Lightweight, interactive Streamlit demonstration for **AI-Based Sickle Cell Disease Detection** (`Swin-Base Transformer` vs. `ResNet50`).

## Local Setup & Run

Run from the **repository root**:

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py --server.port 8501
```

Open `http://localhost:8501` in your browser.

## Trained Model Weights Prerequisite

Trained `.pth` checkpoints (`best_model_swin_base_patch4_window7_224.pth`, `best_model_resnet50.pth`) are excluded from Git due to file size.

- **If weights are present locally** in the repo root (or `models/` / `weights/`), the dashboard runs genuine PyTorch inference and Grad-CAM overlays on uploaded images (in-memory only, never saved to disk).
- **If weights are absent** (e.g., on Streamlit Community Cloud), the dashboard runs in **Showcase / Evaluation Mode** using the committed `results/metrics_*.json` and `results/thresholds.json` artifacts—never using untrained weights or fabricated predictions.

To generate weights locally:
```bash
python main.py
```

## Streamlit Community Cloud Deployment

- **Repository:** `GunjanRoy4224/Sickle-Cell-Disease-Detection`
- **Branch:** `main`
- **Main file path:** `dashboard/app.py`
- **Dependencies:** `dashboard/requirements.txt` (Streamlit Cloud will detect `dashboard/requirements.txt` or you can point it to `dashboard/requirements.txt`)
