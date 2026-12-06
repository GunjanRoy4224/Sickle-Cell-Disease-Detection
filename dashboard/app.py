"""
Recruiter-Ready Research Demonstration Dashboard
Project: AI-Based Sickle Cell Disease Detection
Uses existing src/ modules and committed results/*.json artifacts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

# Ensure repository root is importable when run from repo root or dashboard/
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"

MODEL_SPECS = {
    "Swin-Base Transformer": {
        "model_key": "swin_base_patch4_window7_224",
        "metrics_file": RESULTS_DIR / "metrics_swin_base_patch4_window7_224.json",
        "weight_candidates": [
            REPO_ROOT / "best_model_swin_base_patch4_window7_224.pth",
            REPO_ROOT / "models" / "best_model_swin_base_patch4_window7_224.pth",
            REPO_ROOT / "weights" / "best_model_swin_base_patch4_window7_224.pth",
        ],
        "default_threshold": 0.2269287109375,
        "params_note": "Hierarchical Vision Transformer (224x224, patch 4, window 7)",
    },
    "ResNet50": {
        "model_key": "resnet50",
        "metrics_file": RESULTS_DIR / "metrics_resnet50.json",
        "weight_candidates": [
            REPO_ROOT / "best_model_resnet50.pth",
            REPO_ROOT / "models" / "best_model_resnet50.pth",
            REPO_ROOT / "weights" / "best_model_resnet50.pth",
        ],
        "default_threshold": 0.358642578125,
        "params_note": "Deep Residual CNN (50 layers, 224x224 input)",
    },
}


# -----------------------------------------------------------------------------
# Page Config & Restrained Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Sickle Cell Disease Detection | Research Demo",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1200px; }
        .hero-card {
            background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 100%);
            border: 1px solid #dbeafe;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1rem;
        }
        .hero-title { font-size: 1.65rem; font-weight: 700; color: #0f172a; margin: 0 0 0.35rem 0; }
        .hero-sub { font-size: 0.98rem; color: #334155; margin: 0; line-height: 1.5; }
        .badge-row { margin-top: 0.75rem; display: flex; flex-wrap: wrap; gap: 0.45rem; }
        .badge {
            display: inline-block;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: #1e293b;
            border-radius: 999px;
            padding: 0.2rem 0.65rem;
            font-size: 0.78rem;
            font-weight: 600;
        }
        .disclaimer-box {
            background: #fffbeb;
            border-left: 4px solid #d97706;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            color: #78350f;
            font-size: 0.9rem;
            margin-bottom: 1rem;
        }
        [data-testid="stMetricValue"] { font-size: 1.35rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Helpers (Read Committed Artifacts Only)
# -----------------------------------------------------------------------------
@st.cache_data
def load_json_file(path_str: str) -> dict | None:
    p = Path(path_str)
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def find_weight_path(candidates: list[Path]) -> Path | None:
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


@st.cache_resource
def load_trained_model(model_key: str, weight_path_str: str):
    """Load trained PyTorch model from local .pth checkpoint (never untrained)."""
    import torch
    from src.model import get_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_model(model_key, pretrained=False)
    state = torch.load(weight_path_str, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, device


def run_genuine_inference(model, device: str, model_key: str, pil_img: Image.Image, threshold: float):
    """Run real inference + Grad-CAM using existing src/ modules without saving to disk."""
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    from torchvision import transforms
    from src.explainability import reshape_transform

    img_rgb = pil_img.convert("RGB")
    tfms = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    tensor = tfms(img_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(tensor)
        prob_positive = float(torch.sigmoid(logits).item())

    pred_label = "Positive class" if prob_positive >= threshold else "Negative class"

    # Grad-CAM matching src/explainability.py target layers & smoothing
    w, h = img_rgb.size
    crop = min(w, h)
    cropped = img_rgb.crop(((w - crop) / 2, (h - crop) / 2, (w + crop) / 2, (h + crop) / 2))
    display_img = cropped.resize((224, 224))
    cam_tensor = tfms(display_img).unsqueeze(0).to(device)

    if "swin" in model_key.lower():
        target_layer = model.layers[-2].blocks[-1].norm2
        cam = GradCAM(model=model, target_layers=[target_layer], reshape_transform=reshape_transform)
    else:
        target_layer = model.layer4[-1]
        cam = GradCAM(model=model, target_layers=[target_layer])

    grayscale_cam = cam(
        input_tensor=cam_tensor,
        targets=[ClassifierOutputTarget(0)],
        aug_smooth=True,
        eigen_smooth=True,
    )[0]
    rgb_float = np.array(display_img).astype(np.float32) / 255.0
    cam_overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True)
    return prob_positive, pred_label, cam_overlay


def plot_confusion_matrix(cm: list[list[int]], title: str, vmax: int):
    fig, ax = plt.subplots(figsize=(3.8, 3.2))
    arr = np.array(cm)
    ax.imshow(arr, cmap="Blues", vmin=0, vmax=vmax)
    labels = ["Negative", "Positive"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=9)
    ax.set_ylabel("Actual Class", fontsize=9)
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=8)

    thresh = vmax / 2.0 if vmax else 0
    for i in range(2):
        for j in range(2):
            color = "white" if arr[i, j] > thresh else "#0f172a"
            ax.text(j, i, f"{arr[i, j]}", ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_model_comparison(swin_m: dict, res_m: dict):
    metrics_names = [
        "Test Accuracy",
        "Pos Precision",
        "Pos Recall",
        "Pos F1",
        "ROC-AUC",
    ]
    swin_vals = [
        swin_m["at_validation_threshold"]["accuracy"],
        swin_m["at_validation_threshold"]["precision"],
        swin_m["at_validation_threshold"]["recall"],
        swin_m["at_validation_threshold"]["f1"],
        swin_m["roc_auc"],
    ]
    res_vals = [
        res_m["at_validation_threshold"]["accuracy"],
        res_m["at_validation_threshold"]["precision"],
        res_m["at_validation_threshold"]["recall"],
        res_m["at_validation_threshold"]["f1"],
        res_m["roc_auc"],
    ]

    x = np.arange(len(metrics_names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    swin_t = swin_m["threshold_selected_on_validation"]
    res_t = res_m["threshold_selected_on_validation"]
    b1 = ax.bar(x - width / 2, swin_vals, width, label=f"Swin-Base (thresh {swin_t:.4f})", color="#2563eb")
    b2 = ax.bar(x + width / 2, res_vals, width, label=f"ResNet50 (thresh {res_t:.4f})", color="#0f766e")

    ax.set_ylim(0.75, 1.05)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names, fontsize=9)
    ax.set_ylabel("Score (0.0 – 1.0)", fontsize=9)
    ax.set_title("Held-Out Test Comparison at Validation-Selected Thresholds (n = 57)", fontsize=10, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")

    for bars in (b1, b2):
        for idx, bar in enumerate(bars):
            h = bar.get_height()
            lbl = f"{h:.4f}" if idx == 4 else f"{h*100:.2f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, lbl, ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Load Committed Artifacts
# -----------------------------------------------------------------------------
swin_metrics = load_json_file(str(MODEL_SPECS["Swin-Base Transformer"]["metrics_file"]))
res_metrics = load_json_file(str(MODEL_SPECS["ResNet50"]["metrics_file"]))
thresholds_json = load_json_file(str(RESULTS_DIR / "thresholds.json")) or {}

swin_weight = find_weight_path(MODEL_SPECS["Swin-Base Transformer"]["weight_candidates"])
res_weight = find_weight_path(MODEL_SPECS["ResNet50"]["weight_candidates"])

# -----------------------------------------------------------------------------
# Sidebar Navigation & Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Navigation")
    section = st.radio(
        "Go to section",
        [
            "Project Overview",
            "Live Image & Grad-CAM",
            "Model Performance",
            "Methodology & Limitations",
        ],
        label_visibility="collapsed",
    )

    st.divider()
    st.markdown("### Model Configuration")
    selected_model_label = st.selectbox(
        "Architecture",
        list(MODEL_SPECS.keys()),
    )
    spec = MODEL_SPECS[selected_model_label]
    val_thresh = float(thresholds_json.get(spec["model_key"], spec["default_threshold"]))
    st.caption(f"Validation-selected default threshold: `{val_thresh:.7f}`")

    with st.expander("Advanced / Experiment with Threshold", expanded=False):
        decision_threshold = st.slider(
            "Experimental Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=val_thresh,
            step=0.01,
            format="%.4f",
            help=(
                "Adjusts the false-positive vs. false-negative trade-off for live image predictions only. "
                "Does not retrain the model or alter committed test metrics."
            ),
        )
        st.caption(
            f"Default: `{val_thresh:.7f}` (selected on validation for >=95% recall; "
            "does not guarantee 95% recall on unseen uploads)."
        )
    is_manual_threshold = abs(decision_threshold - val_thresh) > 1e-6

    active_weight = find_weight_path(spec["weight_candidates"])
    st.divider()
    st.markdown("### Runtime Mode")
    if active_weight is not None:
        st.success(f"Trained weights found:\n`{active_weight.name}`")
    else:
        st.warning("Showcase / Evaluation Mode\n\nTrained `.pth` weights are not present locally or in Git.")

    st.caption("Research demo only — not a clinical diagnostic tool.")


# -----------------------------------------------------------------------------
# Header & Research Disclaimer
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">AI-Based Sickle Cell Disease Detection</div>
        <p class="hero-sub">
            Automated classification and Grad-CAM explainability on blood-smear microscopy images
            comparing <strong>Swin-Base Transformer</strong> and <strong>ResNet50</strong>.
        </p>
        <div class="badge-row">
            <span class="badge">PyTorch &amp; timm</span>
            <span class="badge">Optuna HPO (10 Trials)</span>
            <span class="badge">Validation Recall-Calibrated Thresholds</span>
            <span class="badge">Grad-CAM Explainability</span>
            <span class="badge">57-Image Held-Out Test Set</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="disclaimer-box">
        <strong>Research Demonstration Notice:</strong> This application is an experimental academic demonstration
        evaluated on a 57-image held-out test split. It has <strong>not</strong> undergone external clinical validation
        and must <strong>not</strong> be used for medical diagnosis.
    </div>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# Section A: Project Overview
# -----------------------------------------------------------------------------
if section == "Project Overview":
    st.subheader("Problem & Workflow")
    col1, col2 = st.columns([1.3, 1.0], gap="large")

    with col1:
        st.markdown(
            """
            Manual microscopic screening of peripheral blood smears for sickle-shaped red blood cells is
            time-intensive and subject to inter-observer variability. This project investigates automated
            binary classification (**Positive** vs. **Negative**) of blood-smear microscopy images with
            sensitivity-prioritized thresholding and visual explainability.

            **End-to-End Pipeline:**
            1. **Image Input:** Blood-smear microscopy image (`224 x 224` RGB).
            2. **Stratified Split & Sampling:** `80 / 10 / 10` train/val/test (`SEED=42`) with `WeightedRandomSampler` for class imbalance.
            3. **Architecture & HPO:** `Swin-Base` (`swin_base_patch4_window7_224`) and `ResNet50` tuned via Optuna (10 trials, 5-epoch search, 15-epoch final training, AMP).
            4. **Threshold Calibration:** Validation precision–recall curve tuned for `>=95%` recall to limit false negatives.
            5. **Explainability:** `Grad-CAM` overlays highlight spatial regions driving the model's prediction.
            """
        )

    with col2:
        st.markdown("**Architectures Compared**")
        if swin_metrics is not None:
            sm_o = swin_metrics["at_validation_threshold"]
            st.info(
                "**Swin-Base Transformer**\n"
                "- Hierarchical shifted-window self-attention\n"
                f"- Test Accuracy: **{sm_o['accuracy']*100:.2f}%** | Pos Recall: **{sm_o['recall']*100:.2f}%** | ROC-AUC: **{swin_metrics['roc_auc']:.4f}**\n"
                f"- Validation-selected threshold: `{swin_metrics['threshold_selected_on_validation']:.7f}`"
            )
        if res_metrics is not None:
            rm_o = res_metrics["at_validation_threshold"]
            st.info(
                "**ResNet50**\n"
                "- 50-layer residual convolutional network\n"
                f"- Test Accuracy: **{rm_o['accuracy']*100:.2f}%** | Pos Recall: **{rm_o['recall']*100:.2f}%** | ROC-AUC: **{res_metrics['roc_auc']:.4f}**\n"
                f"- Validation-selected threshold: `{res_metrics['threshold_selected_on_validation']:.7f}`"
            )


# -----------------------------------------------------------------------------
# Section B & C: Live Image Demonstration & Grad-CAM Explainability
# -----------------------------------------------------------------------------
elif section == "Live Image Demonstration" or section == "Live Image & Grad-CAM":
    st.subheader("Live Blood-Smear Inference & Grad-CAM Explainability")

    with st.expander("How to Try This Demo", expanded=True):
        st.markdown(
            "- **Supported input:** Upload a `JPG`, `JPEG`, or `PNG` blood-smear microscopy image (processed in memory only).\n"
            "- **Live inference requirement:** Actual predictions and Grad-CAM overlays require the trained `.pth` model weights.\n"
            "- **Research notice:** Outputs are experimental research demonstrations, not clinical diagnoses."
        )

    if active_weight is None:
        st.warning(
            f"**Trained weights for {selected_model_label} are not available.**\n\n"
            "Trained `.pth` checkpoints (~98 MB ResNet50 / ~350 MB Swin-Base) are excluded from Git and were not found locally. "
            "To preserve scientific integrity, this dashboard **never** runs inference with untrained/random weights or fabricates predictions."
        )
        st.markdown("**How to enable live inference & Grad-CAM locally:**")
        st.code(
            "# From the repository root:\n"
            "python main.py\n"
            "# Generates best_model_swin_base_patch4_window7_224.pth and best_model_resnet50.pth\n"
            "# Then relaunch: streamlit run dashboard/app.py --server.port 8501",
            language="bash",
        )
        st.info(
            "You can inspect all committed evaluation metrics, confusion matrices, and model comparisons "
            "in the **Model Performance** section."
        )

    uploaded_file = st.file_uploader(
        "Upload a blood-smear microscopy image (JPG, JPEG, PNG — processed in memory only)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        try:
            pil_img = Image.open(uploaded_file)
            pil_img.verify()
            uploaded_file.seek(0)
            pil_img = Image.open(uploaded_file).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            st.error(f"Invalid or corrupted image file: {exc}")
            pil_img = None

        if pil_img is not None:
            if active_weight is None:
                st.image(pil_img, caption="Uploaded image (preview only — inference disabled until trained weights exist)", width=340)
            else:
                with st.spinner(f"Running {selected_model_label} inference and Grad-CAM..."):
                    try:
                        model, device = load_trained_model(spec["model_key"], str(active_weight))
                        prob_pos, pred_label, cam_overlay = run_genuine_inference(
                            model, device, spec["model_key"], pil_img, decision_threshold
                        )
                    except Exception as exc:
                        st.error(f"Inference failed: {exc}")
                        prob_pos = None

                if prob_pos is not None:
                    if is_manual_threshold:
                        st.warning(
                            f"Experimental result: Using manually adjusted threshold `{decision_threshold:.4f}` "
                            f"(validation-selected default is `{val_thresh:.7f}`)."
                        )
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Model Prediction", pred_label)
                    m2.metric("Model Probability (Positive)", f"{prob_pos:.4f}")
                    m3.metric("Decision Threshold", f"{decision_threshold:.4f}")

                    c1, c2 = st.columns(2, gap="medium")
                    with c1:
                        st.image(pil_img, caption="Original Input Image", use_container_width=True)
                    with c2:
                        st.image(cam_overlay, caption=f"Grad-CAM Overlay ({selected_model_label})", use_container_width=True)

                    st.caption(
                        "Grad-CAM highlights spatial regions (warmer colors) in the final feature/attention block "
                        "that contributed most strongly to the positive-class logit."
                    )


# -----------------------------------------------------------------------------
# Section D: Model Performance (Committed JSONs Only)
# -----------------------------------------------------------------------------
elif section == "Model Performance":
    st.subheader("Committed Held-Out Test Evaluation (n = 57 Images)")
    st.caption(
        "Source: `results/metrics_swin_base_patch4_window7_224.json`, `results/metrics_resnet50.json`, "
        "and `results/thresholds.json` evaluated at each model's validation-selected threshold."
    )

    if swin_metrics is None or res_metrics is None:
        st.error("Committed metric JSON files (`results/metrics_*.json`) were not found.")
    else:
        regime_key = "at_validation_threshold"

        # KPI Row
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown("#### Swin-Base Transformer")
            sm = swin_metrics[regime_key]
            k1, k2, k3 = st.columns(3)
            k1.metric("Test Accuracy", f"{sm['accuracy']*100:.2f}%")
            k2.metric("Pos Precision", f"{sm['precision']*100:.2f}%")
            k3.metric("Pos Recall", f"{sm['recall']*100:.2f}%")
            k4, k5, _ = st.columns(3)
            k4.metric("Pos F1", f"{sm['f1']*100:.2f}%")
            k5.metric("ROC-AUC", f"{swin_metrics['roc_auc']:.4f}")
            st.caption(f"Validation-selected threshold: `{swin_metrics['threshold_selected_on_validation']:.7f}` | Test images: `57`")

        with c2:
            st.markdown("#### ResNet50")
            rm = res_metrics[regime_key]
            k1, k2, k3 = st.columns(3)
            k1.metric("Test Accuracy", f"{rm['accuracy']*100:.2f}%")
            k2.metric("Pos Precision", f"{rm['precision']*100:.2f}%")
            k3.metric("Pos Recall", f"{rm['recall']*100:.2f}%")
            k4, k5, _ = st.columns(3)
            k4.metric("Pos F1", f"{rm['f1']*100:.2f}%")
            k5.metric("ROC-AUC", f"{res_metrics['roc_auc']:.4f}")
            st.caption(f"Validation-selected threshold: `{res_metrics['threshold_selected_on_validation']:.7f}` | Test images: `57`")

        st.divider()
        cm_swin = swin_metrics[regime_key]["confusion_matrix"]
        cm_res = res_metrics[regime_key]["confusion_matrix"]
        shared_vmax = max(max(max(row) for row in cm_swin), max(max(row) for row in cm_res))

        chart_col, cm1_col, cm2_col = st.columns([1.45, 1.0, 1.0], gap="medium")
        with chart_col:
            fig_comp = plot_model_comparison(swin_metrics, res_metrics)
            st.pyplot(fig_comp, use_container_width=True)
            plt.close(fig_comp)

        with cm1_col:
            fig_cm1 = plot_confusion_matrix(
                cm_swin,
                f"Swin-Base (Val Threshold {swin_metrics['threshold_selected_on_validation']:.4f})",
                vmax=shared_vmax,
            )
            st.pyplot(fig_cm1, use_container_width=True)
            plt.close(fig_cm1)

        with cm2_col:
            fig_cm2 = plot_confusion_matrix(
                cm_res,
                f"ResNet50 (Val Threshold {res_metrics['threshold_selected_on_validation']:.4f})",
                vmax=shared_vmax,
            )
            st.pyplot(fig_cm2, use_container_width=True)
            plt.close(fig_cm2)

        st.markdown("#### Detailed Comparison Table (Committed `results/*.json`, Validation-Selected Thresholds)")
        summary_df = pd.DataFrame(
            [
                {
                    "Model": "Swin-Base",
                    "Val Threshold": f"{swin_metrics['threshold_selected_on_validation']:.7f}",
                    "Test Images": swin_metrics["n_test"],
                    "Test Accuracy": f"{swin_metrics['at_validation_threshold']['accuracy']*100:.2f}%",
                    "Pos Precision": f"{swin_metrics['at_validation_threshold']['precision']*100:.2f}%",
                    "Pos Recall": f"{swin_metrics['at_validation_threshold']['recall']*100:.2f}%",
                    "Pos F1": f"{swin_metrics['at_validation_threshold']['f1']*100:.2f}%",
                    "ROC-AUC": f"{swin_metrics['roc_auc']:.4f}",
                },
                {
                    "Model": "ResNet50",
                    "Val Threshold": f"{res_metrics['threshold_selected_on_validation']:.7f}",
                    "Test Images": res_metrics["n_test"],
                    "Test Accuracy": f"{res_metrics['at_validation_threshold']['accuracy']*100:.2f}%",
                    "Pos Precision": f"{res_metrics['at_validation_threshold']['precision']*100:.2f}%",
                    "Pos Recall": f"{res_metrics['at_validation_threshold']['recall']*100:.2f}%",
                    "Pos F1": f"{res_metrics['at_validation_threshold']['f1']*100:.2f}%",
                    "ROC-AUC": f"{res_metrics['roc_auc']:.4f}",
                },
            ]
        )
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        st.caption(
            f"Confusion matrices and metrics above correspond strictly to the validation-selected thresholds "
            f"(`{swin_metrics['threshold_selected_on_validation']:.7f}` and `{res_metrics['threshold_selected_on_validation']:.7f}`). "
            "Committed JSONs store summary metrics and confusion matrices rather than per-sample test probabilities, "
            "so continuous ROC curves are not plotted from synthetic points."
        )


# -----------------------------------------------------------------------------
# Section E: Methodology & Limitations
# -----------------------------------------------------------------------------
elif section == "Methodology & Limitations":
    st.subheader("Methodology & Limitations")
    col1, col2 = st.columns(2, gap="large")

    with col1:
        swin_t_str = f"{swin_metrics['threshold_selected_on_validation']:.7f}" if swin_metrics else "N/A"
        res_t_str = f"{res_metrics['threshold_selected_on_validation']:.7f}" if res_metrics else "N/A"
        st.markdown(
            f"""
            #### Training & Evaluation Methodology
            - **Dataset:** Kaggle `fenicxs/sickle-cell-anaemia`, stratified `80 / 10 / 10` split (`SEED = 42`), yielding a **57-image held-out test set** (`15` Negative, `42` Positive).
            - **Class Imbalance:** Handled via `WeightedRandomSampler` with inverse class-frequency weights.
            - **Hyperparameter Optimization:** `Optuna` (`10` trials, `5` epochs per trial, `MedianPruner`) maximizing validation ROC-AUC, followed by `15`-epoch final training with `AdamW`, `CosineAnnealingLR`, and `AMP`.
            - **Threshold Selection:** Selected on the **validation** precision–recall curve to target `>=95%` recall (`{swin_t_str}` for Swin-Base, `{res_t_str}` for ResNet50) before single-pass evaluation on the test set.
            """
        )

    with col2:
        swin_rec_str = f"{swin_metrics['at_validation_threshold']['recall']*100:.2f}%" if swin_metrics else "N/A"
        res_rec_str = f"{res_metrics['at_validation_threshold']['recall']*100:.2f}%" if res_metrics else "N/A"
        st.markdown(
            f"""
            #### Key Limitations
            - **Experimental Research Prototype:** Not clinically validated, not FDA/CE cleared, and not suitable for medical decision-making.
            - **Small Test Set (`n = 57`):** Single-dataset evaluation; performance on external hospital stains, microscope optics, or patient cohorts is unknown.
            - **Validation vs. Test Recall:** The `95%` recall target is a **validation** threshold-selection criterion. On the held-out test set, Swin-Base achieved `{swin_rec_str}` positive-class recall, while ResNet50 achieved `{res_rec_str}`.
            - **Preprocessing Alignment:** `Grad-CAM` visualization uses square center-cropping before resizing to `224x224`, whereas validation transforms resize directly.
            """
        )
