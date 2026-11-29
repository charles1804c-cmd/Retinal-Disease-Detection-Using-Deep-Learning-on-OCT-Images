"""
Interactive Streamlit Application: Retinal Disease Detection Using Deep Learning on OCT Images.
Features:
1. Executive Clinical Overview & Disease Profiles
2. Model Performance Benchmarks (Custom CNN vs ResNet18 vs MobileNetV2 vs DenseNet121)
3. Live Retinal Image Classifier (Upload Scan or Select Quick Sample)
4. On-the-fly Grad-CAM Heatmap Visualization
5. Multi-Class Confidence Radar & Clinical Pathology Explanations
6. Medical Educational Disclaimer as required by project specifications.
"""

from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sys import path
BASE_DIR = Path(__file__).resolve().parents[1]
path.append(str(BASE_DIR / "src"))

from models_def import build_model
from gradcam import GradCAM, overlay_heatmap

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="Retinal Disease Detection (OCT) | Deep Learning",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded"
)

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
TBL_DIR = BASE_DIR / "reports" / "tables"
SAMPLE_DIR = BASE_DIR / "data" / "test_samples"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
CLASS_DETAILS = {
    "CNV": {
        "full_name": "Choroidal Neovascularization",
        "description": "Abnormal growth of new blood vessels originating from the choroid through the Bruch's membrane into the sub-retinal space, causing severe vision impairment and fluid leakage.",
        "biomarkers": "Hyper-reflective sub-retinal neovascular membrane, intraretinal fluid pockets, sub-RPE fluid.",
        "urgency": "High — Urgent Anti-VEGF therapy evaluation required.",
        "color": "#e63946"
    },
    "DME": {
        "full_name": "Diabetic Macular Edema",
        "description": "Complication of diabetic retinopathy caused by damaged retinal blood vessels leaking fluid and lipids into the macula, leading to swelling and visual distortion.",
        "biomarkers": "Cystoid intraretinal spaces, foveal thickening, hard exudates, sponge-like retinal swelling.",
        "urgency": "High — Glycemic control optimization and Anti-VEGF / laser intervention.",
        "color": "#e76f51"
    },
    "DRUSEN": {
        "full_name": "Drusen Deposits (Early / Intermediate AMD)",
        "description": "Acellular debris and lipid deposits accumulating between the retinal pigment epithelium (RPE) and Bruch's membrane, representing a hallmark of Age-related Macular Degeneration.",
        "biomarkers": "Undulating elevations / dome-shaped bumps beneath the RPE layer.",
        "urgency": "Moderate — AREDS2 nutritional supplementation and routine monitoring.",
        "color": "#f4a261"
    },
    "NORMAL": {
        "full_name": "Normal Healthy Retina",
        "description": "Anatomically sound retina demonstrating preserved foveal depression, smooth continuous retinal pigment epithelium, and intact reflective internal/external layers.",
        "biomarkers": "Intact foveal pit contour, continuous RPE and photoreceptor layers, zero fluid or lesions.",
        "urgency": "None — Routine annual ophthalmic screening recommended.",
        "color": "#2a9d8f"
    }
}

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# ----------------- CACHED MODEL LOADING -----------------
@st.cache_resource
def load_trained_model():
    with open(MODEL_DIR / "best_model_metadata.json", "r") as f:
        meta = json.load(f)
    best_name = meta["best_model_name"]
    model = build_model(best_name, num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_DIR / "best_retinal_model.pt", map_location=device))
    model.eval()
    
    # Setup Grad-CAM target layer
    if best_name == "densenet121":
        target_layer = model.features.denseblock4.denselayer16.conv2
    elif best_name == "resnet18":
        target_layer = model.layer4[1].conv2
    elif best_name == "mobilenet_v2":
        target_layer = model.features[18][0]
    else:
        target_layer = model.conv4
        
    grad_cam = GradCAM(model, target_layer)
    return model, grad_cam, meta

model, grad_cam, meta = load_trained_model()

# ----------------- SIDEBAR -----------------
st.sidebar.image("https://img.icons8.com/fluency/96/visible.png", width=70)
st.sidebar.title("Retinal AI Diagnostic Center")
st.sidebar.markdown(f"**Active Model:** `{meta['best_model_name'].upper()}`")
st.sidebar.markdown(f"**Test Set Accuracy:** **{meta['metrics']['test_accuracy']}%**")
st.sidebar.markdown("---")

st.sidebar.markdown("### Navigation")
menu = st.sidebar.radio("Go to:", [
    "🔬 Live OCT Scan Classifier & Grad-CAM",
    "📊 Model Performance Benchmarks",
    "📖 Clinical Disease Guide & Pathology",
    "🧠 Neural Network Fundamentals"
])

st.sidebar.markdown("---")
st.sidebar.info("💡 **Educational Prototype Notice:** This system is trained on OCT2017 research data for academic and screening assistance only. Not for standalone clinical diagnosis.")

# ----------------- TAB 1: LIVE CLASSIFIER & GRAD-CAM -----------------
if menu == "🔬 Live OCT Scan Classifier & Grad-CAM":
    st.markdown("<h2 style='color:#1E3A8A;'>🔬 Optical Coherence Tomography (OCT) Disease Classifier</h2>", unsafe_allow_html=True)
    st.markdown("Upload a patient retinal OCT B-scan or select a pre-loaded clinical sample to detect **CNV**, **DME**, **DRUSEN**, or **NORMAL** conditions with **Grad-CAM Explainability**.")

    input_mode = st.radio("Select Input Source:", ["Use Pre-loaded Clinical Test Sample", "Upload Custom OCT Scan (JPEG/PNG)"], horizontal=True)
    
    selected_pil = None
    true_label = None

    if input_mode == "Use Pre-loaded Clinical Test Sample":
        col_sample1, col_sample2 = st.columns([1, 2])
        with col_sample1:
            chosen_cls = st.selectbox("Select Target Pathology:", CLASS_NAMES)
            sample_files = sorted(list((SAMPLE_DIR / chosen_cls).glob("*.jpeg")))
            chosen_file = st.selectbox("Select Sample Image:", sample_files, format_func=lambda x: x.name)
            if chosen_file:
                selected_pil = Image.open(chosen_file).convert("RGB")
                true_label = chosen_cls
    else:
        uploaded_file = st.file_uploader("Upload Retinal OCT Image (JPEG/PNG)", type=["jpeg", "jpg", "png"])
        if uploaded_file is not None:
            selected_pil = Image.open(uploaded_file).convert("RGB")

    if selected_pil is not None:
        st.markdown("---")
        
        # Preprocess image
        norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            norm
        ])
        input_tensor = transform(selected_pil).unsqueeze(0).to(device)
        
        # Run Grad-CAM and inference
        cam, pred_class, probs = grad_cam.generate_heatmap(input_tensor)
        superimposed, original_224 = overlay_heatmap(selected_pil, cam, alpha=0.45)
        
        pred_label = CLASS_NAMES[pred_class]
        confidence = probs[pred_class] * 100
        details = CLASS_DETAILS[pred_label]
        
        # Display Prediction Banner
        banner_col = details["color"]
        st.markdown(f"""
        <div style="background-color: #f8f9fa; border-left: 7px solid {banner_col}; padding: 18px 24px; border-radius: 6px; margin-bottom: 25px;">
            <h2 style="color: {banner_col}; margin: 0;">Predicted Diagnosis: {pred_label} — {details['full_name']}</h2>
            <p style="font-size: 16px; margin: 8px 0 0 0;"><strong>Confidence Score:</strong> <span style="font-size: 20px; font-weight: bold;">{confidence:.2f}%</span> | <strong>Clinical Urgency:</strong> {details['urgency']}</p>
        </div>
        """, unsafe_allow_html=True)
        
        # 3-Panel Visual Diagnostics
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("#### 1. Input Retinal Scan")
            st.image(original_224, caption="Patient OCT B-Scan (224x224)", use_container_width=True)
            if true_label:
                st.caption(f"Ground Truth Clinical Label: **{true_label}**")
                
        with c2:
            st.markdown("#### 2. Grad-CAM Activation")
            st.image(cam, caption="Salient Feature Heatmap", use_container_width=True, clamp=True)
            st.caption("Warm regions (red/yellow) indicate key diagnostic drivers.")
            
        with c3:
            st.markdown("#### 3. Anatomical Overlay")
            st.image(superimposed, caption="Superimposed Pathology Map", use_container_width=True)
            st.caption("Correlates AI attention with retinal structural lesions.")

        # Probability Distribution Radar & Bar Chart
        st.markdown("### Multi-Class Confidence Breakdown")
        col_prob1, col_prob2 = st.columns([1.2, 1])
        
        with col_prob1:
            df_probs = pd.DataFrame({
                "Disease Category": [f"{c} ({CLASS_DETAILS[c]['full_name']})" for c in CLASS_NAMES],
                "Confidence (%)": [round(p * 100, 2) for p in probs],
                "Category": CLASS_NAMES
            })
            fig_bar = px.bar(
                df_probs,
                x="Confidence (%)",
                y="Disease Category",
                orientation="h",
                color="Category",
                color_discrete_map={c: CLASS_DETAILS[c]["color"] for c in CLASS_NAMES},
                text="Confidence (%)"
            )
            fig_bar.update_layout(height=280, showlegend=False, xaxis=dict(range=[0, 105]))
            st.plotly_chart(fig_bar, use_container_width=True)
            
        with col_prob2:
            st.markdown("#### Diagnostic Findings & Biomarkers")
            st.markdown(f"**Pathology Description:** {details['description']}")
            st.markdown(f"**Observed OCT Biomarkers:** {details['biomarkers']}")

# ----------------- TAB 2: MODEL BENCHMARKS -----------------
elif menu == "📊 Model Performance Benchmarks":
    st.markdown("<h2 style='color:#1E3A8A;'>📊 Neural Network Architecture Comparison</h2>", unsafe_allow_html=True)
    st.markdown("Comparative performance metrics across all 4 deep learning models evaluated on the **official 1,000 unseen OCT test images**.")

    df_bench = pd.read_csv(TBL_DIR / "model_performance_comparison.csv")
    
    # High-level metric KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric("Top Model", df_bench.iloc[0]["model_name"].upper())
    with k2:
        st.metric("Best Test Accuracy", f"{df_bench.iloc[0]['test_accuracy']}%")
    with k3:
        st.metric("Best Weighted F1", f"{df_bench.iloc[0]['f1_score']:.4f}")
    with k4:
        st.metric("Test Cohort Size", "1,000 Scans (250/class)")
        
    st.markdown("### Architectural Benchmark Table")
    st.dataframe(df_bench, use_container_width=True)
    
    col_plot1, col_plot2 = st.columns(2)
    with col_plot1:
        st.markdown("#### Test Accuracy Across Architectures")
        fig_acc = px.bar(
            df_bench,
            x="model_name",
            y="test_accuracy",
            color="test_accuracy",
            color_continuous_scale="Blues",
            text="test_accuracy",
            labels={"model_name": "CNN Architecture", "test_accuracy": "Accuracy (%)"}
        )
        fig_acc.update_layout(height=380, yaxis=dict(range=[50, 100]))
        st.plotly_chart(fig_acc, use_container_width=True)
        
    with col_plot2:
        st.markdown("#### Training & Inference Efficiency")
        fig_time = px.bar(
            df_bench,
            x="model_name",
            y="training_time_sec",
            color="model_name",
            labels={"model_name": "Architecture", "training_time_sec": "Training Time (Seconds)"}
        )
        fig_time.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig_time, use_container_width=True)
        
    st.markdown("---")
    st.markdown("### Pre-computed Evaluation Visualizations")
    col_img1, col_img2 = st.columns(2)
    with col_img1:
        st.image(str(FIG_DIR / "06_best_model_confusion_matrix.png"), caption="Confusion Matrix: Best Performing Model (DenseNet121)", use_container_width=True)
    with col_img2:
        st.image(str(FIG_DIR / "05_model_training_curves.png"), caption="Validation Accuracy and Loss Trajectories", use_container_width=True)

# ----------------- TAB 3: CLINICAL GUIDE -----------------
elif menu == "📖 Clinical Disease Guide & Pathology":
    st.markdown("<h2 style='color:#1E3A8A;'>📖 Clinical Retinal Pathology & OCT Morphology Guide</h2>", unsafe_allow_html=True)
    st.markdown("Comprehensive overview of the 4 retinal diagnostic categories evaluated in this study.")
    
    for cls in CLASS_NAMES:
        d = CLASS_DETAILS[cls]
        with st.expander(f"📌 {cls} — {d['full_name']}", expanded=True):
            c_left, c_right = st.columns([1, 2])
            with c_left:
                sample_p = list((SAMPLE_DIR / cls).glob("*.jpeg"))[0]
                st.image(str(sample_p), caption=f"Characteristic {cls} Scan", use_container_width=True)
            with c_right:
                st.markdown(f"**Pathology & Clinical Mechanism:** {d['description']}")
                st.markdown(f"**Optical Coherence Tomography (OCT) Hallmarks:** {d['biomarkers']}")
                st.markdown(f"**Standard Clinical Management:** {d['urgency']}")

# ----------------- TAB 4: NN FUNDAMENTALS -----------------
elif menu == "🧠 Neural Network Fundamentals":
    st.markdown("<h2 style='color:#1E3A8A;'>🧠 Neural Network Fundamentals (Built from Scratch in NumPy)</h2>", unsafe_allow_html=True)
    st.markdown("""
    As required by Section 3 of the project guidelines, a 2-layer Neural Network was engineered from scratch in **pure NumPy** 
    to demonstrate forward propagation, analytical derivatives, cross-entropy loss, and backpropagation across activation functions:
    - **ReLU:** $f(z) = \max(0, z)$ with derivative $f'(z) = 1 \text{ if } z > 0 \text{ else } 0$
    - **Sigmoid:** $\sigma(z) = \frac{1}{1 + e^{-z}}$ with derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$
    - **Tanh:** $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$ with derivative $\tanh'(z) = 1 - \tanh^2(z)$
    """)
    st.image(str(FIG_DIR / "04_nn_fundamentals_activation_loss.png"), caption="NumPy Neural Network: Activation Curves & Loss Convergence Comparison", use_container_width=True)

st.markdown("---")
st.markdown("<div style='text-align: center; color: #888;'>Retinal Disease Detection Using Deep Learning on OCT Images | GUVI & HCL Capstone Project</div>", unsafe_allow_html=True)
