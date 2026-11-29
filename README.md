# Retinal Disease Detection Using Deep Learning on OCT Images

An automated Deep Learning and Computer Vision diagnostic screening system for retinal disease detection from **Optical Coherence Tomography (OCT)** B-scans. The system classifies retinal scans into four clinical categories: **Choroidal Neovascularization (CNV)**, **Diabetic Macular Edema (DME)**, **Drusen**, and **Normal** healthy retinas, with **Grad-CAM (Gradient-weighted Class Activation Mapping)** for explainable clinical AI and an interactive **Streamlit web application**.

---

## 📌 Project Overview & Problem Statement
Retinal diseases such as age-related macular degeneration (AMD) and diabetic retinopathy are leading causes of irreversible adult blindness worldwide. Optical Coherence Tomography (OCT) is the standard non-invasive imaging modality used to visualize the cross-sectional micromorphology of the human retina. However, manual analysis of high-volume OCT volume stacks requires specialized ophthalmologist expertise and causes diagnostic bottlenecks.

This project implements an end-to-end medical deep learning workflow:
1. **Curates and preprocesses** the benchmark **OCT2017** dataset into a balanced multi-class cohort.
2. **Implements foundational neural network mechanics** (forward prop, analytical derivatives for ReLU/Sigmoid/Tanh, cross-entropy, and backprop) from scratch in pure NumPy.
3. **Designs and trains a custom 4-block CNN** from scratch using PyTorch.
4. **Applies Transfer Learning** across three state-of-the-art vision backbones (**ResNet18**, **MobileNetV2**, and **DenseNet121**) with custom classification heads.
5. **Applies Grad-CAM** to produce visual heatmaps highlighting the exact anatomical retinal layers (RPE, photoreceptor integrity, sub-retinal fluid) influencing model decisions.
6. **Deploys an interactive Streamlit web application** with live scan uploading, confidence scores, and diagnostic explainability.

---

## 🚀 Quick Setup & Execution

### 1. Installation
Clone the repository and install dependencies:
```bash
git clone https://github.com/your-username/retinal-disease-detection-oct.git
cd "retinal-disease-detection-oct"
pip install -r requirements.txt
```

### 2. Reproduce the Full Pipeline
Execute the modular scripts in sequence:
```bash
# Phase 1: Download & partition the balanced OCT2017 dataset
python src/download_data.py

# Phase 2: Exploratory Data Analysis & Pathology Visualization
python src/eda.py

# Phase 3: Neural Network Fundamentals (NumPy from scratch)
python src/nn_fundamentals.py

# Phase 4 to 7: Train & benchmark Custom CNN, ResNet18, MobileNetV2, DenseNet121
python src/train_models.py

# Phase 8: Generate Grad-CAM Explainable AI Heatmaps
python src/gradcam.py
```

### 3. Launch the Interactive Diagnostic Dashboard
```bash
streamlit run dashboard/app.py
```

---

## 🏆 Model Performance Benchmark

All models were evaluated on the **official unseen OCT2017 test set** (1,000 images, exactly 250 per class):

| Architecture | Test Accuracy | Weighted Precision | Weighted Recall | **Weighted F1-Score** | Training Time | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **DenseNet121** | **96.60%** | **0.9665** | **0.9660** | **0.9660** | 633s | 🏆 **Top Performing Model** |
| **MobileNetV2** | **95.80%** | **0.9591** | **0.9580** | **0.9580** | 417s | 🥈 Lightweight & Fast |
| **ResNet18** | **94.70%** | **0.9520** | **0.9470** | **0.9470** | 290s | 🥉 High Precision Baseline |
| **Custom CNN** | **61.00%** | **0.6129** | **0.6100** | **0.5842** | 269s | Scratch CNN Baseline |

> **Key Architectural Insight:** **DenseNet121** won with **96.60% test accuracy** because dense feature reuse (`concatenation of feature maps across all layers`) allows the network to preserve fine-grained micro-structural retinal details (such as small drusen elevations and thin sub-RPE fluid pockets) that are otherwise lost in standard convolutions.

---

## 🩺 The 4 Retinal Disease Categories

| Category | Full Medical Name | Key OCT Biomarkers | Clinical Urgency |
| :--- | :--- | :--- | :--- |
| **CNV** | Choroidal Neovascularization | Neovascular membrane breaking through RPE, sub-retinal fluid accumulation | 🚨 High (Immediate Anti-VEGF required) |
| **DME** | Diabetic Macular Edema | Hyporeflective intraretinal cystoid spaces, diffuse foveal thickening | 🚨 High (Glycemic management & Anti-VEGF) |
| **DRUSEN** | Drusen Deposits (Early AMD) | Undulating dome-shaped hyperreflective mounds beneath the RPE | ⚠️ Moderate (Nutritional supplements & monitoring) |
| **NORMAL** | Normal Healthy Retina | Preserved foveal pit contour, continuous intact RPE and retinal layers | 🟢 None (Routine annual screening) |

---

## 🗂️ Project Directory Structure

```
Retinal Disease Detection Using Deep Learning on OCT Images/
│
├── dashboard/
│   └── app.py                               # Multi-tab Streamlit Diagnostic Web App
│
├── data/
│   ├── processed/                           # Partitioned dataset (train, val, test)
│   │   ├── train/                           # 4,000 balanced images (1,000/class)
│   │   ├── val/                             # 800 validation images (200/class)
│   │   ├── test/                            # 1,000 official test images (250/class)
│   │   └── dataset_summary.json
│   └── test_samples/                        # High-quality sample scans for fast testing
│
├── models/                                  # Trained checkpoints & weights (.pt)
│   ├── best_retinal_model.pt                # Deployed champion model (DenseNet121)
│   ├── densenet121_best.pt
│   ├── mobilenet_v2_best.pt
│   ├── resnet18_best.pt
│   ├── custom_cnn_best.pt
│   └── best_model_metadata.json
│
├── notebooks/                               # Guided, reproducible Jupyter Notebooks
│   ├── 01_data_understanding_eda.ipynb
│   ├── 02_nn_fundamentals_scratch.ipynb
│   └── 03_model_training_and_gradcam.ipynb
│
├── src/                                     # Modular Python source code
│   ├── download_data.py                     # Hugging Face download & partitioning
│   ├── eda.py                               # Statistical visualization generator
│   ├── nn_fundamentals.py                  # NumPy neural net from scratch
│   ├── models_def.py                        # PyTorch model architecture definitions
│   ├── train_models.py                      # Training, regularization & comparison
│   └── gradcam.py                           # Grad-CAM heatmap generator
│
├── reports/                                 # Visualizations & Statistical Summaries
│   ├── figures/                             # Generated PNG visualization plots
│   │   ├── 01_sample_oct_scans.png
│   │   ├── 02_pixel_intensity_distribution.png
│   │   ├── 03_class_distribution.png
│   │   ├── 04_nn_fundamentals_activation_loss.png
│   │   ├── 05_model_training_curves.png
│   │   ├── 06_best_model_confusion_matrix.png
│   │   └── 07_gradcam_explanations.png
│   └── tables/                              # Exported CSV tables
│       └── model_performance_comparison.csv
│
├── requirements.txt                         # Dependencies
├── .gitignore                               # Git ignore configuration
└── README.md                                # Project documentation
```

---

## ⚠️ Medical Disclaimer
This application is developed as an educational prototype and research demonstration under the GUVI & HCL Capstone Project curriculum. It is **not** a certified medical diagnostic device and must not replace professional ophthalmic consultation.
