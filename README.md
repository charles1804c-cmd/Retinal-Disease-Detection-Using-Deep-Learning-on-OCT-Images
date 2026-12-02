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

## 🧠 Technical Deep Dive (Quick Reference)

### 1. Dataset & Preprocessing (`src/download_data.py`, `src/train_models.py`)
* **Source:** Official **OCT2017 (Kermany et al.)** dataset streamed from Hugging Face (`zacharielegault/Kermany2017-OCT`).
* **Balanced Splits (5,800 total images, zero data leakage):**
  * **Train:** 4,000 images (1,000 per class) — used to update model weights.
  * **Validation:** 800 images (200 per class) — evaluated after every epoch to save the best checkpoint.
  * **Test:** 1,000 official unseen images (250 per class) — evaluated once for final metrics.
* **Image Preprocessing:**
  * Resized to **`224 × 224`** pixels and converted to PyTorch tensors (`batch_size = 32`).
  * Normalized using standard ImageNet statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).
* **Data Augmentation (Training split only, to prevent overfitting):**
  * `RandomHorizontalFlip()`
  * `RandomRotation(12)` (±12° rotation)
  * `ColorJitter(brightness=0.15, contrast=0.15)`

### 2. Activation Functions & Loss Functions (`src/nn_fundamentals.py`, `src/train_models.py`)
* **Activation Functions:**
  * **ReLU** (`f(z) = max(0, z)`): Used in all hidden convolutional and linear layers (`CustomCNN` and pretrained backbones). Solves the vanishing gradient problem and speeds up convergence by zeroing out negative values.
  * **Sigmoid** (`1 / (1 + e^-z)`): Implemented from scratch in NumPy (`src/nn_fundamentals.py`) to demonstrate binary probability mapping (0 to 1) and compare gradient saturation against ReLU.
  * **Tanh** (`(e^z - e^-z) / (e^z + e^-z)`): Implemented from scratch in NumPy (`src/nn_fundamentals.py`) for zero-centered (-1 to +1) activation comparison.
  * **Softmax:** Converts the final 4 raw class logits into probabilities summing to `1.0` (used at inference in `dashboard/app.py` and `src/gradcam.py` for confidence scores).
* **Loss Function:**
  * **`nn.CrossEntropyLoss()`**: Standard multi-class classification loss (internally combines `LogSoftmax` + `NLLLoss`). Penalizes confident wrong predictions and guides backpropagation across the 4 classes (`CNV`, `DME`, `DRUSEN`, `NORMAL`).

### 3. Model Architectures (`src/models_def.py`)
* **Custom CNN (Built from Scratch):**
  * **4 Convolutional Blocks:** `Conv2d(3→32→64→128→256, kernel=3×3, padding=1)` → `BatchNorm2d` → `ReLU` → `MaxPool2d(2×2)`
  * **Head:** `AdaptiveAvgPool2d((1, 1))` → `Flatten` → `Linear(256, 128)` → `ReLU` → `Dropout(0.4)` → `Linear(128, 4)`
* **Transfer Learning Models (Pretrained on ImageNet, custom 4-class head):**
  * **ResNet18:** Uses residual skip connections; replaced `model.fc` with `Dropout(0.3)` + `Linear(in_features, 4)`.
  * **MobileNetV2:** Uses depthwise separable convolutions for speed; replaced `model.classifier[1]` with `Dropout(0.3)` + `Linear(in_features, 4)`.
  * **DenseNet121 (Champion):** Concatenates feature maps from all prior layers; replaced `model.classifier` with `Dropout(0.3)` + `Linear(in_features, 4)`.

### 4. Training & Optimization Setup (`src/train_models.py`)
* **Hardware:** Trained locally on Apple Silicon GPU (`mps`), with automatic `cpu` fallback (Streamlit Cloud inference runs on `cpu`).
* **Optimizer:** **`AdamW`** with L2 regularization (`weight_decay = 1e-4`).
* **LR Scheduler:** **`CosineAnnealingLR`** (`T_max = epochs`) — smoothly decays the learning rate toward 0 over training.
* **Per-Model Training Schedule & Checkpointing:**
  * `custom_cnn`: **5 epochs**, `lr = 1e-3`
  * `resnet18`: **4 epochs**, `lr = 3e-4`
  * `mobilenet_v2`: **4 epochs**, `lr = 3e-4`
  * `densenet121`: **3 epochs**, `lr = 2e-4`
  * **Best Checkpoint Saving:** Only overwrites `models/<model>_best.pt` when `epoch_val_acc > best_val_acc`, preventing late-epoch overfitting.

### 5. Explainable AI — Grad-CAM (`src/gradcam.py`)
* **Target Layer (DenseNet121):** `model.features.denseblock4.denselayer16.conv2` (the final convolutional layer).
* **How it works:**
  1. **Forward & Backward Hooks** capture the layer's feature maps (activations) and class-specific gradients.
  2. **Global Average Pooling** of gradients computes importance weights for each feature map channel.
  3. **Weighted Sum + ReLU** keeps only positive evidence contributing to the predicted disease class.
  4. **Bilinear Resize (`224 × 224`) + Jet Colormap Overlay** (`alpha = 0.45`) highlights exact retinal biomarkers (e.g., sub-retinal fluid, cystoid spaces, drusen mounds) on top of the original OCT scan.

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
