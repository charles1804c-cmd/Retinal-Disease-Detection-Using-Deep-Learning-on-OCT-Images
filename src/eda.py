"""
Phase 2: Exploratory Data Analysis & Image Visualization.
- Visualizes representative sample scans from all 4 classes (CNV, DME, DRUSEN, NORMAL).
- Analyzes image dimensions, aspect ratios, and intensity distributions.
- Plots class balance and pixel intensity histograms.
- Saves publication-grade figures in reports/figures/.
"""

from pathlib import Path
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"
TBL_DIR = BASE_DIR / "reports" / "tables"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
CLASS_DESCRIPTIONS = {
    "CNV": "Choroidal Neovascularization (Fluid leakage, neovascular membrane)",
    "DME": "Diabetic Macular Edema (Retinal thickening, intraretinal cysts)",
    "DRUSEN": "Drusen Deposits (Yellowish lipid deposits under RPE layer)",
    "NORMAL": "Normal Retina (Preserved foveal contour, intact layers)"
}

def run_eda():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    print("Running Phase 2: Exploratory Data Analysis...")

    # 1. Plot Sample Scans Grid (4 classes x 3 examples)
    fig, axes = plt.subplots(4, 3, figsize=(12, 12))
    plt.subplots_adjust(hspace=0.3, wspace=0.1)

    image_stats = []

    for row_idx, cls in enumerate(CLASS_NAMES):
        cls_folder = DATA_DIR / "train" / cls
        img_paths = sorted(list(cls_folder.glob("*.jpeg")))[:3]

        for col_idx, img_path in enumerate(img_paths):
            img = Image.open(img_path).convert("L")
            arr = np.array(img)
            
            axes[row_idx, col_idx].imshow(arr, cmap="gray")
            axes[row_idx, col_idx].axis("off")
            
            if col_idx == 0:
                axes[row_idx, col_idx].set_title(f"{cls}\n{CLASS_DESCRIPTIONS[cls][:35]}...", 
                                                  fontsize=11, fontweight="bold", loc="left")
            else:
                axes[row_idx, col_idx].set_title(f"{cls} #{col_idx+1}", fontsize=10)

    plt.suptitle("OCT2017 Dataset: Representative Retinal Scans across 4 Categories", 
                 fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(FIG_DIR / "01_sample_oct_scans.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved 01_sample_oct_scans.png")

    # 2. Pixel Intensity Distribution across Classes
    plt.figure(figsize=(10, 5))
    colors = {"CNV": "#e63946", "DME": "#e76f51", "DRUSEN": "#f4a261", "NORMAL": "#2a9d8f"}

    for cls in CLASS_NAMES:
        cls_folder = DATA_DIR / "train" / cls
        sample_paths = sorted(list(cls_folder.glob("*.jpeg")))[:100]
        intensities = []
        for p in sample_paths:
            img = Image.open(p).convert("L")
            intensities.extend(np.array(img).flatten()[::50])  # Subsample pixels for smooth KDE
            
        sns.kdeplot(intensities, label=f"{cls} ({CLASS_DESCRIPTIONS[cls].split('(')[0].strip()})", 
                    color=colors[cls], linewidth=2)

    plt.title("Pixel Intensity Distribution Comparison (0-255 Grayscale)", fontsize=13, fontweight="bold")
    plt.xlabel("Grayscale Pixel Intensity")
    plt.ylabel("Density")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_pixel_intensity_distribution.png", dpi=200)
    plt.close()
    print("Saved 02_pixel_intensity_distribution.png")

    # 3. Class Balance Chart
    summary_path = DATA_DIR / "dataset_summary.json"
    with open(summary_path, "r") as f:
        summary = json.load(f)

    splits = ["train_counts", "val_counts", "test_counts"]
    split_labels = ["Train Set (4,000)", "Validation Set (800)", "Test Set (1,000)"]
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for idx, (s, label) in enumerate(zip(splits, split_labels)):
        counts = summary[s]
        bars = axes[idx].bar(counts.keys(), counts.values(), color=["#2b5c8f", "#2a9d8f", "#e76f51", "#e9c46a"])
        axes[idx].set_title(label, fontsize=12, fontweight="bold")
        axes[idx].set_ylabel("Number of Scans")
        axes[idx].set_ylim(0, max(counts.values()) * 1.18)
        for bar in bars:
            yval = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{yval:,}", ha="center", va="bottom", fontweight="bold")

    plt.suptitle("Class Balance Across Train, Validation, and Test Partitions", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_class_distribution.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved 03_class_distribution.png")
    print("Phase 2 EDA complete.")

if __name__ == "__main__":
    run_eda()
