"""
Phase 1: Dataset Collection, Understanding & Organizing.
Downloads the official OCT2017 dataset from Hugging Face ('zacharielegault/Kermany2017-OCT'),
extracts and saves a balanced training/validation set and the official test set
into organized class folders: CNV, DME, DRUSEN, NORMAL.
"""

from pathlib import Path
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
import pandas as pd
import json

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
SAMPLE_DIR = BASE_DIR / "data" / "test_samples"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

def setup_directories():
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR, SAMPLE_DIR]:
        for cls in CLASS_NAMES:
            (split_dir / cls).mkdir(parents=True, exist_ok=True)

def download_and_extract(train_per_class=1000, val_per_class=200):
    setup_directories()
    print("Loading OCT dataset from Hugging Face ('zacharielegault/Kermany2017-OCT')...")
    
    # Load test split (1,000 official benchmark test images)
    print("Fetching and saving official test split (1,000 images)...")
    ds_test = load_dataset("zacharielegault/Kermany2017-OCT", split="test")
    
    test_counts = {c: 0 for c in CLASS_NAMES}
    sample_saved = {c: 0 for c in CLASS_NAMES}
    
    for idx, item in enumerate(tqdm(ds_test, desc="Saving Test Set")):
        img = item["image"]
        label = item["label"]
        class_name = CLASS_NAMES[label]
        test_counts[class_name] += 1
        
        save_path = TEST_DIR / class_name / f"test_{class_name}_{test_counts[class_name]:04d}.jpeg"
        img.save(save_path, "JPEG")
        
        # Save a few high quality samples for Streamlit quick testing
        if sample_saved[class_name] < 5:
            sample_saved[class_name] += 1
            img.save(SAMPLE_DIR / class_name / f"sample_{class_name}_{sample_saved[class_name]}.jpeg", "JPEG")
            
    print(f"Test split saved successfully: {test_counts}")
    
    # Stream train split to get balanced cohort without loading all 108k images into memory
    print(f"Fetching balanced training ({train_per_class}/class) and validation ({val_per_class}/class) sets...")
    ds_train_stream = load_dataset("zacharielegault/Kermany2017-OCT", split="train", streaming=True)
    
    train_counts = {c: 0 for c in CLASS_NAMES}
    val_counts = {c: 0 for c in CLASS_NAMES}
    
    total_needed = (train_per_class + val_per_class) * 4
    pbar = tqdm(total=total_needed, desc="Downloading & Saving Train/Val")
    
    for item in ds_train_stream:
        label = item["label"]
        class_name = CLASS_NAMES[label]
        
        if val_counts[class_name] < val_per_class:
            val_counts[class_name] += 1
            img = item["image"]
            save_path = VAL_DIR / class_name / f"val_{class_name}_{val_counts[class_name]:04d}.jpeg"
            img.save(save_path, "JPEG")
            pbar.update(1)
        elif train_counts[class_name] < train_per_class:
            train_counts[class_name] += 1
            img = item["image"]
            save_path = TRAIN_DIR / class_name / f"train_{class_name}_{train_counts[class_name]:04d}.jpeg"
            img.save(save_path, "JPEG")
            pbar.update(1)
            
        if (all(train_counts[c] >= train_per_class for c in CLASS_NAMES) and
            all(val_counts[c] >= val_per_class for c in CLASS_NAMES)):
            break
            
    pbar.close()
    
    summary = {
        "dataset_name": "OCT2017 (Kermany et al.)",
        "classes": CLASS_NAMES,
        "train_counts": train_counts,
        "val_counts": val_counts,
        "test_counts": test_counts,
        "total_train": sum(train_counts.values()),
        "total_val": sum(val_counts.values()),
        "total_test": sum(test_counts.values())
    }
    
    summary_path = DATA_DIR / "dataset_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        
    print("\nDataset Download & Partition Complete:")
    print(json.dumps(summary, indent=2))
    return summary

if __name__ == "__main__":
    download_and_extract(train_per_class=1000, val_per_class=200)
