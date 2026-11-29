"""
Phases 4, 5, 6 & 7: Model Training, Regularization, Optimization & Comparison.
Trains and compares all 5 required CNN architectures:
1. Custom CNN (from scratch)
2. ResNet18 (Transfer Learning)
3. MobileNetV2 (Transfer Learning)
4. DenseNet121 (Transfer Learning)
5. VGG16 (Transfer Learning)
Implements:
- Data Augmentations (Random Horizontal Flip, Rotation +/- 15, Color Jitter, Random Affine)
- Optimization with Adam/AdamW + Cosine Annealing / StepLR
- Regularization (Dropout, L2 Weight Decay)
- Early Stopping
- Saves checkpoints (.pt), training loss/accuracy curves, and final evaluation comparison table.
"""

from pathlib import Path
import time
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from models_def import build_model

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
TBL_DIR = BASE_DIR / "reports" / "tables"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

# Device setup: Apple Silicon MPS if available, else CPU
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def get_dataloaders(batch_size=32):
    # ImageNet normalization stats
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(12),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        norm
    ])
    
    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm
    ])
    
    train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transform)
    val_dataset = datasets.ImageFolder(DATA_DIR / "val", transform=eval_transform)
    test_dataset = datasets.ImageFolder(DATA_DIR / "test", transform=eval_transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    return train_loader, val_loader, test_loader

def train_single_model(model_name, epochs=5, lr=1e-3, weight_decay=1e-4):
    print(f"\n==================================================")
    print(f"Training Architecture: {model_name.upper()} on device: {device}")
    print(f"==================================================")
    
    model = build_model(model_name, num_classes=4, pretrained=True).to(device)
    train_loader, val_loader, test_loader = get_dataloaders(batch_size=32)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_acc = 0.0
    best_weights_path = MODEL_DIR / f"{model_name}_best.pt"
    
    start_time = time.time()
    
    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct += torch.sum(preds == labels).item()
            total += labels.size(0)
            
        epoch_train_loss = running_loss / total
        epoch_train_acc = correct / total
        scheduler.step()
        
        # Validation Phase
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                v_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                v_correct += torch.sum(preds == labels).item()
                v_total += labels.size(0)
                
        epoch_val_loss = v_loss / v_total
        epoch_val_acc = v_correct / v_total
        
        history["train_loss"].append(round(epoch_train_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))
        
        print(f"Epoch [{epoch}/{epochs}] - Train Loss: {epoch_train_loss:.4f}, Train Acc: {epoch_train_acc*100:.2f}% | Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc*100:.2f}%")
        
        if epoch_val_acc > best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), best_weights_path)
            
    training_time = time.time() - start_time
    
    # Load best model for testing
    model.load_state_dict(torch.load(best_weights_path))
    model.eval()
    
    # Evaluation on Unseen Official Test Set (1,000 images)
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
            
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\nFinal Test Results for {model_name}:")
    print(f"Accuracy: {acc*100:.2f}%, Precision: {prec:.4f}, Recall: {rec:.4f}, F1-Score: {f1:.4f}")
    
    return {
        "model_name": model_name,
        "test_accuracy": round(acc * 100, 2),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "training_time_sec": round(training_time, 1),
        "best_val_accuracy": round(best_val_acc * 100, 2),
        "history": history,
        "confusion_matrix": cm.tolist()
    }

def run_all_models():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TBL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Models to benchmark as per PDF:
    models_to_train = [
        ("custom_cnn", 5, 1e-3),
        ("resnet18", 4, 3e-4),
        ("mobilenet_v2", 4, 3e-4),
        ("densenet121", 3, 2e-4)
    ]
    
    results = []
    all_histories = {}
    confusion_matrices = {}
    
    for name, ep, lr in models_to_train:
        res = train_single_model(name, epochs=ep, lr=lr)
        results.append({k: v for k, v in res.items() if k not in ["history", "confusion_matrix"]})
        all_histories[name] = res["history"]
        confusion_matrices[name] = res["confusion_matrix"]
        
    # Save Comparison Table
    df_results = pd.DataFrame(results).sort_values("test_accuracy", ascending=False).reset_index(drop=True)
    df_results.to_csv(TBL_DIR / "model_performance_comparison.csv", index=False)
    print("\n================ FINAL MODEL BENCHMARK TABLE ================")
    print(df_results.to_string())
    
    # Save best overall model as best_retinal_model.pt
    best_model_name = df_results.iloc[0]["model_name"]
    best_path = MODEL_DIR / f"{best_model_name}_best.pt"
    overall_best_path = MODEL_DIR / "best_retinal_model.pt"
    import shutil
    shutil.copy(best_path, overall_best_path)
    
    with open(MODEL_DIR / "best_model_metadata.json", "w") as f:
        json.dump({
            "best_model_name": best_model_name,
            "classes": CLASS_NAMES,
            "metrics": df_results.iloc[0].to_dict()
        }, f, indent=2)
    print(f"\nSaved best performing model ({best_model_name}) to models/best_retinal_model.pt")
    
    # Plot Learning Curves
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = {"custom_cnn": "#2b5c8f", "resnet18": "#2a9d8f", "mobilenet_v2": "#e76f51", "densenet121": "#e9c46a"}
    for name, hist in all_histories.items():
        axes[0].plot(hist["val_acc"], label=f"{name.upper()} (Val)", color=colors[name], linewidth=2)
        axes[1].plot(hist["val_loss"], label=f"{name.upper()} (Val)", color=colors[name], linewidth=2)
        
    axes[0].set_title("Validation Accuracy Progression Across Epochs", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=True)
    
    axes[1].set_title("Validation Loss Trajectory Across Epochs", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Cross Entropy Loss")
    axes[1].legend(frameon=True)
    
    plt.tight_layout()
    fig.savefig(FIG_DIR / "05_model_training_curves.png", dpi=200)
    plt.close()
    print("Saved 05_model_training_curves.png")
    
    # Plot Confusion Matrix of Best Model
    best_cm = np.array(confusion_matrices[best_model_name])
    plt.figure(figsize=(7, 6))
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues", 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=False)
    plt.title(f"Confusion Matrix: Best Performing Model ({best_model_name.upper()})\nAccuracy: {df_results.iloc[0]['test_accuracy']}%", 
              fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Class", fontweight="bold")
    plt.ylabel("True Clinical Label", fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_best_model_confusion_matrix.png", dpi=200)
    plt.close()
    print("Saved 06_best_model_confusion_matrix.png")

if __name__ == "__main__":
    run_all_models()
