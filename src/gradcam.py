"""
Phase 8: Model Explainability via Grad-CAM (Gradient-weighted Class Activation Mapping).
Generates heatmaps highlighting the exact anatomical retinal layers and lesion regions
that influenced the deep learning model's diagnosis (CNV, DME, DRUSEN, NORMAL).
Using pure PIL and NumPy (no OpenCV dependency needed).
Saves representative Grad-CAM comparison figures in reports/figures/.
"""

from pathlib import Path
import json
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models_def import build_model

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
SAMPLE_DIR = BASE_DIR / "data" / "test_samples"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)
        
    def _forward_hook(self, module, input, output):
        self.activations = output
        
    def _backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]
        
    def generate_heatmap(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()
            
        self.model.zero_grad()
        score = output[0, target_class]
        score.backward()
        
        gradients = self.gradients.cpu().data.numpy()[0] # [C, H, W]
        activations = self.activations.cpu().data.numpy()[0] # [C, H, W]
        
        # Global Average Pooling of gradients (weights)
        weights = np.mean(gradients, axis=(1, 2))
        
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0) # ReLU
        if np.max(cam) > 0:
            cam = cam / np.max(cam) # Normalize to 0-1
            
        # Resize using PIL Bilinear interpolation to 224x224
        cam_pil = Image.fromarray(np.uint8(255 * cam)).resize((224, 224), Image.BILINEAR)
        cam_resized = np.array(cam_pil, dtype=np.float32) / 255.0
        
        return cam_resized, target_class, F.softmax(output, dim=1)[0].detach().cpu().numpy()

def overlay_heatmap(original_pil, heatmap, alpha=0.45):
    img = original_pil.resize((224, 224)).convert("RGB")
    img_np = np.array(img, dtype=np.float32) / 255.0
    
    # Apply Jet color map from matplotlib
    cmap = plt.get_cmap("jet")
    colored_heatmap = cmap(heatmap)[:, :, :3] # Take RGB channels
    
    superimposed = alpha * colored_heatmap + (1 - alpha) * img_np
    superimposed = np.clip(superimposed, 0, 1)
    return superimposed, img_np

def run_gradcam_demo():
    print("Running Phase 8: Grad-CAM Explainable AI...")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    
    # Load best model (DenseNet121)
    with open(MODEL_DIR / "best_model_metadata.json", "r") as f:
        meta = json.load(f)
        
    best_name = meta["best_model_name"]
    model = build_model(best_name, num_classes=4, pretrained=False).to(device)
    model.load_state_dict(torch.load(MODEL_DIR / "best_retinal_model.pt", map_location=device))
    model.eval()
    
    # Target layer for DenseNet121 is features.denseblock4.denselayer16.conv2
    target_layer = model.features.denseblock4.denselayer16.conv2
    grad_cam = GradCAM(model, target_layer)
    
    norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        norm
    ])
    
    fig, axes = plt.subplots(4, 3, figsize=(12, 14))
    plt.subplots_adjust(hspace=0.35, wspace=0.1)
    
    for row_idx, cls in enumerate(CLASS_NAMES):
        sample_img_path = list((SAMPLE_DIR / cls).glob("*.jpeg"))[0]
        pil_img = Image.open(sample_img_path).convert("RGB")
        input_tensor = transform(pil_img).unsqueeze(0).to(device)
        
        cam, pred_class, probs = grad_cam.generate_heatmap(input_tensor)
        superimposed, original_224 = overlay_heatmap(pil_img, cam)
        
        pred_label = CLASS_NAMES[pred_class]
        confidence = probs[pred_class] * 100
        
        # Col 0: Original OCT Scan
        axes[row_idx, 0].imshow(original_224)
        axes[row_idx, 0].set_title(f"True Scan: {cls}", fontsize=11, fontweight="bold")
        axes[row_idx, 0].axis("off")
        
        # Col 1: Grad-CAM Heatmap
        axes[row_idx, 1].imshow(cam, cmap="jet")
        axes[row_idx, 1].set_title("Grad-CAM Activation Map", fontsize=11, fontweight="bold")
        axes[row_idx, 1].axis("off")
        
        # Col 2: Superimposed Clinical Overlay
        axes[row_idx, 2].imshow(superimposed)
        axes[row_idx, 2].set_title(f"AI Prediction: {pred_label}\nConfidence: {confidence:.1f}%", 
                                   fontsize=11, fontweight="bold", 
                                   color="green" if pred_label == cls else "red")
        axes[row_idx, 2].axis("off")
        
    plt.suptitle(f"Grad-CAM Anatomical Explainability ({best_name.upper()} Model)\nHighlighting Biomarkers & Retinal Pathology", 
                 fontsize=14, fontweight="bold", y=0.98)
    fig.savefig(FIG_DIR / "07_gradcam_explanations.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved 07_gradcam_explanations.png")
    print("Grad-CAM demonstration complete.")

if __name__ == "__main__":
    run_gradcam_demo()
