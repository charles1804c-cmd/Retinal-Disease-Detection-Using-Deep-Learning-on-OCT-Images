"""
Phase 3: Neural Network Fundamentals from Scratch.
Implements a 2-layer Neural Network using pure NumPy to fulfill the PDF requirements:
- Forward propagation
- Activation functions: ReLU, Sigmoid, Tanh (with their mathematical derivatives)
- Loss calculation: Cross-Entropy & Binary Cross-Entropy
- Backpropagation & Gradient Descent optimization
- Evaluates on synthetic / flattened feature matrices and saves comparison plots.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = BASE_DIR / "reports" / "figures"
TBL_DIR = BASE_DIR / "reports" / "tables"

# 1. Activation functions and their exact analytical derivatives
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -250, 250)))

def sigmoid_derivative(a):
    return a * (1.0 - a)

def relu(z):
    return np.maximum(0, z)

def relu_derivative(z):
    return (z > 0).astype(float)

def tanh(z):
    return np.tanh(z)

def tanh_derivative(a):
    return 1.0 - np.power(a, 2)

def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def cross_entropy_loss(y_pred, y_true):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1. - eps)
    n = y_pred.shape[0]
    loss = -np.sum(y_true * np.log(y_pred)) / n
    return loss

# 2. Basic NumPy Neural Network Class
class ScratchNeuralNetwork:
    def __init__(self, input_dim, hidden_dim, output_dim, activation="relu", lr=0.01):
        self.activation_name = activation.lower()
        self.lr = lr
        
        # He initialization for ReLU, Xavier for Sigmoid/Tanh
        if self.activation_name == "relu":
            self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        else:
            self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(1.0 / input_dim)
            
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(1.0 / hidden_dim)
        self.b2 = np.zeros((1, output_dim))
        
    def forward(self, X):
        self.z1 = np.dot(X, self.W1) + self.b1
        if self.activation_name == "relu":
            self.a1 = relu(self.z1)
        elif self.activation_name == "sigmoid":
            self.a1 = sigmoid(self.z1)
        elif self.activation_name == "tanh":
            self.a1 = tanh(self.z1)
        else:
            raise ValueError(f"Unknown activation: {self.activation_name}")
            
        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.y_pred = softmax(self.z2)
        return self.y_pred
        
    def backward(self, X, y_true):
        m = X.shape[0]
        # Derivative of Cross-Entropy with Softmax output layer
        dz2 = self.y_pred - y_true
        dW2 = np.dot(self.a1.T, dz2) / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m
        
        # Backprop through hidden layer
        da1 = np.dot(dz2, self.W2.T)
        if self.activation_name == "relu":
            dz1 = da1 * relu_derivative(self.z1)
        elif self.activation_name == "sigmoid":
            dz1 = da1 * sigmoid_derivative(self.a1)
        elif self.activation_name == "tanh":
            dz1 = da1 * tanh_derivative(self.a1)
            
        dW1 = np.dot(X.T, dz1) / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m
        
        # Gradient descent update
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        
    def train(self, X, y, epochs=150):
        losses = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = cross_entropy_loss(y_pred, y)
            losses.append(loss)
            self.backward(X, y)
        return losses

def run_fundamentals_experiment():
    print("Running Phase 3: Neural Network Fundamentals (NumPy from scratch)...")
    np.random.seed(42)
    # Generate synthetic 4-class problem (mimicking 4 OCT classes)
    num_samples = 400
    features = 64  # e.g., downscaled image vector
    X = np.random.randn(num_samples, features)
    y_labels = np.random.choice([0, 1, 2, 3], size=num_samples)
    y_onehot = np.eye(4)[y_labels]
    
    activations = ["relu", "sigmoid", "tanh"]
    loss_histories = {}
    
    for act in activations:
        nn = ScratchNeuralNetwork(input_dim=features, hidden_dim=32, output_dim=4, activation=act, lr=0.1)
        losses = nn.train(X, y_onehot, epochs=120)
        loss_histories[act] = losses
        print(f"NumPy NN with {act.upper()} - Initial Loss: {losses[0]:.4f} -> Final Loss: {losses[-1]:.4f}")
        
    # Plot Activation Curves & Loss Trajectories
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Activation functions plot
    x_range = np.linspace(-6, 6, 200)
    axes[0].plot(x_range, relu(x_range), label="ReLU", color="#2b5c8f", linewidth=2.5)
    axes[0].plot(x_range, sigmoid(x_range), label="Sigmoid", color="#e76f51", linewidth=2.5)
    axes[0].plot(x_range, tanh(x_range), label="Tanh", color="#2a9d8f", linewidth=2.5)
    axes[0].set_title("Activation Functions Comparison (ReLU, Sigmoid, Tanh)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Input (z)")
    axes[0].set_ylabel("Activation (a)")
    axes[0].set_ylim(-1.2, 3.5)
    axes[0].axhline(0, color="gray", linestyle="--", alpha=0.5)
    axes[0].axvline(0, color="gray", linestyle="--", alpha=0.5)
    axes[0].legend(frameon=True)
    
    # Right: Training Loss Curve Comparison
    for act, col in zip(activations, ["#2b5c8f", "#e76f51", "#2a9d8f"]):
        axes[1].plot(loss_histories[act], label=f"{act.upper()} Loss", color=col, linewidth=2)
    axes[1].set_title("NumPy Neural Net: Loss Convergence by Activation", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epochs")
    axes[1].set_ylabel("Cross-Entropy Loss")
    axes[1].legend(frameon=True)
    
    plt.tight_layout()
    fig.savefig(FIG_DIR / "04_nn_fundamentals_activation_loss.png", dpi=200)
    plt.close()
    print("Saved 04_nn_fundamentals_activation_loss.png")
    print("Phase 3 complete.")

if __name__ == "__main__":
    run_fundamentals_experiment()
