import torch
from model import SimpleIrisNet
from data import get_dataloaders
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os

def evaluate():
    CHECKPOINT_PATH = os.path.join("checkpoints", "iris_model_best.pth")
    OUTPUT_DIR = "outputs"
    
    if not os.path.exists(CHECKPOINT_PATH):
        print(f"Model file '{CHECKPOINT_PATH}' not found. Please run train.py first.")
        return

    # Load Data (only need test loader)
    _, _, test_loader = get_dataloaders()

    # Load Model
    model = SimpleIrisNet()
    model.load_state_dict(torch.load(CHECKPOINT_PATH))
    model.eval()

    # Evaluation
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            _, predicted = torch.max(outputs.data, 1)
            all_preds.extend(predicted.numpy())
            all_labels.extend(y_batch.numpy())

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['setosa', 'versicolor', 'virginica'],
                yticklabels=['setosa', 'versicolor', 'virginica'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))
    print(f"Confusion Matrix saved to {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")

    # Classification Report
    report = classification_report(all_labels, all_preds, 
                                   target_names=['setosa', 'versicolor', 'virginica'])
    print("\nClassification Report:")
    print(report)
    
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)
    print(f"Classification Report saved to {os.path.join(OUTPUT_DIR, 'classification_report.txt')}")

if __name__ == "__main__":
    evaluate()
