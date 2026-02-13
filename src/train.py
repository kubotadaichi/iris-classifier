import torch
import torch.nn as nn
import torch.optim as optim
from model import SimpleIrisNet
from data import get_dataloaders
import matplotlib.pyplot as plt
import os

def train():
    # Hyperparameters
    EPOCHS = 100
    LEARNING_RATE = 0.01
    CHECKPOINT_DIR = "checkpoints"
    OUTPUT_DIR = "outputs"

    # Data
    train_loader, val_loader, _ = get_dataloaders()

    # Model
    model = SimpleIrisNet()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Metrics storage
    train_losses = []
    val_losses = []

    print(f"Starting training for {EPOCHS} epochs...")
    best_val_loss = float('inf')

    for epoch in range(EPOCHS):
        # Training Phase
        model.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        avg_train_loss = train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation Phase
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                val_loss += loss.item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_losses.append(avg_val_loss)

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "iris_model_best.pth"))

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}] Train Loss: {avg_train_loss:.4f}, Val Loss: {avg_val_loss:.4f}")

    # Save final model
    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, "iris_model_final.pth"))
    print(f"Models saved to {CHECKPOINT_DIR}")

    # Plot Loss Curve
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))
    print(f"Loss curve saved to {os.path.join(OUTPUT_DIR, 'loss_curve.png')}")

if __name__ == "__main__":
    train()
