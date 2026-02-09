"""Visualization utilities for training."""

import matplotlib.pyplot as plt
import os
from typing import Dict, List

def plot_training_history(history: Dict[str, List[float]], save_path: str = "logs/training_history.png"):
    """
    Plot training and validation loss and metrics.
    
    Args:
        history: Dictionary containing 'train_loss', 'val_loss', 'val_accuracy', 'val_f1'
        save_path: Path to save the plot
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    plt.plot(epochs, history['val_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot Metrics
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['val_accuracy'], 'g-', label='Val Accuracy')
    plt.plot(epochs, history['val_f1'], 'm-', label='Val F1 Score')
    plt.title('Validation Metrics')
    plt.xlabel('Epochs')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"Training history plot saved to {save_path}")
