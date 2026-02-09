"""Model evaluation and metrics calculation."""

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from typing import Dict, Tuple, Optional


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    average: str = 'binary'
) -> Dict[str, float]:
    """
    Calculate evaluation metrics.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_proba: Predicted probabilities (for ROC-AUC)
        average: Averaging strategy for multi-class ('binary', 'macro', 'weighted')
    
    Returns:
        Dictionary of metrics
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
        'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
        'f1': f1_score(y_true, y_pred, average=average, zero_division=0)
    }
    
    # ROC-AUC for binary classification
    if y_proba is not None and len(np.unique(y_true)) == 2:
        try:
            if y_proba.ndim > 1:
                y_proba = y_proba[:, 1]  # Use positive class probabilities
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
        except:
            metrics['roc_auc'] = 0.0
    
    return metrics


def get_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Get confusion matrix."""
    return confusion_matrix(y_true, y_pred)


def evaluate_model(
    model: torch.nn.Module,
    dataloader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int = 2
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate model on a dataloader.
    
    Args:
        model: Trained model
        dataloader: Data loader
        device: Device to run evaluation on
        num_classes: Number of classes
    
    Returns:
        Tuple of (metrics_dict, y_true, y_pred, y_proba)
    """
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probas = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            # Get features if available
            features = batch.get('features', None)
            if features is not None and features.numel() > 0:
                features = features.to(device)
            
            # Forward pass
            logits = model(input_ids, attention_mask, features)
            probabilities = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(probabilities, dim=-1)
            
            # Store results
            all_preds.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probas.extend(probabilities.cpu().numpy())
    
    # Convert to numpy arrays
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_proba = np.array(all_probas)
    
    # Calculate metrics
    average = 'binary' if num_classes == 2 else 'weighted'
    metrics = calculate_metrics(y_true, y_pred, y_proba, average=average)
    
    return metrics, y_true, y_pred, y_proba


def print_evaluation_report(
    metrics: Dict[str, float],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[list] = None
):
    """Print detailed evaluation report."""
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    print(f"\nAccuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    
    if 'roc_auc' in metrics:
        print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    print("\nConfusion Matrix:")
    cm = get_confusion_matrix(y_true, y_pred)
    print(cm)
    
    print("\nClassification Report:")
    if class_names is None:
        class_names = [f"Class {i}" for i in range(len(np.unique(y_true)))]
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    print("="*50 + "\n")
