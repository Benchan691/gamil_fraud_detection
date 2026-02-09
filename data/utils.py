"""Data utilities for splitting and balancing datasets."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional

from data.preprocessing import EmailPreprocessor, get_feature_order


def compute_feature_stats(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute mean and std of engineered features from a DataFrame (e.g. train set).
    Use these to standardize features so training is stable.

    Returns:
        (mean, std) each of shape (19,) for the 19 engineered features.
    """
    preprocessor = EmailPreprocessor()
    feature_order = get_feature_order()
    rows = []
    for _, row in df.iterrows():
        features = preprocessor.extract_features(
            str(row.get('subject', '')),
            str(row.get('body', '')),
            row.get('headers')
        )
        vec = preprocessor.get_feature_vector(features, feature_order)
        rows.append(vec)
    X = np.array(rows, dtype=np.float64)
    mean = np.mean(X, axis=0)
    std = np.std(X, axis=0)
    std[std < 1e-8] = 1.0  # avoid division by zero
    return mean, std


def split_data(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
    stratify: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train, validation, and test sets.
    
    Args:
        df: Input dataframe
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
        random_seed: Random seed for reproducibility
        stratify: Whether to stratify by label
    
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    # Validate ratios
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {total_ratio}")
    
    # Stratify by label if requested
    stratify_col = df['label'] if stratify else None
    
    # First split: train vs (val + test)
    train_size = train_ratio
    val_test_size = val_ratio + test_ratio
    
    train_df, val_test_df = train_test_split(
        df,
        test_size=val_test_size,
        random_state=random_seed,
        stratify=stratify_col
    )
    
    # Second split: val vs test
    val_size = val_ratio / val_test_size if val_test_size > 0 else 0
    
    if val_size > 0:
        val_test_stratify = val_test_df['label'] if stratify else None
        val_df, test_df = train_test_split(
            val_test_df,
            test_size=(1 - val_size),
            random_state=random_seed,
            stratify=val_test_stratify
        )
    else:
        val_df = pd.DataFrame(columns=df.columns)
        test_df = val_test_df
    
    return train_df, val_df, test_df


def balance_dataset(
    df: pd.DataFrame,
    method: str = 'undersample',
    random_seed: int = 42
) -> pd.DataFrame:
    """
    Balance dataset by undersampling or oversampling.
    
    Args:
        df: Input dataframe
        method: 'undersample' or 'oversample'
        random_seed: Random seed
    
    Returns:
        Balanced dataframe
    """
    if 'label' not in df.columns:
        raise ValueError("Dataframe must have 'label' column")
    
    # Count labels
    label_counts = df['label'].value_counts()
    
    if len(label_counts) < 2:
        return df  # Already balanced or only one class
    
    min_count = label_counts.min()
    max_count = label_counts.max()
    
    # If already balanced (within 10%), return as is
    if (max_count - min_count) / max_count < 0.1:
        return df
    
    np.random.seed(random_seed)
    
    if method == 'undersample':
        # Undersample majority class
        balanced_dfs = []
        for label in label_counts.index:
            label_df = df[df['label'] == label]
            if len(label_df) > min_count:
                label_df = label_df.sample(n=min_count, random_state=random_seed)
            balanced_dfs.append(label_df)
        
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
        
    elif method == 'oversample':
        # Oversample minority class
        balanced_dfs = []
        max_label = label_counts.idxmax()
        max_count = label_counts[max_label]
        
        for label in label_counts.index:
            label_df = df[df['label'] == label]
            if len(label_df) < max_count:
                # Sample with replacement
                additional_samples = label_df.sample(
                    n=max_count - len(label_df),
                    replace=True,
                    random_state=random_seed
                )
                label_df = pd.concat([label_df, additional_samples], ignore_index=True)
            balanced_dfs.append(label_df)
        
        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        balanced_df = balanced_df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'undersample' or 'oversample'")
    
    return balanced_df


def get_class_weights(df: pd.DataFrame) -> dict:
    """
    Calculate class weights for imbalanced datasets.
    
    Args:
        df: Input dataframe with 'label' column
    
    Returns:
        Dictionary mapping label to weight
    """
    if 'label' not in df.columns:
        raise ValueError("Dataframe must have 'label' column")
    
    label_counts = df['label'].value_counts()
    total = len(df)
    
    weights = {}
    for label in label_counts.index:
        # Inverse frequency weighting
        weights[label] = total / (len(label_counts) * label_counts[label])
    
    return weights
